#!/usr/bin/env python3
"""Integer reference for the whole network (runbook Step 1.3, `docs/arith_spec.md`).

A pure-integer forward pass of every layer, written straight from the spec. It is
the reference every later implementation (Python engine model, RTL, FPGA, ASIC
netlists, HLS) has to match **bit for bit**. Where this file and the spec
disagree, this file is wrong (spec top, section 9).

    from ref_int import load_model_int, quantize_input, trace
    model = load_model_int("sw/quant/model_int.npz")
    x = quantize_input(window_float32, model.s_in)      # (8000,) float in [-1, 1] -> int8
    tr = trace(x, model)                                # every tensor of spec 5.10
    tr["z"], tr["cls"]                                  # int8 logits, class index 0..4

What is in here, and the spec section behind each part
------------------------------------------------------
=====================================  ===========================================
spec                                   code
=====================================  ===========================================
2.3  round_half_up                     `round_half_up`
2.4  quantize (input, weights)         `quantize_to_int8`, `quantize_input`
3.1-3.5  requantization                `requant`
5.2  position-major tensors            every tensor is `A[position][channel]`
5.3, 5.4  conv as a dot product        `conv_padding`, `conv_windows`, `conv_acc`
5.5  max pooling                       `maxpool`
5.6  global average pooling            `gap_sum`, then `requant` with `gap_m0/n`
5.7  dense                             `dense_acc`
5.9  argmax, lowest index wins         `argmax_lowest`
5.10  named intermediate tensors       `trace`
6.5  acc stays inside int32            `_check_int32`
=====================================  ===========================================

Rules (runbook Step 1.3, spec 1.1 and 3.2)
------------------------------------------
* The forward pass (`trace` and everything it calls) uses only numpy integer
  arrays. Weights, biases and activations are int8 / int32; every intermediate
  that can exceed 32 bits (`p`, `r`, `q`) is int64, never a narrow type, so
  nothing can wrap. `_check_dtype` asserts the dtype of every tensor at every
  step, so a float (or an int16) cannot slip in. The only floating-point code in
  this file is `quantize_input` / `quantize_to_int8` / `round_half_up`: they turn
  the float *input* (and, at export time, the weights) into int8, once, outside the
  forward pass, exactly as spec section 2 defines.
* `requant` is the one requantization used by every layer, including `gap` and
  `dense`. `>>` on int64 is an arithmetic shift, as spec 3.4 needs.
* Nothing is saturated except by the explicit clamp of spec 3.5. Any `acc`
  outside int32 raises `AccumulatorOverflow` (spec 1.2 and 6.5).

`python sw/ref/ref_int.py sw/quant/model_int.npz --explain conv1 0 0` prints, for
output position 0, channel 0 of `conv1`, every product, the sum, the bias and the
requantization steps, so a reviewer can redo the number by hand (review gate).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# The network (spec 5.1). `cnn1d.py` is the Keras definition of the same thing.
# --------------------------------------------------------------------------
INPUT_LEN = 8000
NUM_CLASSES = 5
POOL = 4

# name: (kernel k, stride s, padding, Cin, Cout)
CONVS: dict[str, tuple[int, int, str, int, int]] = {
    "conv1": (64, 8, "valid", 1, 16),
    "conv2": (9, 1, "same", 16, 32),
    "conv3": (9, 1, "same", 32, 32),
}
DENSE_IN = 32
GAP_LEN = 62                     # conv3 output length: positions averaged by `gap`
GAP_SUM_MAX = GAP_LEN * 127      # 7,874 (spec 5.6)

INT8_MIN, INT8_MAX = -128, 127
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1
INT48_MIN, INT48_MAX = -(1 << 47), (1 << 47) - 1
M0_MIN, M0_MAX = 16384, 32767    # spec 3.3
N_MIN, N_MAX = 1, 46

# spec 5.10: name -> (shape, dtype). `cls` is a plain Python int.
TRACE_SPEC: dict[str, tuple[tuple[int, ...], type]] = {
    "x": ((8000, 1), np.int8),
    "acc1": ((993, 16), np.int32), "a1": ((993, 16), np.int8), "p1": ((248, 16), np.int8),
    "acc2": ((248, 32), np.int32), "a2": ((248, 32), np.int8), "p2": ((62, 32), np.int8),
    "acc3": ((62, 32), np.int32), "a3": ((62, 32), np.int8),
    "gsum": ((32,), np.int32), "g": ((32,), np.int8),
    "acc_dense": ((5,), np.int32), "z": ((5,), np.int8),
}


class AccumulatorOverflow(AssertionError):
    """An `acc` left int32 range. The spec (6.3) says this cannot happen."""


class DtypeError(AssertionError):
    """A tensor had the wrong dtype or shape for its step."""


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------
def _check_dtype(name: str, arr: np.ndarray, dtype, shape: tuple[int, ...] | None = None) -> None:
    if not isinstance(arr, np.ndarray) or arr.dtype != np.dtype(dtype):
        got = getattr(arr, "dtype", type(arr))
        raise DtypeError(f"{name}: expected {np.dtype(dtype)}, got {got}")
    if shape is not None and arr.shape != shape:
        raise DtypeError(f"{name}: expected shape {shape}, got {arr.shape}")


def _check_int32(name: str, acc: np.ndarray) -> None:
    if acc.size and (int(acc.min()) < INT32_MIN or int(acc.max()) > INT32_MAX):
        raise AccumulatorOverflow(
            f"{name} left int32: min {int(acc.min())}, max {int(acc.max())}")


def _check_range(name: str, arr: np.ndarray, lo: int, hi: int) -> None:
    if arr.size and (int(arr.min()) < lo or int(arr.max()) > hi):
        raise AssertionError(f"{name} outside [{lo}, {hi}]: "
                             f"min {int(arr.min())}, max {int(arr.max())}")


# --------------------------------------------------------------------------
# Spec 2: rounding and quantization (float in, int8 out; used for the input
# and at export time, never inside the forward pass)
# --------------------------------------------------------------------------
def round_half_up(v: np.ndarray) -> np.ndarray:
    """Round half toward +infinity (spec 2.3), on float64, result integer-valued float64.

    `f = floor(v)`; `f + 1` if `v - f >= 0.5`, else `f`. Not `floor(v + 0.5)`, which
    is wrong for 0.49999999999999994, and not `round`/`rint` (other modes).
    """
    v = np.asarray(v, dtype=np.float64)
    f = np.floor(v)
    return np.where(v - f >= 0.5, f + 1.0, f)


def quantize_to_int8(x, s) -> np.ndarray:
    """`x_q = clamp(round_half_up(x / s), -128, 127)` as int8 (spec 2.4).

    `x / s` is a true division in float64, never `x * (1 / s)`. The clamp happens in
    float64, before the conversion, so the conversion is exact. `x` must be finite
    and `s` positive.
    """
    x = np.asarray(x, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("quantize: input contains NaN or Inf")
    if not (np.isfinite(s).all() and (s > 0).all()):
        raise ValueError("quantize: scale must be finite and > 0")
    r = round_half_up(x / s)
    return np.clip(r, INT8_MIN, INT8_MAX).astype(np.int8)


def quantize_input(x, s_in) -> np.ndarray:
    """Quantize a float waveform of 8000 samples to the int8 network input `x` (spec 2.4).

    Accepts shape (8000,) or (8000, 1); returns int8 of shape (8000,).
    """
    x = np.asarray(x)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.shape != (INPUT_LEN,):
        raise ValueError(f"input must have {INPUT_LEN} samples, got shape {x.shape}")
    return quantize_to_int8(x, s_in)


# --------------------------------------------------------------------------
# Spec 3: requantization
# --------------------------------------------------------------------------
def requant(acc: np.ndarray, m0: np.ndarray, n: np.ndarray, lo: int, hi: int,
            detail: bool = False):
    """`clamp((acc * m0 + (1 << (n - 1))) >> n, lo, hi)` per output channel (spec 3.1-3.5).

    `acc`: integer array (..., C). `m0` (int16) and `n` (uint8): one per channel, shape
    (C,). Returns int8 (..., C). With `detail=True` returns `(p, r, q, y)` so a
    mismatch can be located in the order of spec 8.3 (p, then r, then q, then y).

    Everything is int64 (spec 3.2): `p`, `r` and `q` are never narrowed before the
    clamp. `r` is asserted to fit int48.
    """
    if not (-128 <= lo <= hi <= 127):
        raise ValueError(f"bad clamp bounds {lo}, {hi}")
    acc64 = np.asarray(acc).astype(np.int64)
    m64, n64 = np.asarray(m0).astype(np.int64), np.asarray(n).astype(np.int64)
    p = acc64 * m64                                   # int48 product, held in int64
    r = p + np.left_shift(np.int64(1), n64 - 1)       # rounding constant 1 << (n - 1)
    if r.size and (int(r.min()) < INT48_MIN or int(r.max()) > INT48_MAX):
        raise AssertionError("requant: r left int48 range")
    q = r >> n64                                      # arithmetic shift (floor), not truncation
    y = np.clip(q, lo, hi).astype(np.int8)
    return (p, r, q, y) if detail else y


# --------------------------------------------------------------------------
# Spec 5: layers
# --------------------------------------------------------------------------
def conv_padding(l_in: int, k: int, stride: int, padding: str) -> tuple[int, int]:
    """(left, right) zero padding (spec 5.3 / 5.4). `same` follows TensorFlow: extra zero on the right."""
    if padding == "valid":
        return 0, 0
    if padding != "same":
        raise ValueError(f"unknown padding {padding!r}")
    total = max(((l_in + stride - 1) // stride - 1) * stride + k - l_in, 0)
    left = total // 2
    return left, total - left


def conv_out_len(l_in: int, k: int, stride: int, p_left: int, p_right: int) -> int:
    return (l_in + p_left + p_right - k) // stride + 1


def conv_windows(a_in: np.ndarray, k: int, stride: int, p_left: int, p_right: int) -> np.ndarray:
    """The inputs every output reads, as rows of K = k * Cin values (spec 5.3).

    Row `p`, column `j = t * Cin + ci` (tap-major, channel-minor) holds
    `A_in[s * p + t - P][ci]`, or 0 where that index falls outside the input
    (padding is the int8 value 0, spec 5.3). Shape (L_out, K), dtype of `a_in`.
    """
    l_in, cin = a_in.shape
    padded = np.zeros((l_in + p_left + p_right, cin), dtype=a_in.dtype)
    padded[p_left:p_left + l_in] = a_in
    l_out = conv_out_len(l_in, k, stride, p_left, p_right)
    idx = stride * np.arange(l_out)[:, None] + np.arange(k)[None, :]     # index into padded
    return padded[idx].reshape(l_out, k * cin)


def conv_acc(a_in: np.ndarray, W: np.ndarray, bias: np.ndarray, k: int, stride: int,
             padding: str, name: str = "conv") -> np.ndarray:
    """`acc[p][c] = bias[c] + sum_j W[c][j] * x_j` for every output (spec 5.3), int32.

    `W` is (Cout, K) int8 flattened as in spec 5.3, `bias` int32 (Cout,). The sum is
    taken in int64 and asserted to fit int32 afterwards. The order of the chunk
    sums does not matter (spec 5.3, 6.3), so no chunking is done here; the tile
    model reproduces it chunk by chunk and the tests compare the two.
    """
    p_left, p_right = conv_padding(a_in.shape[0], k, stride, padding)
    X = conv_windows(a_in, k, stride, p_left, p_right).astype(np.int64)
    acc = X @ W.astype(np.int64).T + bias.astype(np.int64)
    _check_int32(name, acc)
    return acc.astype(np.int32)


def maxpool(a: np.ndarray, size: int = POOL) -> np.ndarray:
    """Max over groups of `size` positions, stride `size`, no padding (spec 5.5).

    `L_out = floor(L_in / size)`: a trailing partial group is dropped (position 992
    of `conv1`). int8 in, int8 out, no requantization.
    """
    l_out = a.shape[0] // size
    return a[:l_out * size].reshape(l_out, size, a.shape[1]).max(axis=1)


def gap_sum(a3: np.ndarray) -> np.ndarray:
    """`S[c] = sum over the 62 positions of a3[p][c]`, int32 (spec 5.6 step 1)."""
    s = a3.astype(np.int64).sum(axis=0)
    _check_range("gsum", s, 0, GAP_SUM_MAX)
    return s.astype(np.int32)


def dense_acc(g: np.ndarray, W: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """`acc[c] = bias[c] + sum_j W[c][j] * G[j]` (spec 5.7), int32."""
    acc = W.astype(np.int64) @ g.astype(np.int64) + bias.astype(np.int64)
    _check_int32("acc_dense", acc)
    return acc.astype(np.int32)


def argmax_lowest(z: np.ndarray) -> int:
    """Smallest `c` with `z[c] == max(z)` (spec 5.9): scan in order, replace only on strictly greater."""
    best = 0
    for c in range(1, len(z)):
        if int(z[c]) > int(z[best]):
            best = c
    return best


# --------------------------------------------------------------------------
# The exported model (spec 5.10, last paragraph)
# --------------------------------------------------------------------------
LAYER_ARRAYS = ("W", "bias", "m0", "n")


@dataclass
class IntModel:
    """Everything the integer pipeline needs: int8 weights, int32 biases, (m0, n) per channel.

    `layers[name]` holds `W` (Cout, K) int8, `bias` int32 (Cout,), `m0` int16 (Cout,),
    `n` uint8 (Cout,) for conv1, conv2, conv3 and dense; `gap_m0`, `gap_n` are the 32
    per-channel entries of the gap requantization. `s_in` is the input scale, used
    only by `quantize_input`; `meta` carries the scales and calibration notes for
    people, never read by the forward pass.
    """
    layers: dict[str, dict[str, np.ndarray]]
    gap_m0: np.ndarray
    gap_n: np.ndarray
    s_in: float
    meta: dict = field(default_factory=dict)


def validate_model(m: IntModel) -> None:
    """dtype, shape and range checks of every exported array (spec 1.2, 3.3, 5.10)."""
    dims = {name: (cout, k * cin) for name, (k, _, _, cin, cout) in CONVS.items()}
    dims["dense"] = (NUM_CLASSES, DENSE_IN)
    for name, (cout, kk) in dims.items():
        lay = m.layers[name]
        _check_dtype(f"{name}.W", lay["W"], np.int8, (cout, kk))
        _check_dtype(f"{name}.bias", lay["bias"], np.int32, (cout,))
        _check_dtype(f"{name}.m0", lay["m0"], np.int16, (cout,))
        _check_dtype(f"{name}.n", lay["n"], np.uint8, (cout,))
        _check_range(f"{name}.W", lay["W"], -127, 127)          # spec 2.2: never -128
    _check_dtype("gap_m0", m.gap_m0, np.int16, (32,))
    _check_dtype("gap_n", m.gap_n, np.uint8, (32,))
    pairs = [(f"{name}", m.layers[name]["m0"], m.layers[name]["n"]) for name in dims]
    pairs.append(("gap", m.gap_m0, m.gap_n))
    for name, m0, n in pairs:
        _check_range(f"{name}.m0", m0, M0_MIN, M0_MAX)
        _check_range(f"{name}.n", n, N_MIN, N_MAX)
    if not (np.isfinite(m.s_in) and m.s_in > 0):
        raise AssertionError("s_in must be finite and > 0")


def load_model_int(path: str | Path) -> IntModel:
    """Read `model_int.npz` (written by `quantize.py`) and validate it."""
    with np.load(path, allow_pickle=False) as z:
        layers = {name: {k: z[f"{name}_{k}"] for k in LAYER_ARRAYS}
                  for name in (*CONVS, "dense")}
        meta = {key: z[key] for key in z.files
                if not any(key.startswith(f"{n}_") for n in (*CONVS, "dense", "gap"))
                and key != "s_in"}
        model = IntModel(layers=layers, gap_m0=z["gap_m0"], gap_n=z["gap_n"],
                         s_in=float(z["s_in"]), meta=meta)
    validate_model(model)
    # Direct consumers (including RTL vector generation) can bypass the exporter.
    for name, layer in layers.items():
        limit = INT32_MAX - 16_256 * layer["W"].shape[1]
        if np.any(np.abs(layer["bias"].astype(np.int64)) > limit):
            raise ValueError(f"{name}: bias violates spec 6.3")
    for pair in (model.gap_m0, model.gap_n):
        if np.any(pair != pair[0]):
            raise ValueError("gap: all channels must share one (m0, n) per spec 5.6")
    return model


# --------------------------------------------------------------------------
# The forward pass
# --------------------------------------------------------------------------
def trace(x: np.ndarray, model: IntModel, detail: bool = False) -> dict:
    """Run the network on one int8 window and return every tensor of spec 5.10.

    `x`: int8, shape (8000,) or (8000, 1). Keys and shapes are exactly those of the
    spec 5.10 table: `x`, `acc1`, `a1`, `p1`, `acc2`, `a2`, `p2`, `acc3`, `a3`,
    `gsum`, `g`, `acc_dense`, `z`, and `cls` (a Python int, 0..4). With
    `detail=True` the requantization steps are added as `<tensor>_p`, `_r`, `_q`
    for `a1`, `a2`, `a3`, `g` and `z` (spec 8.3 order).
    """
    if not isinstance(x, np.ndarray) or x.dtype != np.int8:
        raise DtypeError(f"x: expected int8, got {getattr(x, 'dtype', type(x))}")
    if x.ndim == 1 and x.shape == (INPUT_LEN,):
        x = x.reshape(INPUT_LEN, 1)
    _check_dtype("x", x, np.int8, TRACE_SPEC["x"][0])

    tr: dict = {"x": x}
    lay = model.layers

    def requant_into(tensor: str, acc: np.ndarray, m0, n, lo: int, hi: int) -> np.ndarray:
        p, r, q, y = requant(acc, m0, n, lo, hi, detail=True)
        if detail:
            tr[f"{tensor}_p"], tr[f"{tensor}_r"], tr[f"{tensor}_q"] = p, r, q
        return y

    a = x
    for i, name in enumerate(CONVS, start=1):
        k, s, padding, _, _ = CONVS[name]
        acc = conv_acc(a, lay[name]["W"], lay[name]["bias"], k, s, padding, name)
        a = requant_into(f"a{i}", acc, lay[name]["m0"], lay[name]["n"], 0, 127)
        tr[f"acc{i}"], tr[f"a{i}"] = acc, a
        _check_dtype(f"acc{i}", acc, np.int32, TRACE_SPEC[f"acc{i}"][0])
        _check_dtype(f"a{i}", a, np.int8, TRACE_SPEC[f"a{i}"][0])
        if i < 3:
            a = maxpool(a)
            tr[f"p{i}"] = a
            _check_dtype(f"p{i}", a, np.int8, TRACE_SPEC[f"p{i}"][0])

    gsum = gap_sum(a)
    g = requant_into("g", gsum, model.gap_m0, model.gap_n, 0, 127)
    tr["gsum"], tr["g"] = gsum, g
    _check_dtype("gsum", gsum, np.int32, (32,))
    _check_dtype("g", g, np.int8, (32,))

    acc_d = dense_acc(g, lay["dense"]["W"], lay["dense"]["bias"])
    z = requant_into("z", acc_d, lay["dense"]["m0"], lay["dense"]["n"], -128, 127)
    tr["acc_dense"], tr["z"] = acc_d, z
    _check_dtype("acc_dense", acc_d, np.int32, (5,))
    _check_dtype("z", z, np.int8, (5,))

    tr["cls"] = argmax_lowest(z)
    return tr


def predict(window, model: IntModel) -> int:
    """Class index for a float window in [-1, 1]: quantize (spec 2.4), then `trace`."""
    return trace(quantize_input(window, model.s_in), model)["cls"]


# --------------------------------------------------------------------------
# Hand-check helper for the review gate
# --------------------------------------------------------------------------
_EXPLAIN_INPUT = {"conv1": "x", "conv2": "p1", "conv3": "p2", "dense": "g"}
_EXPLAIN_OUT = {"conv1": "a1", "conv2": "a2", "conv3": "a3", "dense": "z"}
_EXPLAIN_ACC = {"conv1": "acc1", "conv2": "acc2", "conv3": "acc3", "dense": "acc_dense"}


def explain(model: IntModel, x: np.ndarray, layer: str, p: int, c: int, out=print) -> int:
    """Print every step of one output of `conv1`/`conv2`/`conv3` (position `p`, channel `c`) or `dense`.

    Shows each product `W[c][j] * x_j` with its tap and input channel, the sum,
    the bias, `acc`, then `p`, `r`, `q`, `y` of the requantization, and returns `y`.
    The value is checked against `trace()`. For `dense` pass `p = 0`.
    """
    tr = trace(x, model, detail=True)
    lay = model.layers[layer]
    src = tr[_EXPLAIN_INPUT[layer]]
    if layer == "dense":
        xs = [(f"G[{j}]", int(src[j])) for j in range(DENSE_IN)]
        lo = -128
    else:
        k_, s_, padding, cin, _ = CONVS[layer]
        p_left, _ = conv_padding(src.shape[0], k_, s_, padding)
        xs = []
        for j in range(k_ * cin):
            t, ci = j // cin, j % cin
            i = s_ * p + t - p_left
            ok = 0 <= i < src.shape[0]
            xs.append((f"t={t} ci={ci} i={i}" + ("" if ok else " (padding)"),
                       int(src[i, ci]) if ok else 0))
        lo = 0
    out(f"{layer}: output position {p}, channel {c}   (x_j are the flattened inputs, j = t*Cin + ci)")
    total = 0
    for j, (label, xj) in enumerate(xs):
        w = int(lay["W"][c, j])
        total += w * xj
        out(f"  j={j:>3}  {label:<26} W={w:>5}  x={xj:>5}  W*x={w * xj:>7}")
    bias = int(lay["bias"][c])
    acc = bias + total
    m0, n = int(lay["m0"][c]), int(lay["n"][c])
    pp = acc * m0
    r = pp + (1 << (n - 1))
    q = r >> n
    y = max(lo, min(127, q))
    out(f"  sum of products = {total}   bias = {bias}   acc = {acc}")
    out(f"  m0 = {m0}   n = {n}   p = acc*m0 = {pp}   r = p + (1 << {n - 1}) = {r}   "
        f"q = r >> {n} = {q}   y = clamp(q, {lo}, 127) = {y}")
    got_acc = int(tr[_EXPLAIN_ACC[layer]][p, c] if layer != "dense" else tr["acc_dense"][c])
    got_y = int(tr[_EXPLAIN_OUT[layer]][p, c] if layer != "dense" else tr["z"][c])
    out(f"  trace(): acc = {got_acc}, y = {got_y}   {'MATCH' if (got_acc, got_y) == (acc, y) else 'MISMATCH'}")
    assert (got_acc, got_y) == (acc, y), "explain disagrees with trace()"
    return y


def main() -> int:
    ap = argparse.ArgumentParser(description="Integer reference for the whole network")
    ap.add_argument("model", help="model_int.npz")
    ap.add_argument("--window", help=".npy file with one float window of 8000 samples in [-1, 1]")
    ap.add_argument("--seed", type=int, default=1, help="seed of the random int8 test window when no --window")
    ap.add_argument("--explain", nargs=3, metavar=("LAYER", "POS", "CH"),
                    help="print one output of conv1, conv2, conv3 or dense step by step")
    args = ap.parse_args()

    model = load_model_int(args.model)
    if args.window:
        x = quantize_input(np.load(args.window), model.s_in)
    else:
        x = np.random.default_rng(args.seed).integers(-128, 128, INPUT_LEN).astype(np.int8)
    if args.explain:
        layer, pos, ch = args.explain[0], int(args.explain[1]), int(args.explain[2])
        explain(model, x, layer, pos, ch)
        return 0
    tr = trace(x, model)
    for name, (shape, dtype) in TRACE_SPEC.items():
        t = tr[name]
        print(f"{name:<10} {str(t.shape):<12} {t.dtype}  min {int(t.min()):>11}  max {int(t.max()):>11}")
    print(f"cls        {tr['cls']}   z = {tr['z'].tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

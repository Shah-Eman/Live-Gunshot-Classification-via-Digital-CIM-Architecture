#!/usr/bin/env python3
"""Post-training quantization of the network to `model_int.npz` (runbook Step 1.3, item 1).

Reads a trained `.keras` model and a set of calibration windows, and writes the
integer model that `sw/ref/ref_int.py` runs and that every later implementation
(Python engine model, RTL, HLS, ASIC) must reproduce bit for bit. The numbers
follow `docs/arith_spec.md` exactly:

* weights: int8, one scale per output channel, `s_w[c] = max|w[c]| / 127` (2.2),
  `w_q = clamp(round_half_up(w / s_w), -128, 127)` (2.4);
* biases: int32, `b_q = clamp(round_half_up(b / (s_in * s_w)), +-2^31)` (2.5);
* activations: int8, symmetric, one scale per tensor, `s_a = max_abs_a / 127` (2.2);
* multipliers: per output channel `M = (s_in_layer * s_w[c]) / s_out`, turned into
  `(m0, n)` with `frexp` as in 3.3. `gap` uses `M_gap = s_3 / (62.0 * s_G)` (5.6, D19)
  and `dense` is requantized onto a common logit scale `s_Z` (5.7, D20).

Running it
----------
    # real calibration windows (a .npy of float32, shape (N, 8000), values in [-1, 1]):
    python sw/quant/quantize.py --calib calib_windows.npy

    # no windows yet: a clearly marked PROVISIONAL export on synthetic windows
    python sw/quant/quantize.py --synthetic-calib 1000

    # re-run only the self-checks on an existing file (also for the Step 1.10 model)
    python sw/quant/quantize.py --verify sw/quant/model_int.npz

`make_calib_windows.py` builds the real calibration set from the dataset.
Writes `model_int.npz` and `model_int_report.json` (next to each other).

Calibration (the spec leaves the method open, 2.2)
--------------------------------------------------
* Hidden activations (`conv1`, `conv2`, `conv3` outputs after ReLU, the `gap` mean) and
  the logits: `max_abs_a` is the `--percentile` (default 99.99) of the absolute
  values of that tensor over the calibration windows. `--percentile 100` is the
  plain maximum. Pooling keeps the scale of its input (5.5).
* The network input: by default the fixed full scale of the ADC, `s_in = 1/127`
  (the window is already clamped to [-1, 1]; the input is a hardware quantity
  and the bit depth is the subject of Step 1.7). `--input-scale calibrated` uses the
  percentile of |x| instead.

Self-checks (spec 3.3, 6.3, 6.5; runbook Step 1.3)
--------------------------------------------------
After building the arrays, the script asserts, and stops with an error if any fails:
every `m0` is in [16384, 32767] and every `n` in [1, 46], `m0 / 2^n` matches the real
multiplier to 2^-14; every `|w_q| <= 127`; the bias rule of 6.3 for every channel
(`|b_q| <= 2^31 - 1 - 16256 * K`; the bias is never clamped to make it fit); and,
from the real weights, the worst case of every output channel
`128 * sum|w_q| + |b_q| <= 2^31 - 1`. The limits and the worst cases are recorded in
the report.

File format of `model_int.npz`
------------------------------
For `L` in conv1, conv2, conv3, dense:  `L_W` int8 (Cout, K) with
`W[c][j] = kernel[t][ci][c]`, `j = t * Cin + ci` (spec 5.3), `L_bias` int32 (Cout,),
`L_m0` int16 (Cout,), `L_n` uint8 (Cout,). For gap: `gap_m0` int16 (32,), `gap_n`
uint8 (32,). Also `s_in` (float64, used only to quantize the input window), and for
people only: `scales` / `scale_names`, `s_w_<L>`, `classes`, `calib_source`,
`calib_percentile`, `calib_windows`, `format_version`. `ref_int.load_model_int` reads it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ref"))

from keras_weights import WeightsFormatError, load_keras_weights  # noqa: E402
import ref_int  # noqa: E402
from ref_int import (  # noqa: E402
    CONVS, DENSE_IN, GAP_LEN, INPUT_LEN, INT32_MAX, INT32_MIN, M0_MAX, M0_MIN, N_MAX, N_MIN,
    NUM_CLASSES, IntModel, conv_padding, maxpool, quantize_to_int8, round_half_up, trace,
    validate_model)

FORMAT_VERSION = 1
CLASSES = ("pistol_9mm", "revolver_38spl", "rifle_556_223", "shotgun_12ga", "background")
DEFAULT_MODEL = HERE.parent / "models" / "model_quick.keras"
DEFAULT_OUT = HERE / "model_int.npz"
SEED = 20261117
LAYER_ORDER = ("conv1", "conv2", "conv3", "dense")


class ExportError(RuntimeError):
    """The export broke a rule of the spec. Nothing is written."""


# --------------------------------------------------------------------------
# Spec 3.3: the real multiplier -> (m0, n)
# --------------------------------------------------------------------------
def choose_m0_n(M) -> tuple[np.ndarray, np.ndarray]:
    """`(m0, n)` for each real multiplier `M > 0`, exactly as spec 3.3.

    ```
    (mant, k) = frexp(M)         # M = mant * 2^k, 0.5 <= mant < 1, exact
    e  = k - 1                   # floor(log2 M), exact
    n  = 14 - e
    m0 = round_half_up(M * 2^n)  # exact scaling, lands in [2^14, 2^15)
    if m0 == 32768: m0 = 16384; n = n - 1
    require 1 <= n <= 46
    ```
    `log2` is never used (it is not exact). Returns int16 `m0` and uint8 `n`.
    Raises `ExportError` for an `M` that is not finite and positive or whose `n` is out of range.
    """
    M = np.atleast_1d(np.asarray(M, dtype=np.float64))
    if not (np.isfinite(M).all() and (M > 0).all()):
        raise ExportError("multiplier M must be finite and > 0")
    mant, k = np.frexp(M)
    n = 14 - (k.astype(np.int64) - 1)
    m0 = round_half_up(np.ldexp(M, n)).astype(np.int64)
    renorm = m0 == 32768
    m0 = np.where(renorm, 16384, m0)
    n = np.where(renorm, n - 1, n)
    bad = np.flatnonzero((n < N_MIN) | (n > N_MAX))
    if bad.size:
        raise ExportError(f"shift n out of range [{N_MIN}, {N_MAX}] for channels {bad.tolist()} "
                          f"(M = {M[bad].tolist()}): the scales are wrong, fix the model or the calibration")
    if not ((m0 >= M0_MIN) & (m0 <= M0_MAX)).all():
        raise ExportError("internal error: m0 outside [16384, 32767]")
    return m0.astype(np.int16), n.astype(np.uint8)


# --------------------------------------------------------------------------
# Float forward pass in numpy (only to calibrate and to sanity-check)
# --------------------------------------------------------------------------
def _conv_float(a: np.ndarray, kernel: np.ndarray, bias: np.ndarray, stride: int,
                padding: str) -> np.ndarray:
    n_win, l_in, cin = a.shape
    k, _, cout = kernel.shape
    p_left, p_right = conv_padding(l_in, k, stride, padding)
    padded = np.zeros((n_win, l_in + p_left + p_right, cin))
    padded[:, p_left:p_left + l_in] = a
    l_out = (l_in + p_left + p_right - k) // stride + 1
    idx = stride * np.arange(l_out)[:, None] + np.arange(k)[None, :]
    X = padded[:, idx, :].reshape(n_win, l_out, k * cin)          # tap-major, channel-minor
    return X @ kernel.reshape(k * cin, cout) + bias


def float_forward(weights: dict, windows: np.ndarray) -> dict[str, np.ndarray]:
    """float64 forward pass of the Keras network on windows (N, 8000): the tensors to calibrate.

    Returns `x`, `a1`, `a2`, `a3` (post-ReLU conv outputs), `gap` (mean over the 62 positions)
    and `logits`. Max pooling is applied between the convs exactly as in `cnn1d.py`.
    """
    a = np.asarray(windows, dtype=np.float64)[..., None]
    out = {"x": a[..., 0]}
    for i, name in enumerate(CONVS, start=1):
        _, s, padding, _, _ = CONVS[name]
        w = weights[name]
        a = np.maximum(_conv_float(a, w["kernel"].astype(np.float64),
                                   w["bias"].astype(np.float64), s, padding), 0.0)
        out[f"a{i}"] = a
        if i < 3:
            l_out = a.shape[1] // ref_int.POOL
            a = a[:, :l_out * ref_int.POOL].reshape(a.shape[0], l_out, ref_int.POOL, a.shape[2]).max(axis=2)
    gap = a.mean(axis=1)
    out["gap"] = gap
    d = weights["dense"]
    out["logits"] = gap @ d["kernel"].astype(np.float64) + d["bias"].astype(np.float64)
    return out


def float_forward_batched(weights: dict, windows: np.ndarray, batch: int = 50):
    """`float_forward` in batches; yields the tensor dict of each batch."""
    for start in range(0, len(windows), batch):
        yield float_forward(weights, windows[start:start + batch])


# --------------------------------------------------------------------------
# Calibration windows
# --------------------------------------------------------------------------
def _coloured_noise(g: np.random.Generator, n: int, beta: float) -> np.ndarray:
    spec = np.fft.rfft(g.standard_normal(n))
    f = np.arange(len(spec)) + 1.0
    y = np.fft.irfft(spec * f ** (-beta), n)
    return y / np.abs(y).max()


def synthetic_windows(n: int, seed: int = SEED) -> np.ndarray:
    """A STAND-IN for real calibration windows: gunshot-like transients and background noise.

    Three quarters of the windows hold a decaying noise burst about 50 ms in (the quick
    model's pre-trigger), with random loudness, decay time, spectral tilt and an
    occasional echo or clipping. One quarter is slowly varying coloured noise. The
    values are float32 in [-1, 1]. This is only good enough to exercise the integer
    machinery; scales calibrated on it say nothing about real audio, so an export
    from it is marked PROVISIONAL.
    """
    g = np.random.default_rng(seed)
    t = np.arange(INPUT_LEN) / 16000.0
    out = np.zeros((n, INPUT_LEN))
    for i in range(n):
        ambient = 10 ** g.uniform(-3.5, -2.0) * _coloured_noise(g, INPUT_LEN, g.uniform(0.0, 1.5))
        if i % 4 == 3:
            amp = 10 ** g.uniform(-3.0, -0.7)
            mod = 1.0 + 0.5 * np.sin(2 * np.pi * g.uniform(0.5, 6.0) * t + g.uniform(0, 6.28))
            out[i] = amp * mod * _coloured_noise(g, INPUT_LEN, g.uniform(0.3, 2.0)) + ambient
            continue
        amp = 10 ** g.uniform(-1.5, 0.4)                       # up to 2.5: some windows clip
        tau = g.uniform(0.003, 0.04)
        onset = g.uniform(0.03, 0.07)
        env = np.where(t >= onset, np.exp(-(t - onset) / tau), 0.0)
        shot = env * _coloured_noise(g, INPUT_LEN, g.uniform(0.0, 1.2))
        if g.random() < 0.3:                                    # echo
            delay = int(g.uniform(0.02, 0.12) * 16000)
            shot[delay:] += 0.4 * shot[:-delay]
        out[i] = amp * shot + ambient
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def load_calibration(path: str | Path, max_windows: int, seed: int) -> np.ndarray:
    """A `.npy` of float windows, shape (N, 8000) or (N, 8000, 1), values in [-1, 1]; at most `max_windows`."""
    w = np.load(path)
    if w.ndim == 3 and w.shape[2] == 1:
        w = w[..., 0]
    if w.ndim != 2 or w.shape[1] != INPUT_LEN:
        raise ExportError(f"calibration windows must have shape (N, {INPUT_LEN}), got {w.shape}")
    if len(w) == 0 or max_windows <= 0 or w.dtype.kind != "f":
        raise ExportError("calibration requires nonempty float windows and a positive limit")
    if not np.isfinite(w).all():
        raise ExportError("calibration windows contain NaN or Inf")
    if np.abs(w).max() > 1.0 + 1e-6:
        raise ExportError("calibration windows must lie in [-1, 1] (clamp them as Step 1.1 does)")
    if len(w) > max_windows:
        keep = np.sort(np.random.default_rng(seed).choice(len(w), max_windows, replace=False))
        w = w[keep]
    return np.ascontiguousarray(w, dtype=np.float32)


# --------------------------------------------------------------------------
# Scales and the integer arrays
# --------------------------------------------------------------------------
def percentile_abs(chunks: list[np.ndarray], pct: float) -> float:
    v = np.concatenate([np.abs(c).ravel().astype(np.float32) for c in chunks])
    return float(np.percentile(v, pct)) if pct < 100 else float(v.max())


def activation_scales(weights: dict, windows: np.ndarray, pct: float, input_scale: str) -> dict:
    """`s_in, s1, s2, s3, sG, sZ` from the calibration windows (spec 2.2)."""
    if not 0 < pct <= 100:
        raise ExportError("calibration percentile must be in (0, 100]")
    chunks: dict[str, list] = {k: [] for k in ("x", "a1", "a2", "a3", "gap", "logits")}
    for t in float_forward_batched(weights, windows):
        for k in chunks:
            chunks[k].append(t[k].astype(np.float32))
    scales = {}
    names = {"x": "s_in", "a1": "s1", "a2": "s2", "a3": "s3", "gap": "sG", "logits": "sZ"}
    for key, name in names.items():
        if key == "x" and input_scale == "fullscale":
            max_abs = 1.0
        else:
            max_abs = percentile_abs(chunks[key], pct)
        if not (np.isfinite(max_abs) and max_abs > 0):
            raise ExportError(f"calibration found max |{key}| = {max_abs}: the tensor is dead or "
                              f"invalid, a scale cannot be chosen")
        scales[name] = max_abs / 127.0
    return scales


def quantize_layer(kernel: np.ndarray, bias: np.ndarray, s_in_layer: float, s_out: float):
    """int8 weights, int32 biases and `(m0, n)` of one layer, exactly spec 2.2, 2.4, 2.5, 3.3.

    `kernel` is the Keras kernel (k, Cin, Cout) or (n_in, n_out). Returns
    `W (Cout, K) int8, bias int32, m0 int16, n uint8, s_w (Cout,) float64`.
    """
    cout = kernel.shape[-1]
    w = kernel.astype(np.float64).reshape(-1, cout)          # (K, Cout); row index j = t*Cin + ci
    max_abs = np.abs(w).max(axis=0)
    s_w = np.where(max_abs == 0.0, 1.0, max_abs / 127.0)    # 2.2
    Wq = quantize_to_int8(w, s_w[None, :])                   # 2.4: w / s_w, then round, clamp
    s_b = s_in_layer * s_w                                    # 2.5: s_in * s_w, in that order
    b_q = np.clip(round_half_up(bias.astype(np.float64) / s_b), INT32_MIN, INT32_MAX).astype(np.int32)
    M = (s_in_layer * s_w) / s_out                            # 3.3: (s_in * s_w) / s_out
    m0, n = choose_m0_n(M)
    return np.ascontiguousarray(Wq.T), b_q, m0, n, s_w


def quantize_model(weights: dict, scales: dict) -> tuple[IntModel, dict]:
    """Build the whole `IntModel` from float weights and activation scales."""
    chain = {"conv1": (scales["s_in"], scales["s1"]), "conv2": (scales["s1"], scales["s2"]),
             "conv3": (scales["s2"], scales["s3"]), "dense": (scales["sG"], scales["sZ"])}
    layers, s_w_all = {}, {}
    for name in LAYER_ORDER:
        s_in_l, s_out = chain[name]
        W, b, m0, n, s_w = quantize_layer(weights[name]["kernel"], weights[name]["bias"], s_in_l, s_out)
        layers[name] = {"W": W, "bias": b, "m0": m0, "n": n}
        s_w_all[name] = s_w
    # gap (5.6): M_gap = s_3 / (62.0 * s_G): first 62.0 * s_G, then s_3 divided by that
    m_gap = scales["s3"] / (float(GAP_LEN) * scales["sG"])
    gm0, gn = choose_m0_n(np.full(DENSE_IN, m_gap))
    model = IntModel(layers=layers, gap_m0=gm0, gap_n=gn, s_in=float(scales["s_in"]))
    return model, {"s_w": s_w_all, "M_gap": m_gap}


# --------------------------------------------------------------------------
# Self-checks (spec 3.3, 6.3, 6.5)
# --------------------------------------------------------------------------
def check_model(model: IntModel, real_multipliers: dict | None = None) -> dict:
    """Assert every rule the exporter owes the spec; return the numbers it checked against.

    Works on the integer arrays alone, so it also verifies a `model_int.npz` produced
    earlier (`--verify`). `real_multipliers` (name -> float64 array of the real M) adds the
    `m0 / 2^n` accuracy check when the float multipliers are at hand.
    """
    validate_model(model)                                     # dtypes, shapes, |w| <= 127, m0/n ranges
    report: dict = {}
    for name in LAYER_ORDER:
        lay = model.layers[name]
        K = lay["W"].shape[1]
        limit = INT32_MAX - 16_256 * K                        # 6.3: |b_q| <= 2^31 - 1 - 16,256 K
        bias_abs = np.abs(lay["bias"].astype(np.int64))
        if int(bias_abs.max()) > limit:
            bad = np.flatnonzero(bias_abs > limit).tolist()
            raise ExportError(f"{name}: bias rule of spec 6.3 broken for channels {bad} "
                              f"(|b_q| max {int(bias_abs.max())} > {limit}); the bias is never clamped to fit")
        worst = 128 * np.abs(lay["W"].astype(np.int64)).sum(axis=1) + bias_abs     # runbook 1.3 / spec 6.5
        if int(worst.max()) > INT32_MAX:
            bad = np.flatnonzero(worst > INT32_MAX).tolist()
            raise ExportError(f"{name}: worst-case accumulator exceeds int32 for channels {bad} "
                              f"(max {int(worst.max())})")
        report[name] = {
            "K": int(K), "bias_limit_6_3": int(limit), "bias_abs_max": int(bias_abs.max()),
            "worst_case_acc_max": int(worst.max()), "worst_case_acc_int32_bound": INT32_MAX,
            "worst_case_acc_per_channel": [int(v) for v in worst],
            "m0_min": int(lay["m0"].min()), "m0_max": int(lay["m0"].max()),
            "n_min": int(lay["n"].min()), "n_max": int(lay["n"].max()),
        }
    report["gap"] = {"m0": int(model.gap_m0[0]), "n": int(model.gap_n[0]),
                     "all_channels_equal": bool((model.gap_m0 == model.gap_m0[0]).all()
                                                and (model.gap_n == model.gap_n[0]).all()),
                     "gsum_max": ref_int.GAP_SUM_MAX}
    if not report["gap"]["all_channels_equal"]:
        raise ExportError("gap: all 32 channels must share one (m0, n) (spec 5.6)")
    if real_multipliers:
        for name, M in real_multipliers.items():
            m0, n = (model.gap_m0, model.gap_n) if name == "gap" else \
                (model.layers[name]["m0"], model.layers[name]["n"])
            approx = m0.astype(np.float64) * np.exp2(-n.astype(np.float64))
            rel = float(np.max(np.abs(approx - M) / M))
            if rel > 2.0 ** -14:
                raise ExportError(f"{name}: m0 / 2^n differs from M by {rel:.3e} (> 2^-14)")
            report[name if name == "gap" else name]["max_rel_error_m0_n"] = rel
    return report


# --------------------------------------------------------------------------
# Sanity numbers (NOT accuracy)
# --------------------------------------------------------------------------
def sanity(model: IntModel, weights: dict, scales: dict, windows: np.ndarray, n: int = 100) -> dict:
    """How closely the integer pipeline follows the float network on calibration windows.

    This is a bug detector for scales, shifts and layouts, not an accuracy figure and not
    a result: the windows are the calibration windows and nothing here is a class label.
    """
    sub = windows[:n]
    fl = float_forward(weights, sub)
    sat = {k: 0.0 for k in ("a1", "a2", "a3", "g")}
    zero = {k: 0.0 for k in ("a1", "a2", "a3", "g")}
    z_int = np.zeros((len(sub), NUM_CLASSES))
    agree = 0
    for i, w in enumerate(sub):
        tr = trace(ref_int.quantize_input(w, model.s_in), model)
        z_int[i] = tr["z"].astype(np.float64) * scales["sZ"]
        agree += int(tr["cls"] == int(np.argmax(fl["logits"][i])))
        for k in sat:
            sat[k] += float(np.mean(tr[k] == 127)) / len(sub)
            zero[k] += float(np.mean(tr[k] == 0)) / len(sub)
    rms = float(np.sqrt(np.mean((z_int - fl["logits"]) ** 2)) / np.sqrt(np.mean(fl["logits"] ** 2)))
    return {"windows": int(len(sub)),
            "logit_relative_rms_error_int_vs_float": rms,
            "argmax_agreement_int_vs_float": agree / len(sub),
            "fraction_at_127": sat, "fraction_at_0": zero,
            "note": "informational only: calibration windows, no labels, not an accuracy"}


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------
def save_npz(path: Path, model: IntModel, scales: dict, extra: dict, meta: dict) -> None:
    arrays: dict[str, np.ndarray] = {}
    for name in LAYER_ORDER:
        for key in ref_int.LAYER_ARRAYS:
            arrays[f"{name}_{key}"] = model.layers[name][key]
    arrays["gap_m0"], arrays["gap_n"] = model.gap_m0, model.gap_n
    arrays["s_in"] = np.float64(model.s_in)
    names = ["s_in", "s1", "s2", "s3", "sG", "sZ"]
    arrays["scales"] = np.array([scales[k] for k in names], dtype=np.float64)
    arrays["scale_names"] = np.array(names)
    for name in LAYER_ORDER:
        arrays[f"s_w_{name}"] = extra["s_w"][name]
    arrays["classes"] = np.array(CLASSES)
    arrays["calib_source"] = np.array(meta["calib_source"])
    arrays["calib_percentile"] = np.float64(meta["percentile"])
    arrays["calib_windows"] = np.int64(meta["n_windows"])
    arrays["format_version"] = np.int64(FORMAT_VERSION)
    np.savez(path, **arrays)


def build(model_path: Path, windows: np.ndarray, source: str, pct: float, input_scale: str,
          out: Path) -> dict:
    weights = load_keras_weights(model_path)
    scales = activation_scales(weights, windows, pct, input_scale)
    model, extra = quantize_model(weights, scales)
    # the real multipliers, recomputed for the m0 / 2^n accuracy check
    mult = {}
    chain = {"conv1": (scales["s_in"], scales["s1"]), "conv2": (scales["s1"], scales["s2"]),
             "conv3": (scales["s2"], scales["s3"]), "dense": (scales["sG"], scales["sZ"])}
    for name, (s_i, s_o) in chain.items():
        mult[name] = (s_i * extra["s_w"][name]) / s_o
    mult["gap"] = np.full(DENSE_IN, extra["M_gap"])
    checks = check_model(model, mult)
    fid = sanity(model, weights, scales, windows)
    meta = {"calib_source": source, "percentile": pct, "n_windows": len(windows)}
    save_npz(out, model, scales, extra, meta)
    reloaded = ref_int.load_model_int(out)                    # the file must read back and validate
    for name in LAYER_ORDER:
        for key in ref_int.LAYER_ARRAYS:
            assert np.array_equal(reloaded.layers[name][key], model.layers[name][key]), (name, key)
    assert np.array_equal(reloaded.gap_m0, model.gap_m0) and np.array_equal(reloaded.gap_n, model.gap_n)
    report = {
        "calibration": {"source": source, "windows": int(len(windows)), "percentile": pct,
                        "input_scale": input_scale,
                        "provisional": source.startswith("SYNTHETIC")},
        "scales": {k: scales[k] for k in ("s_in", "s1", "s2", "s3", "sG", "sZ")},
        "layers": checks, "sanity": fid,
        "accuracy_reported": False,
        "note": "The quick model's accuracy is never reported (runbook Step 1.1 and 1.3).",
    }
    out.with_name("model_int_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def print_summary(report: dict) -> None:
    cal = report["calibration"]
    tag = "  *** PROVISIONAL: synthetic calibration windows ***" if cal["provisional"] else ""
    print(f"calibration: {cal['source']}, {cal['windows']} windows, percentile {cal['percentile']}{tag}")
    print("scales:", {k: f"{v:.6g}" for k, v in report["scales"].items()})
    print(f"{'layer':<6} {'K':>4} {'m0 range':>15} {'n range':>8} {'|bias| max':>12} {'worst acc':>14}")
    for name in LAYER_ORDER:
        r = report["layers"][name]
        print(f"{name:<6} {r['K']:>4} {r['m0_min']:>7}..{r['m0_max']:<7} {r['n_min']:>3}..{r['n_max']:<3} "
              f"{r['bias_abs_max']:>12,} {r['worst_case_acc_max']:>14,}")
    g = report["layers"]["gap"]
    print(f"gap    m0 {g['m0']}, n {g['n']} (all 32 channels)")
    s = report["sanity"]
    print(f"sanity (not accuracy): logit rel. RMS error {s['logit_relative_rms_error_int_vs_float']:.4f}, "
          f"argmax agreement int vs float {s['argmax_agreement_int_vs_float']:.2f} on {s['windows']} windows")
    print("fraction of activations at 127:", {k: round(v, 4) for k, v in s["fraction_at_127"].items()})
    print("all spec checks passed (m0/n ranges, bias rule 6.3, worst-case acc < 2^31)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Quantize the network to model_int.npz")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help=".keras file (default: model_quick.keras)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output model_int.npz")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--calib", help="calibration windows .npy, float32 (N, 8000) in [-1, 1]")
    src.add_argument("--synthetic-calib", type=int, metavar="N",
                     help="calibrate on N synthetic windows: PROVISIONAL, not real audio")
    src.add_argument("--verify", metavar="NPZ", help="only re-run the self-checks on an existing model_int.npz")
    ap.add_argument("--percentile", type=float, default=99.99, help="activation percentile, 100 = max")
    ap.add_argument("--input-scale", choices=("fullscale", "calibrated"), default="fullscale")
    ap.add_argument("--max-windows", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    try:
        if args.verify:
            report = check_model(ref_int.load_model_int(args.verify))
            print(f"{args.verify}: all spec checks passed")
            for name in LAYER_ORDER:
                r = report[name]
                print(f"  {name:<6} worst-case acc {r['worst_case_acc_max']:>12,} (bound {INT32_MAX:,}), "
                      f"|bias| max {r['bias_abs_max']:,} (limit {r['bias_limit_6_3']:,})")
            return 0
        if args.calib:
            windows, source = load_calibration(args.calib, args.max_windows, args.seed), f"real windows: {args.calib}"
        elif args.synthetic_calib is not None:
            if args.synthetic_calib <= 0:
                ap.error("--synthetic-calib must be positive")
            windows, source = synthetic_windows(args.synthetic_calib, args.seed), "SYNTHETIC (stand-in for real windows)"
        else:
            ap.error("give --calib windows.npy (real) or --synthetic-calib N (provisional)")
        report = build(Path(args.model), windows, source, args.percentile, args.input_scale, Path(args.out))
    except (ExportError, WeightsFormatError, ValueError, KeyError, OSError, AssertionError) as exc:
        print(f"EXPORT FAILED: {exc}", file=sys.stderr)
        return 1
    print_summary(report)
    print(f"wrote {args.out} and model_int_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Generate testbench data for the Step 1.3 integer network. See docs/file_formats.md."""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw/ref"))
import ref_int as ref
from tile_cases import SEED, edge_batch
from tile_model import ROWS, COLS, bitserial_dot

CLASSES = ("pistol_9mm", "revolver_38spl", "rifle_556_223", "shotgun_12ga", "background")
OUTPUTS = {"conv1": ("acc1", "a1"), "conv2": ("acc2", "a2"),
           "conv3": ("acc3", "a3"), "gap": ("gsum", "g"), "dense": ("acc_dense", "z")}
QUICK = ROOT / "sw/quant/model_int.npz"


def lines(data, width):
    """One fixed-width word per LF-terminated line, most significant byte first."""
    if len(data) % width:
        raise ValueError("incomplete word")
    return (data.hex("\n", -width) + "\n").encode("ascii")


def records(*fields):
    """Interleave equal-length scalar fields without native alignment or padding."""
    dtype = np.dtype([(str(i), kind) for i, (kind, _) in enumerate(fields)])
    words = np.empty(fields[0][1].size, dtype=dtype)
    for i, (_, values) in enumerate(fields):
        words[str(i)] = values.ravel()
    return lines(words.tobytes(), dtype.itemsize)


def emit_parameters(out, model):
    for name, layer in model.layers.items():
        w = layer["W"]  # [output channel, flattened input]
        w = np.pad(w, ((0, -len(w) % COLS), (0, -w.shape[1] % ROWS)))
        # [column group, column, row chunk, row] -> [group, chunk, row, column]
        slots = w.reshape(len(w) // COLS, COLS, -1, ROWS).transpose(0, 2, 3, 1)
        (out / f"weights_{name}.mem").write_bytes(lines(slots.tobytes(), COLS))
        (out / f"requant_{name}.mem").write_bytes(
            records((">i2", layer["m0"]), ("u1", layer["n"]), (">i4", layer["bias"])))
    (out / "requant_gap.mem").write_bytes(
        records((">i2", model.gap_m0), ("u1", model.gap_n), (">i4", np.zeros_like(model.gap_n))))


def emit_tiles(out, count, seed):
    rng = np.random.default_rng(seed)
    w, a = edge_batch()
    directed = len(a)
    w = np.concatenate((w, rng.integers(-128, 128, (count, ROWS, COLS), dtype=np.int8)))
    a = np.concatenate((a, rng.integers(-128, 128, (count, ROWS), dtype=np.int8)))
    with (out / "tile_rand.hex").open("wb") as f:
        for start in range(0, len(a), 256):
            weights, x = w[start:start + 256], a[start:start + 256]
            t = bitserial_dot(weights, x)
            for matrix, vector, result in zip(weights, x, t):
                word = matrix.tobytes() + vector.tobytes() + result.astype(">i4").tobytes()
                f.write(lines(word, len(word)))
    return directed


def inputs(model, seed, windows, limit):
    n = ref.INPUT_LEN
    spike = np.zeros(n, np.int8)
    spike[n // 2] = 127
    vectors = [np.full(n, val, np.int8) for val in (-128, 127, 0)] + [spike]
    rng = np.random.default_rng(seed + 1)
    for low, high in [(-4, 4), (-16, 16), (-64, 64), (-128, 127)]:
        vectors.append(rng.integers(low, high + 1, n, dtype=np.int8))
    if windows is not None:
        w = np.load(windows, mmap_mode="r", allow_pickle=False)
        if w.shape[1:] not in ((n,), (n, 1)) or not len(w):
            raise ValueError(f"expected nonempty windows (N, {n}) or (N, {n}, 1)")
        for row in w[:limit]:
            if row.dtype == np.int8:
                vectors.append(row.reshape(n))
            elif row.dtype.kind == "f" and np.isfinite(row).all() and np.abs(row).max() <= 1:
                vectors.append(ref.quantize_input(row, model.s_in))
            else:
                raise ValueError("windows must be int8 or finite floats in [-1, 1]")
    return np.stack(vectors)


def emit(model_path, out, *, windows=None, limit=4, count=10000, seed=SEED):
    if min(limit, count) < 1 or seed < 0:
        raise ValueError("counts must be positive and seed nonnegative")
    model = ref.load_model_int(model_path)
    if "classes" in model.meta and tuple(model.meta["classes"]) != CLASSES:
        raise ValueError("class order differs from docs/file_formats.md")
    x = inputs(model, seed, windows, limit)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    emit_parameters(out, model)
    directed = emit_tiles(out, count, seed)
    (out / "inputs.hex").write_bytes(lines(x.tobytes(), 1))
    with ExitStack() as stack:
        files = {name: stack.enter_context((out / f"expected_{name}.hex").open("wb"))
                 for name in (*OUTPUTS, "pool1", "pool2", "logits")}
        for row in x:
            tr = ref.trace(row, model)
            for name, (acc, y) in OUTPUTS.items():
                files[name].write(records((">i4", tr[acc]), ("i1", tr[y])))
            for i in (1, 2):
                files[f"pool{i}"].write(lines(tr[f"p{i}"].tobytes(), 1))
            files["logits"].write(lines(tr["z"].tobytes() + bytes([tr["cls"]]), 6))
    (out / "expected_l1.hex").write_bytes((out / "expected_conv1.hex").read_bytes())
    info = dict(format_version=1, seed=seed, directed_tiles=directed, random_tiles=count,
                inputs=len(x), window_inputs=len(x) - 8, classes=CLASSES,
                calibration=str(model.meta.get("calib_source", "unspecified")))
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=QUICK)
    parser.add_argument("--out", type=Path, default=ROOT / "build/vectors/quick")
    parser.add_argument("--windows", type=Path, help="optional .npy input windows")
    parser.add_argument("--limit", type=int, default=4, help="maximum supplied windows")
    parser.add_argument("--tiles", type=int, default=10000, help="random cases in addition to directed cases")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    info = emit(args.model, args.out, windows=args.windows, limit=args.limit,
                count=args.tiles, seed=args.seed)
    print(args.out, json.dumps(info))


if __name__ == "__main__":
    main()

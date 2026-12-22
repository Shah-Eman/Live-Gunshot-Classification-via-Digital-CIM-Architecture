#!/usr/bin/env python3
"""Build the REAL calibration windows for `quantize.py` (runbook Step 1.3, item 1).

"Calibrate the activation scales on real windows." This script cuts them with the
very same code as the quick model (`sw/models/train_quick.py`: edge shot times, C3GD
pre-roll, Cadre onset, random background crops, 16 kHz mono, clamped to [-1, 1]) and
keeps a class-balanced random subset of the quick model's *training* split (never the
held-out 20 %, so calibration does not touch validation windows).

Needs the dataset and Keras (the same environment as `train_quick.py`):

    python sw/quant/make_calib_windows.py \\
        --manifest ../Dataset-Final/manifest.csv \\
        --edge-labels ../Dataset/edge-collected-gunshot-audio/gunshot-audio-labels-only.csv \\
        --out sw/quant/calib_windows.npy --per-class 200

then

    python sw/quant/quantize.py --calib sw/quant/calib_windows.npy

The output is a float32 array of shape (N, 8000) with values in [-1, 1]. It is large
(about 32 KB per window): do not commit it. For the Step 1.10 model, run it again with the
windows of the final pipeline (Step 1.6) instead.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
sys.path.insert(0, str(HERE.parent / "data"))


def stratified_subset(y: np.ndarray, idx: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """At most `per_class` indices of `idx` for every class in `y`, chosen at random, returned sorted."""
    g = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y[idx]):
        pool = idx[y[idx] == c]
        take = min(per_class, len(pool))
        keep.extend(g.choice(pool, take, replace=False))
    return np.sort(np.asarray(keep, dtype=np.int64))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--edge-labels", required=True)
    ap.add_argument("--out", default=str(HERE / "calib_windows.npy"))
    ap.add_argument("--per-class", type=int, default=200, help="windows per class (default 200, 1000 in all)")
    ap.add_argument("--max-background", type=int, default=6000)
    ap.add_argument("--shots-per-clip", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    import train_quick as tq                      # imports Keras through cnn1d: same environment as training
    from manifest import load_manifest

    rows = load_manifest(args.manifest)
    X, y, names, skipped = tq.build_windows(
        rows, tq.read_edge_labels(args.edge_labels), max_background=args.max_background,
        shots_per_clip=args.shots_per_clip, workers=args.workers, seed=tq.SEED)
    train_idx, _ = tq.random_split(y, 0.2, tq.SEED)      # the same split as the quick model
    keep = stratified_subset(y, np.asarray(train_idx), args.per_class, tq.SEED)
    windows = np.ascontiguousarray(X[keep, :, 0], dtype=np.float32)
    assert windows.shape[1] == 8000 and np.isfinite(windows).all() and np.abs(windows).max() <= 1.0
    np.save(args.out, windows)
    counts = {names[c]: int(np.sum(y[keep] == c)) for c in range(len(names))}
    print(f"wrote {args.out}: {windows.shape}, per class {counts}, skipped clips {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

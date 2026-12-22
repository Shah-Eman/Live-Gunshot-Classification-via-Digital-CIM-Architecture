"""Replay the Step 2.1 single-tile mapping from Step 1.5 files, independently of ref_int."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal

# name, first slot, output positions, channels, chunks, stride, left padding
LAYERS = (
    ("conv1", 0, 993, 16, 4, 8, 0),
    ("conv2", 4, 248, 32, 9, 1, 4),
    ("conv3", 22, 62, 32, 18, 1, 4),
    ("dense", 58, 1, 5, 2, 1, 0),
)


def read(path, dtype, shape):
    data = bytes.fromhex(path.read_text(encoding="ascii"))
    return np.frombuffer(data, dtype=dtype).reshape(shape)


def requant(acc, m0, n):
    # §3.4: signed int64 throughout, including the rounding constant and shift.
    rounded = acc * m0 + (np.int64(1) << (n - 1))
    return rounded >> n


def check_output(directory, name, sums):
    table = read(directory / f"requant_{name}.mem",
                 [("m0", ">i2"), ("n", "u1"), ("bias", ">i4")], (sums.shape[-1],))
    acc = sums + table["bias"].astype(np.int64)
    q = requant(acc, table["m0"].astype(np.int64), table["n"].astype(np.int64))
    y = q.clip(-128 if name == "dense" else 0, 127)
    expected = read(directory / f"expected_{name}.hex",
                    [("acc", ">i4"), ("y", "i1")], sums.shape)
    assert_array_equal(acc, expected["acc"], err_msg=f"{name} accumulator")
    assert_array_equal(y, expected["y"], err_msg=f"{name} output")
    return y


def replay(directory):
    # Halfway values round toward positive infinity, including negative logits.
    assert_array_equal(requant(np.array([-5, -3, -1, 1, 3], dtype=np.int64),
                               np.int64(16384), np.int64(15)), [-2, -1, 0, 1, 2])
    count = json.loads((directory / "manifest.json").read_text())["inputs"]
    if count < 1:
        raise ValueError("empty vector set")
    x = read(directory / "inputs.hex", "i1", (count, 8000, 1)).astype(np.int64)
    slots = np.concatenate([
        read(directory / f"weights_{name}.mem", "i1", (chunks * ((channels + 15) // 16), 16, 16))
        for name, _, _, channels, chunks, _, _ in LAYERS
    ])
    # All inputs share the same address sequence. Count transactions per input.
    act_reads = weight_reads = 0
    for name, base, length, channels, chunks, stride, pad in LAYERS:
        flat = x.reshape(count, -1)
        sums = np.zeros((count, length, channels), dtype=np.int64)
        for group in range((channels + 15) // 16):
            first = 16 * group
            valid = min(16, channels - first)
            for h in range(chunks):
                slot = base + group * chunks + h
                weight_reads += length
                # Padded chunks take a slot interval but no activation transaction.
                offsets = (np.arange(length) * stride - pad) * x.shape[-1] + 16 * h
                real = (offsets >= 0) & (offsets + 16 <= flat.shape[1])
                act_reads += int(real.sum())
                rows = flat[:, offsets[real, None] + np.arange(16)]
                sums[:, real, first:first + valid] += rows @ slots[slot, :, :valid]
        x = check_output(directory, name, sums)
        if name in ("conv1", "conv2"):
            # Four positions per maximum. Drop conv1 position 992.
            x = x[:, :length // 4 * 4].reshape(count, length // 4, 4, channels).max(axis=2)
            act_reads += x.shape[1] * 4 * (channels // 16)
            pool = "pool" + name[-1]
            assert_array_equal(x, read(directory / f"expected_{pool}.hex", "i1", x.shape),
                               err_msg=pool)
        elif name == "conv3":
            act_reads += length * (channels // 16)
            x = check_output(directory, "gap", x.sum(axis=1, keepdims=True))

    act_reads += 1  # one packed logit read for the signed argmax
    logits = x[:, 0, :]
    gold = read(directory / "expected_logits.hex", [("z", "i1", 5), ("cls", "u1")], (count,))
    assert_array_equal(logits, gold["z"], err_msg="logits")
    assert_array_equal(logits.argmax(axis=1), gold["cls"], err_msg="class")
    assert_array_equal([weight_reads, act_reads], [10670, 12163], err_msg="reads per input")
    print(f"PASS: {count} inputs, all layer outputs, accumulators, logits and classes")
    print(f"Logical reads per input: {weight_reads} weight slots, {act_reads} activation vectors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[2] / "build/vectors/quick")
    replay(parser.parse_args().directory)

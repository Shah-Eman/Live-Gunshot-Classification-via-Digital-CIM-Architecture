"""Independent reader and round-trip checks for every Step 1.5 memory image."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal as equal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emit
import ref_int as ref
from tile_cases import edge_batch


def read(path, dtype):
    """Read fixed-width lines with explicit byte order, including packed records."""
    dt = np.dtype(dtype)
    raw = path.read_bytes()
    if not raw or not raw.endswith(b"\n"):
        raise ValueError(path)
    if any(len(line) != dt.itemsize * 2 for line in raw.splitlines()):
        raise ValueError(path)
    return np.frombuffer(bytes.fromhex(raw.decode("ascii")), dtype=dt)


class RoundTrip(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.model = ref.load_model_int(emit.QUICK)

    def test_parameters_and_tiles(self):
        out, model = self.out, self.model
        emit.emit(emit.QUICK, out, count=13)
        for name, layer in model.layers.items():
            rows = read(out / f"weights_{name}.mem", ("i1", 16))
            w = layer["W"]
            # Decode each address independently of the exporter's transpose.
            for address, row in enumerate(rows):
                group, j = divmod(address, w.shape[1])
                start = 16 * group
                valid = w[start:start + 16, j]
                equal(row[:len(valid)], valid)
                equal(row[len(valid):], 0)
            self.assertEqual(len(rows), ((len(w) + 15) // 16) * w.shape[1])
        tables = dict(model.layers, gap=dict(m0=model.gap_m0, n=model.gap_n, bias=np.zeros(32)))
        for name, table in tables.items():
            got = read(out / f"requant_{name}.mem", [("m0", ">i2"), ("n", "u1"), ("bias", ">i4")])
            for field in got.dtype.names:
                equal(got[field], table[field])
        tile = read(out / "tile_rand.hex", [("w", "i1", (16, 16)), ("a", "i1", 16), ("t", ">i4", 16)])
        w, a = edge_batch()
        self.assertEqual(len(tile), len(a) + 13)
        equal(tile["w"][:len(a)], w)
        equal(tile["a"][:len(a)], a)
        equal(tile["t"], np.einsum("brc,br->bc", tile["w"], tile["a"], dtype=np.int64))

    def test_every_trace_and_windows(self):
        out = self.out
        windows = np.linspace(-1, 1, 16000, dtype=np.float32).reshape(2, 8000, 1)
        np.save(out / "fixture.npy", windows)
        emit.emit(emit.QUICK, out, windows=out / "fixture.npy", count=2)
        x = read(out / "inputs.hex", "i1").reshape(10, 8000)
        for i, val in enumerate((-128, 127, 0)):
            equal(x[i], val)
        self.assertEqual(np.count_nonzero(x[3]), 1)
        self.assertEqual(x[3, 4000], 127)
        for row, (lo, hi) in zip(x[4:8], [(-4, 4), (-16, 16), (-64, 64), (-128, 127)]):
            self.assertEqual((row.min(), row.max()), (lo, hi))
        for i, row in enumerate(windows):
            equal(x[8 + i], ref.quantize_input(row, self.model.s_in))
        traces = [ref.trace(row, self.model) for row in x]
        for name, acc, y in [("conv1", "acc1", "a1"), ("l1", "acc1", "a1"),
                             ("conv2", "acc2", "a2"), ("conv3", "acc3", "a3"),
                             ("gap", "gsum", "g"), ("dense", "acc_dense", "z")]:
            words = read(out / f"expected_{name}.hex", [("acc", ">i4"), ("y", "i1")])
            for field, key in [("acc", acc), ("y", y)]:
                equal(words[field], np.stack([tr[key] for tr in traces]).ravel())
        for i in (1, 2):
            equal(read(out / f"expected_pool{i}.hex", "i1"),
                  np.stack([tr[f"p{i}"] for tr in traces]).ravel())
        logits = read(out / "expected_logits.hex", [("z", "i1", 5), ("cls", "u1")])
        equal(logits["z"], [tr["z"] for tr in traces])
        equal(logits["cls"], [tr["cls"] for tr in traces])
        self.assertEqual(json.loads((out / "manifest.json").read_text())["window_inputs"], 2)

    def test_alternate_model_and_int8_windows(self):
        with np.load(emit.QUICK) as data:
            arrays = dict(data)
        arrays["dense_bias"][0] += 17
        path = self.out / "other.npz"
        np.savez(path, **arrays)
        x = np.arange(8000).astype(np.int8)
        np.save(self.out / "x.npy", x[None])
        emit.emit(path, self.out, windows=self.out / "x.npy", count=1)
        equal(read(self.out / "inputs.hex", "i1")[-8000:], x)
        got = read(self.out / "expected_dense.hex", [("acc", ">i4"), ("y", "i1")])
        equal(got["acc"][-5:], ref.trace(x, ref.load_model_int(path))["acc_dense"])

    def test_bad_window_shape(self):
        np.save(self.out / "bad.npy", np.zeros((1, 3200), np.int8))
        with self.assertRaises(ValueError):
            emit.emit(emit.QUICK, self.out, windows=self.out / "bad.npy", count=1)


if __name__ == "__main__":
    unittest.main()

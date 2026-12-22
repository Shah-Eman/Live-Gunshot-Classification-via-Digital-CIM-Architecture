#!/usr/bin/env python3
"""Tests for `ref_int.py` (runbook Step 1.3, verification-ladder rung 2).

Run from the repo root with nothing but numpy (stdlib `unittest`):

    python sw/ref/test_ref_int.py                 # everything, about 40 s
    python -m unittest discover -s sw/ref -v

Review-gate items covered here
------------------------------
* No floats in the forward pass: dtype asserts at every step, and `trace` rejects any
  non-int8 input (`Trace`, `Overflow`).
* The independent nested-loop versions match `ref_int.py` exactly on 100 random inputs
  each (`IndependentVersions`).
* A hand-computed output of `conv1` and of `dense` matches `trace()`: `explain()` prints the
  hand computation and asserts it equals `trace()` (`Explain`); the hand-computed worked example of
  spec 7 is checked too (`SpecExamples`).
* The argmax tie rule, with a forced tie (`Argmax`).
* Every row of spec 8.2 that belongs to this step: quantization and rounding edge cases,
  requantization (ties, arithmetic shift, saturation, ReLU), first and last window of every
  conv layer, every padded position of `conv2` and `conv3`, the dropped position 992 of
  `conv1`, argmax ties, and the worst-case accumulator.
* The chunk layout of spec 5.3 reproduced on the bit-serial tile model, chunk by chunk.

Every random draw uses a fixed seed, so a failure reproduces exactly. Tests that need
`sw/quant/model_int.npz` skip themselves if it is not there.
"""
from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ref_int as R  # noqa: E402
import ref_int_indep as I  # noqa: E402
from ref_int import (  # noqa: E402
    CONVS, AccumulatorOverflow, DtypeError, IntModel, argmax_lowest, conv_padding, conv_windows,
    maxpool, quantize_input, quantize_to_int8, requant, round_half_up, trace)

SEED = 20261117
MODEL_NPZ = HERE.parent / "quant" / "model_int.npz"


def rng(offset: int = 0) -> np.random.Generator:
    return np.random.default_rng(SEED + offset)


def random_model(seed: int = 0, bias_scale: int = 100_000) -> IntModel:
    """A valid IntModel with random int8 weights, spread biases and per-channel (m0, n).

    The shifts are chosen so that outputs land across 0..127 (and sometimes saturate), so
    the tests see saturation as well as ordinary values.
    """
    g = rng(1000 + seed)
    layers = {}
    for name, cout, K in (("conv1", 16, 64), ("conv2", 32, 144), ("conv3", 32, 288), ("dense", 5, 32)):
        W = g.integers(-127, 128, (cout, K)).astype(np.int8)
        W[g.random((cout, K)) < 0.3] = 0                                  # some sparsity
        layers[name] = {
            "W": W,
            "bias": g.integers(-bias_scale, bias_scale + 1, cout).astype(np.int32),
            "m0": g.integers(16384, 32768, cout).astype(np.int16),
            "n": g.integers(21, 27, cout).astype(np.uint8),
        }
    m = IntModel(layers=layers, gap_m0=np.full(32, 24259, np.int16), gap_n=np.full(32, 18, np.uint8),
                 s_in=1.0 / 127.0)
    R.validate_model(m)
    return m


def random_x(g: np.random.Generator, lo: int = -128, hi: int = 127) -> np.ndarray:
    return g.integers(lo, hi + 1, R.INPUT_LEN).astype(np.int8)


def listify(a: np.ndarray) -> list:
    return a.astype(np.int64).tolist()


# --------------------------------------------------------------------------
class RoundingAndQuantize(unittest.TestCase):
    """Spec 2.3, 2.4 and the rounding rows of 8.2."""

    def test_round_half_up_table(self):
        table = {2.5: 3, 1.4: 1, 0.5: 1, -0.5: 0, -1.5: -1, -2.5: -2, -2.6: -3, 0.0: 0, -0.0: 0, 3.0: 3}
        for v, want in table.items():
            self.assertEqual(int(round_half_up(np.float64(v))), want, f"v={v}")

    def test_not_floor_of_v_plus_half(self):
        v = np.float64(0.49999999999999994)                 # the spec's counter-example
        self.assertEqual(int(np.floor(v + 0.5)), 1)         # the wrong formula gives 1
        self.assertEqual(int(round_half_up(v)), 0)          # the spec's rule gives 0

    def test_not_numpy_round(self):
        # numpy.round / rint go to the nearest EVEN integer: 0.5 -> 0, 2.5 -> 2
        self.assertEqual(int(np.rint(0.5)), 0)
        self.assertEqual(int(round_half_up(np.float64(0.5))), 1)
        self.assertEqual(int(round_half_up(np.float64(2.5))), 3)

    def test_quantize_edge_values(self):
        # scale 1.0 so x is the unrounded value
        cases = {-128.0: -128, -127.0: -127, -1.0: -1, 0.0: 0, 1.0: 1, 126.0: 126, 127.0: 127,
                 -128.4: -128, -128.5: -128, -127.5: -127, 127.4: 127, 127.5: 127, 128.0: 127,
                 200.0: 127, -129.0: -128, -300.0: -128,
                 0.5: 1, -0.5: 0, 1.5: 2, -1.5: -1, 2.5: 3, -2.5: -2}
        for x, want in cases.items():
            self.assertEqual(int(quantize_to_int8(np.float64(x), 1.0)), want, f"x={x}")

    def test_quantize_divides_by_scale(self):
        s = 0.1
        for x in (0.05, 0.15, 0.25, -0.05, -0.15, 12.7, -12.8):
            self.assertEqual(int(quantize_to_int8(x, s)), int(np.clip(round_half_up(np.float64(x) / s), -128, 127)))

    def test_quantize_output_dtype_and_clamp_before_convert(self):
        out = quantize_to_int8(np.array([1e30, -1e30, 3.0]), 1.0)
        self.assertEqual(out.dtype, np.int8)
        self.assertEqual(out.tolist(), [127, -128, 3])

    def test_quantize_rejects_bad_input(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                quantize_to_int8(np.array([0.0, bad]), 1.0)
        for s in (0.0, -1.0, np.nan):
            with self.assertRaises(ValueError):
                quantize_to_int8(np.array([1.0]), s)

    def test_quantize_input_shapes(self):
        x = rng(1).uniform(-1, 1, R.INPUT_LEN).astype(np.float32)
        a = quantize_input(x, 1 / 127)
        self.assertEqual(a.shape, (R.INPUT_LEN,))
        np.testing.assert_array_equal(quantize_input(x[:, None], 1 / 127), a)
        with self.assertRaises(ValueError):
            quantize_input(x[:-1], 1 / 127)


class SpecExamples(unittest.TestCase):
    """The numbers printed in spec 3.4, 3.6 and 7."""

    def test_table_3_4_n_equals_2(self):
        # m0 = 1 so that p = acc: the table is about the shift, not the multiplier
        rows = {6: 2, 5: 1, 2: 1, -2: 0, -5: -1, -6: -1, -7: -2}
        for p, q in rows.items():
            _, r, qq, _ = requant(np.array([p]), np.array([1]), np.array([2]), -128, 127, detail=True)
            self.assertEqual((int(r[0]), int(qq[0])), (p + 2, q), f"p={p}")

    def test_examples_3_6(self):
        m0, n = np.array([20000]), np.array([20])
        for acc, p, r, q, y_plain, y_relu in ((1000, 20_000_000, 20_524_288, 19, 19, 19),
                                              (-1000, -20_000_000, -19_475_712, -19, -19, 0)):
            pp, rr, qq, yy = requant(np.array([acc]), m0, n, -128, 127, detail=True)
            self.assertEqual((int(pp[0]), int(rr[0]), int(qq[0]), int(yy[0])), (p, r, q, y_plain))
            self.assertEqual(int(requant(np.array([acc]), m0, n, 0, 127)[0]), y_relu)

    def test_truncating_division_would_be_wrong(self):
        # spec 3.6: acc = -1000 gives q = -19, truncation toward zero gives -18
        self.assertEqual(int(requant(np.array([-1000]), np.array([20000]), np.array([20]), -128, 127)[0]), -19)
        self.assertEqual(int(-19_475_712 / 2 ** 20), -18)

    def test_saturation_example(self):
        # m0 = 30000, n = 16, acc = 100000: q = 45776 -> 127; truncating q to 8 bits first gives -48
        p, r, q, y = requant(np.array([100_000]), np.array([30000]), np.array([16]), -128, 127, detail=True)
        self.assertEqual((int(p[0]), int(r[0]), int(q[0]), int(y[0])), (3_000_000_000, 3_000_032_768, 45776, 127))
        self.assertEqual(((45776 + 128) % 256) - 128, -48)

    def test_worked_example_section_7(self):
        # spec 7.2 - 7.5: -536 from the dot product, bias 10, m0 = 20000, n = 20
        w, a = [3, -2, 5, -1], [-128, 5, -3, 127]
        self.assertEqual(sum(x * y for x, y in zip(w, a)), -536)
        acc = 10 + (-536)
        p, r, q, y = requant(np.array([acc]), np.array([20000]), np.array([20]), -128, 127, detail=True)
        self.assertEqual((acc, int(p[0]), int(r[0]), int(q[0]), int(y[0])), (-526, -10_520_000, -9_995_712, -10, -10))
        self.assertEqual(int(requant(np.array([acc]), np.array([20000]), np.array([20]), 0, 127)[0]), 0)


class Requant(unittest.TestCase):
    """Spec 3 and the requantization row of 8.2."""

    def test_matches_exact_floor_division_100k(self):
        g = rng(10)
        n_ = 100_000
        acc = g.integers(-(1 << 31), 1 << 31, n_, dtype=np.int64)
        acc[:6] = [0, 1, -1, (1 << 31) - 1, -(1 << 31), 12345]
        m0 = g.integers(16384, 32768, n_)
        n = g.integers(1, 47, n_)
        got = requant(acc, m0, n, -128, 127)
        # exact big-integer reference: floor((acc*m0 + 2^(n-1)) / 2^n), Python ints
        for i in range(0, n_, 5):
            q = (int(acc[i]) * int(m0[i]) + (1 << (int(n[i]) - 1))) // (1 << int(n[i]))
            self.assertEqual(int(got[i]), max(-128, min(127, q)), f"i={i}")

    def test_exact_ties_round_up(self):
        # acc*m0 / 2^n exactly x.5: -1.5 -> -1, -2.5 -> -2, 0.5 -> 1, 2.5 -> 3
        for tie, want in ((-1.5, -1), (-2.5, -2), (0.5, 1), (2.5, 3), (-0.5, 0), (1.5, 2)):
            n, m0 = 4, 16384                                  # 2^n = 16, m0 = 2^14
            acc = int(tie * (1 << n)) // 1 * 1
            # choose acc so that acc * m0 / 2^(n + 14) == tie  (acc = tie * 2^(n+14) / m0 = tie * 2^n)
            acc = int(tie * 2 ** n)
            y = int(requant(np.array([acc]), np.array([m0]), np.array([n + 14]), -128, 127)[0])
            self.assertEqual(y, want, f"tie={tie}")

    def test_relu_folded_into_clamp(self):
        m0, n = np.array([20000]), np.array([20])
        for acc, want in ((-100_000, 0), (-1, 0), (0, 0), (1, 0), (60, 1), (10_000_000, 127)):
            self.assertEqual(int(requant(np.array([acc]), m0, n, 0, 127)[0]), want, f"acc={acc}")

    def test_saturation_both_ends(self):
        m0, n = np.array([32767]), np.array([10])
        self.assertEqual(int(requant(np.array([1_000_000]), m0, n, -128, 127)[0]), 127)
        self.assertEqual(int(requant(np.array([-1_000_000]), m0, n, -128, 127)[0]), -128)
        self.assertEqual(int(requant(np.array([-1_000_000]), m0, n, 0, 127)[0]), 0)

    def test_extremes_fit_int48(self):
        acc = np.array([(1 << 31) - 1, -(1 << 31)])
        _, r, _, _ = requant(acc, np.array([32767, 32767]), np.array([46, 46]), -128, 127, detail=True)
        self.assertTrue((np.abs(r) < (1 << 47)).all())
        _, r, _, _ = requant(acc, np.array([16384, 16384]), np.array([1, 1]), -128, 127, detail=True)
        self.assertTrue((np.abs(r) < (1 << 47)).all())

    def test_per_channel_broadcast_and_dtype(self):
        acc = rng(11).integers(-10 ** 6, 10 ** 6, (50, 4))
        m0 = np.array([16384, 20000, 30000, 32767], np.int16)
        n = np.array([20, 21, 22, 23], np.uint8)
        y = requant(acc.astype(np.int32), m0, n, 0, 127)
        self.assertEqual(y.dtype, np.int8)
        self.assertEqual(y.shape, (50, 4))
        for c in range(4):
            np.testing.assert_array_equal(y[:, c], requant(acc[:, c], m0[c:c + 1], n[c:c + 1], 0, 127))

    def test_bad_bounds(self):
        with self.assertRaises(ValueError):
            requant(np.array([1]), np.array([16384]), np.array([10]), 5, 4)
        with self.assertRaises(ValueError):
            requant(np.array([1]), np.array([16384]), np.array([10]), -129, 127)


class Layers(unittest.TestCase):
    """Indexing rules of spec 5.3 - 5.5."""

    def test_padding_rule(self):
        self.assertEqual(conv_padding(248, 9, 1, "same"), (4, 4))
        self.assertEqual(conv_padding(62, 9, 1, "same"), (4, 4))
        self.assertEqual(conv_padding(8000, 64, 8, "valid"), (0, 0))
        # TensorFlow's rule: an odd total puts the extra zero on the RIGHT (spec 5.4)
        self.assertEqual(conv_padding(10, 4, 1, "same"), (1, 2))
        self.assertEqual(conv_padding(7, 3, 2, "same"), (1, 1))
        with self.assertRaises(ValueError):
            conv_padding(10, 3, 1, "full")

    def test_output_lengths(self):
        self.assertEqual(R.conv_out_len(8000, 64, 8, 0, 0), 993)
        self.assertEqual(R.conv_out_len(248, 9, 1, 4, 4), 248)
        self.assertEqual(R.conv_out_len(62, 9, 1, 4, 4), 62)

    def test_conv1_first_and_last_window(self):
        x = np.arange(R.INPUT_LEN, dtype=np.int64).astype(np.int16).astype(np.int8).reshape(-1, 1)
        win = conv_windows(x, 64, 8, 0, 0)
        self.assertEqual(win.shape, (993, 64))
        np.testing.assert_array_equal(win[0], x[0:64, 0])                 # p = 0: samples 0..63
        np.testing.assert_array_equal(win[992], x[7936:8000, 0])          # p = 992: 7936..7999
        np.testing.assert_array_equal(win[5, 16:32], x[8 * 5 + 16:8 * 5 + 32, 0])   # chunk q = 1 of p = 5

    def test_conv2_padded_positions(self):
        g = rng(20)
        a = g.integers(1, 128, (248, 16)).astype(np.int8)                 # all non-zero: zeros are padding
        win = conv_windows(a, 9, 1, 4, 4)                                  # (248, 144)
        for p in (0, 1, 2, 3, 244, 245, 246, 247):
            for t in range(9):
                i = p + t - 4
                got = win[p, t * 16:(t + 1) * 16]
                want = a[i] if 0 <= i < 248 else np.zeros(16, np.int8)
                np.testing.assert_array_equal(got, want, f"p={p} t={t}")
        # interior position reads positions p-4 .. p+4 in order
        np.testing.assert_array_equal(win[100].reshape(9, 16), a[96:105])

    def test_conv3_chunk_example_from_spec(self):
        # spec 5.4: chunk q = 5 is tap 2, channels 16..31, so output p reads A[p-2][16..31]
        g = rng(21)
        a = g.integers(1, 128, (62, 32)).astype(np.int8)
        win = conv_windows(a, 9, 1, 4, 4)                                  # (62, 288)
        for p in (10, 30):
            np.testing.assert_array_equal(win[p, 16 * 5:16 * 5 + 16], a[p - 2, 16:32])
        # padded positions of conv3: p = 0..3 and 58..61
        for p in (0, 1, 2, 3, 58, 59, 60, 61):
            for t in range(9):
                i = p + t - 4
                want = a[i] if 0 <= i < 62 else np.zeros(32, np.int8)
                np.testing.assert_array_equal(win[p, t * 32:(t + 1) * 32], want, f"p={p} t={t}")

    def test_weight_layout_is_tap_major(self):
        # kernel[t][ci][c] with j = t*Cin + ci: a one-hot weight picks exactly one input
        m = random_model(1)
        W = np.zeros((32, 144), np.int8)
        t, ci, c = 3, 7, 11
        W[c, t * 16 + ci] = 1
        a = rng(22).integers(0, 128, (248, 16)).astype(np.int8)
        acc = R.conv_acc(a, W, np.zeros(32, np.int32), 9, 1, "same", "conv2")
        for p in (10, 100):
            self.assertEqual(int(acc[p, c]), int(a[p + t - 4, ci]))
        self.assertTrue((np.delete(acc, c, axis=1) == 0).all())

    def test_maxpool_basic_and_dropped_tail(self):
        a = rng(23).integers(0, 128, (993, 16)).astype(np.int8)
        p = maxpool(a)
        self.assertEqual(p.shape, (248, 16))
        for q in (0, 1, 100, 247):
            np.testing.assert_array_equal(p[q], a[4 * q:4 * q + 4].max(axis=0))
        # position 992 is never read (spec 5.5)
        b = a.copy()
        b[992] = 127 - b[992]
        np.testing.assert_array_equal(maxpool(b), p)
        self.assertEqual(maxpool(np.zeros((248, 32), np.int8)).shape, (62, 32))

    def test_maxpool_ties_need_no_rule(self):
        a = np.array([[5], [5], [5], [5], [9], [9], [1], [9]], np.int8)
        self.assertEqual(maxpool(a).tolist(), [[5], [9]])

    def test_gap_sum_and_bounds(self):
        a3 = rng(24).integers(0, 128, (62, 32)).astype(np.int8)
        s = R.gap_sum(a3)
        self.assertEqual(s.dtype, np.int32)
        np.testing.assert_array_equal(s, a3.astype(np.int64).sum(axis=0))
        self.assertEqual(int(R.gap_sum(np.full((62, 32), 127, np.int8)).max()), 7874)
        with self.assertRaises(AssertionError):                           # a3 is post-ReLU: no negatives
            R.gap_sum(np.full((62, 32), -1, np.int8))

    def test_dense_layout(self):
        m = random_model(2)
        g = rng(25).integers(0, 128, 32).astype(np.int8)
        acc = R.dense_acc(g, m.layers["dense"]["W"], m.layers["dense"]["bias"])
        for c in range(5):
            self.assertEqual(int(acc[c]), int(m.layers["dense"]["bias"][c]) +
                             sum(int(m.layers["dense"]["W"][c, j]) * int(g[j]) for j in range(32)))


class Argmax(unittest.TestCase):
    """Spec 5.9: the lowest index wins."""

    def test_forced_ties(self):
        cases = [([5, 5, 3, 1, 0], 0), ([1, 7, 7, 7, 7], 1), ([-3, -1, -1, -2, -1], 1),
                 ([0, 0, 0, 0, 0], 0), ([127, 127, 127, 127, 127], 0), ([-128, -128, -128, -127, -128], 3),
                 ([2, 9, 3, 9, 4], 1), ([-5, -9, -8, -7, -5], 0)]
        for z, want in cases:
            zz = np.array(z, np.int8)
            self.assertEqual(argmax_lowest(zz), want, z)
            self.assertEqual(argmax_lowest(zz), int(np.argmax(zz)), z)

    def test_equals_numpy_argmax_on_random(self):
        g = rng(30)
        for _ in range(5000):
            z = g.integers(-4, 5, 5).astype(np.int8)                      # small range: many ties
            self.assertEqual(argmax_lowest(z), int(np.argmax(z)))

    def test_forced_tie_through_the_whole_network(self):
        # dense weights/bias/m0/n identical for classes 1 and 3, zero for the rest, so Z[1] == Z[3]
        # and both are the strict maximum: the answer must be class 1, not 3.
        m = random_model(3)
        d = m.layers["dense"]
        d["W"][:] = 0
        d["W"][1] = d["W"][3] = np.arange(32, dtype=np.int8) % 7 + 1
        d["bias"][:] = [0, 50, 0, 50, 0]
        d["m0"][:] = 20000
        d["n"][:] = 14
        tr = trace(random_x(rng(31)), m)
        z = tr["z"]
        self.assertEqual(int(z[1]), int(z[3]))
        self.assertGreater(int(z[1]), int(max(z[0], z[2], z[4])))
        self.assertEqual(tr["cls"], 1)


class Trace(unittest.TestCase):
    """Spec 5.10 and the no-floats rule."""

    def setUp(self):
        self.model = random_model(4)
        self.x = random_x(rng(40))
        self.tr = trace(self.x, self.model)

    def test_names_shapes_dtypes_match_the_spec_table(self):
        self.assertEqual(set(self.tr), set(R.TRACE_SPEC) | {"cls"})
        for name, (shape, dtype) in R.TRACE_SPEC.items():
            self.assertEqual(self.tr[name].shape, shape, name)
            self.assertEqual(self.tr[name].dtype, np.dtype(dtype), name)

    def test_integers_only_everywhere(self):
        for name, t in self.tr.items():
            if name != "cls":
                self.assertEqual(t.dtype.kind, "i", name)
        self.assertIsInstance(self.tr["cls"], int)

    def test_value_ranges(self):
        for name in ("a1", "a2", "a3", "p1", "p2", "g"):
            self.assertGreaterEqual(int(self.tr[name].min()), 0, name)
            self.assertLessEqual(int(self.tr[name].max()), 127, name)
        self.assertLessEqual(int(self.tr["gsum"].max()), 7874)
        self.assertIn(self.tr["cls"], range(5))

    def test_pool_and_gap_consistency(self):
        np.testing.assert_array_equal(self.tr["p1"], maxpool(self.tr["a1"]))
        np.testing.assert_array_equal(self.tr["p2"], maxpool(self.tr["a2"]))
        np.testing.assert_array_equal(self.tr["gsum"], self.tr["a3"].astype(np.int64).sum(axis=0))

    def test_requant_of_acc_gives_a(self):
        for acc, a, name in (("acc1", "a1", "conv1"), ("acc2", "a2", "conv2"), ("acc3", "a3", "conv3")):
            lay = self.model.layers[name]
            np.testing.assert_array_equal(self.tr[a], requant(self.tr[acc], lay["m0"], lay["n"], 0, 127))
        d = self.model.layers["dense"]
        np.testing.assert_array_equal(self.tr["z"], requant(self.tr["acc_dense"], d["m0"], d["n"], -128, 127))
        np.testing.assert_array_equal(self.tr["g"], requant(self.tr["gsum"], self.model.gap_m0, self.model.gap_n, 0, 127))

    def test_detail_adds_requant_steps_and_is_consistent(self):
        det = trace(self.x, self.model, detail=True)
        for k in ("a1", "a2", "a3", "g", "z"):
            for part in "prq":
                self.assertIn(f"{k}_{part}", det)
                self.assertEqual(det[f"{k}_{part}"].dtype, np.int64)
        lo = {"z": -128}
        for k in ("a1", "a2", "a3", "g", "z"):
            np.testing.assert_array_equal(np.clip(det[f"{k}_q"], lo.get(k, 0), 127).astype(np.int8), det[k])
            np.testing.assert_array_equal(det[f"{k}_r"] >> 0, det[f"{k}_r"])
        for name in R.TRACE_SPEC:                                          # same tensors with and without detail
            np.testing.assert_array_equal(det[name], self.tr[name])

    def test_deterministic_and_no_mutation(self):
        x0 = self.x.copy()
        before = {n: {k: v.copy() for k, v in lay.items()} for n, lay in self.model.layers.items()}
        again = trace(self.x, self.model)
        for name in R.TRACE_SPEC:
            np.testing.assert_array_equal(again[name], self.tr[name])
        np.testing.assert_array_equal(self.x, x0)
        for n, lay in before.items():
            for k, v in lay.items():
                np.testing.assert_array_equal(self.model.layers[n][k], v)

    def test_input_may_be_8000_by_1(self):
        again = trace(self.x.reshape(-1, 1), self.model)
        np.testing.assert_array_equal(again["z"], self.tr["z"])

    def test_rejects_wrong_input_dtype_and_shape(self):
        for bad in (self.x.astype(np.float32), self.x.astype(np.int16), self.x.astype(np.uint8),
                    self.x.astype(np.float64) / 127.0, list(self.x)):
            with self.assertRaises(DtypeError):
                trace(bad, self.model)
        with self.assertRaises(DtypeError):
            trace(self.x[:-1], self.model)

    def test_validate_model_rejects_bad_arrays(self):
        base = random_model(5)
        base.layers["conv1"]["m0"] = base.layers["conv1"]["m0"].astype(np.int32)
        with self.assertRaises(DtypeError):
            R.validate_model(base)
        m = random_model(5)
        m.layers["conv2"]["m0"][3] = 16383                                 # below the spec range
        with self.assertRaises(AssertionError):
            R.validate_model(m)
        m = random_model(5)
        m.layers["conv3"]["n"][0] = 0                                      # n = 0 is not allowed (3.3)
        with self.assertRaises(AssertionError):
            R.validate_model(m)
        m = random_model(5)
        m.layers["dense"]["n"][0] = 47
        with self.assertRaises(AssertionError):
            R.validate_model(m)
        m = random_model(5)
        m.layers["conv1"]["W"][0, 0] = -128                                # never produced by the exporter (2.2)
        with self.assertRaises(AssertionError):
            R.validate_model(m)
        m = random_model(5)
        m.layers["conv1"]["W"] = m.layers["conv1"]["W"][:, :63]
        with self.assertRaises(DtypeError):
            R.validate_model(m)


class Overflow(unittest.TestCase):
    """Spec 1.2, 6.3, 6.5: acc never wraps; if it would, the reference stops."""

    def test_huge_bias_raises(self):
        m = random_model(6)
        m.layers["conv1"]["bias"][:] = np.int32(2 ** 31 - 1)
        x = np.full(R.INPUT_LEN, 127, np.int8)
        m.layers["conv1"]["W"][:] = 100                                    # sum positive: bias + dot > int32
        with self.assertRaises(AccumulatorOverflow):
            trace(x, m)

    def test_negative_overflow_raises(self):
        a = np.full((62, 32), 127, np.int8)
        W = np.full((32, 288), -127, np.int8)
        bias = np.full(32, -(2 ** 31) + 1000, np.int32)
        with self.assertRaises(AccumulatorOverflow):
            R.conv_acc(a, W, bias, 9, 1, "same", "conv3")

    def test_worst_case_that_fits_does_not_raise(self):
        # conv3, K = 288, the largest layer (spec 6.2): 16,256 * 288 = 4,681,728 is far below int32
        a = np.full((62, 32), -128, np.int8)
        W = np.full((32, 288), -127, np.int8)
        acc = R.conv_acc(a, W, np.zeros(32, np.int32), 9, 1, "same", "conv3")
        self.assertEqual(int(acc[30, 0]), 127 * 128 * 288)                 # interior position, no padding
        self.assertEqual(int(acc[30, 0]), 4_681_728)


class IndependentVersions(unittest.TestCase):
    """Review gate: the nested-loop versions agree exactly with ref_int.py on 100 random inputs each.

    NOTE the independent file was written by the same assistant as ref_int.py, so the
    gate still needs a teammate's own version; this test is the harness for it.
    """

    N = 100

    def setUp(self):
        self.model = random_model(7)

    def _lay(self, name):
        lay = self.model.layers[name]
        return listify(lay["W"]), listify(lay["bias"]), listify(lay["m0"]), listify(lay["n"])

    def test_conv1_100_random_inputs(self):
        W, b, m0, n = self._lay("conv1")
        lay = self.model.layers["conv1"]
        g = rng(50)
        for i in range(self.N):
            x = random_x(g) if i % 4 else g.choice(np.array([-128, 127], np.int8), R.INPUT_LEN)
            acc = R.conv_acc(x.reshape(-1, 1), lay["W"], lay["bias"], 64, 8, "valid", "conv1")
            y = requant(acc, lay["m0"], lay["n"], 0, 127)
            acc_i, y_i = I.conv1(listify(x), W, b, m0, n)
            self.assertEqual(acc.tolist(), acc_i, f"conv1 acc, input {i}")
            self.assertEqual(y.tolist(), y_i, f"conv1 y, input {i}")

    def test_conv2_100_random_inputs(self):
        W, b, m0, n = self._lay("conv2")
        lay = self.model.layers["conv2"]
        g = rng(51)
        for i in range(self.N):
            a = g.integers(0, 128, (248, 16)).astype(np.int8) if i % 2 else g.integers(-128, 128, (248, 16)).astype(np.int8)
            acc = R.conv_acc(a, lay["W"], lay["bias"], 9, 1, "same", "conv2")
            y = requant(acc, lay["m0"], lay["n"], 0, 127)
            acc_i, y_i = I.conv2(listify(a), W, b, m0, n)
            self.assertEqual(acc.tolist(), acc_i, f"conv2 acc, input {i}")
            self.assertEqual(y.tolist(), y_i, f"conv2 y, input {i}")

    def test_conv3_100_random_inputs(self):
        W, b, m0, n = self._lay("conv3")
        lay = self.model.layers["conv3"]
        g = rng(52)
        for i in range(self.N):
            a = g.integers(0, 128, (62, 32)).astype(np.int8) if i % 2 else g.integers(-128, 128, (62, 32)).astype(np.int8)
            acc = R.conv_acc(a, lay["W"], lay["bias"], 9, 1, "same", "conv3")
            y = requant(acc, lay["m0"], lay["n"], 0, 127)
            acc_i, y_i = I.conv3(listify(a), W, b, m0, n)
            self.assertEqual(acc.tolist(), acc_i, f"conv3 acc, input {i}")
            self.assertEqual(y.tolist(), y_i, f"conv3 y, input {i}")

    def test_dense_100_random_inputs(self):
        W, b, m0, n = self._lay("dense")
        lay = self.model.layers["dense"]
        g = rng(53)
        for i in range(self.N):
            gv = g.integers(0, 128, 32).astype(np.int8) if i % 2 else g.integers(-128, 128, 32).astype(np.int8)
            acc = R.dense_acc(gv, lay["W"], lay["bias"])
            z = requant(acc, lay["m0"], lay["n"], -128, 127)
            acc_i, z_i = I.dense(listify(gv), W, b, m0, n)
            self.assertEqual(acc.tolist(), acc_i, f"dense acc, input {i}")
            self.assertEqual(z.tolist(), z_i, f"dense z, input {i}")
            self.assertEqual(argmax_lowest(z), I.argmax(z_i))

    def test_pool_and_gap_100_random_inputs(self):
        g = rng(54)
        gm0, gn = listify(self.model.gap_m0), listify(self.model.gap_n)
        for i in range(self.N):
            a1 = g.integers(0, 128, (993, 16)).astype(np.int8)
            self.assertEqual(maxpool(a1).tolist(), I.maxpool4(listify(a1)))
            a3 = g.integers(0, 128, (62, 32)).astype(np.int8)
            s, gg = I.gap(listify(a3), gm0, gn)
            gs = R.gap_sum(a3)
            self.assertEqual(gs.tolist(), s)
            self.assertEqual(requant(gs, self.model.gap_m0, self.model.gap_n, 0, 127).tolist(), gg)

    def test_whole_network_against_chained_independent_layers(self):
        g = rng(55)
        lay = self.model.layers
        gm0, gn = listify(self.model.gap_m0), listify(self.model.gap_n)
        for i in range(3):
            x = random_x(g)
            tr = trace(x, self.model)
            _, a1 = I.conv1(listify(x), *self._lay("conv1"))
            p1 = I.maxpool4(a1)
            _, a2 = I.conv2(p1, *self._lay("conv2"))
            p2 = I.maxpool4(a2)
            _, a3 = I.conv3(p2, *self._lay("conv3"))
            s, gg = I.gap(a3, gm0, gn)
            acc_d, z = I.dense(gg, *self._lay("dense"))
            self.assertEqual(tr["a1"].tolist(), a1)
            self.assertEqual(tr["p1"].tolist(), p1)
            self.assertEqual(tr["a2"].tolist(), a2)
            self.assertEqual(tr["p2"].tolist(), p2)
            self.assertEqual(tr["a3"].tolist(), a3)
            self.assertEqual(tr["gsum"].tolist(), s)
            self.assertEqual(tr["g"].tolist(), gg)
            self.assertEqual(tr["acc_dense"].tolist(), acc_d)
            self.assertEqual(tr["z"].tolist(), z)
            self.assertEqual(tr["cls"], I.argmax(z))


class Explain(unittest.TestCase):
    """The hand-computation helper the reviewer uses (review gate: conv1 and dense by hand)."""

    def test_explain_matches_trace_for_every_layer(self):
        m = random_model(8)
        x = random_x(rng(60))
        for layer, p, c in (("conv1", 0, 0), ("conv1", 992, 15), ("conv2", 0, 0), ("conv2", 247, 31),
                            ("conv3", 3, 5), ("conv3", 61, 31), ("dense", 0, 0), ("dense", 0, 4)):
            buf = io.StringIO()
            R.explain(m, x, layer, p, c, out=lambda s, b=buf: b.write(s + "\n"))
            self.assertIn("MATCH", buf.getvalue(), (layer, p, c))
            self.assertNotIn("MISMATCH", buf.getvalue())

    def test_explain_marks_padding(self):
        m = random_model(8)
        buf = io.StringIO()
        R.explain(m, random_x(rng(61)), "conv2", 0, 0, out=lambda s: buf.write(s + "\n"))
        self.assertEqual(buf.getvalue().count("(padding)"), 4 * 16)       # taps 0..3, 16 channels each


class TileCrossCheck(unittest.TestCase):
    """Spec 5.3 chunks, reproduced on the bit-serial tile model, equal ref_int's acc.

    The chunk inputs are built here by the spec's own rule (flat index j = 16q + r,
    t = j div Cin, ci = j mod Cin, i = s*p + t - P), not through `conv_windows`.
    """

    @classmethod
    def setUpClass(cls):
        try:
            import tile_model                                              # noqa: F401
        except ImportError as exc:                                         # pragma: no cover
            raise unittest.SkipTest(f"tile_model.py not importable: {exc}")
        cls.tm = tile_model

    def _acc_by_chunks(self, a_in, W, bias, k, stride, pad_left, cin, p, c_lo, c_hi):
        K = k * cin
        Q = K // 16
        out = []
        for g0 in range(c_lo, c_hi, 16):                                   # one column group of 16 channels
            tile = self.tm.CimTile()
            cols = min(16, W.shape[0] - g0)
            Wg = np.zeros((16, 16), np.int8)
            acc = bias[g0:g0 + 16].astype(np.int64).copy()
            acc = np.concatenate([acc, np.zeros(16 - len(acc), np.int64)])
            for q in range(Q):
                xs = np.zeros(16, np.int8)
                for r in range(16):
                    j = 16 * q + r
                    t, ci = j // cin, j % cin
                    i = stride * p + t - pad_left
                    xs[r] = a_in[i, ci] if 0 <= i < a_in.shape[0] else 0
                Wg[:, :] = 0
                for r in range(16):
                    Wg[r, :cols] = W[g0:g0 + cols, 16 * q + r]             # tile row r, column c
                tile.load_weights(Wg)
                acc = acc + tile.run(xs)                                    # psum_q, bit-serially
            out.append(acc[:cols])
        return np.concatenate(out)

    def test_conv_layers_and_dense_by_chunks(self):
        m = random_model(9)
        x = random_x(rng(70))
        tr = trace(x, m)
        plan = {
            "conv1": (x.reshape(-1, 1), 64, 8, 0, 1, 16, "acc1", (0, 1, 500, 992)),
            "conv2": (tr["p1"], 9, 1, 4, 16, 32, "acc2", (0, 2, 3, 4, 120, 244, 247)),
            "conv3": (tr["p2"], 9, 1, 4, 32, 32, "acc3", (0, 3, 4, 30, 58, 61)),
        }
        for name, (a_in, k, s, pl, cin, cout, key, positions) in plan.items():
            lay = m.layers[name]
            for p in positions:
                got = self._acc_by_chunks(a_in, lay["W"], lay["bias"], k, s, pl, cin, p, 0, cout)
                np.testing.assert_array_equal(got, tr[key][p], f"{name} p={p}")
        d = m.layers["dense"]
        got = self._acc_by_chunks(tr["g"].reshape(1, 32), d["W"], d["bias"], 1, 1, 0, 32, 0, 0, 5)
        np.testing.assert_array_equal(got, tr["acc_dense"])


class RealModel(unittest.TestCase):
    """The exported model_int.npz (skipped if it is not in the repo)."""

    @classmethod
    def setUpClass(cls):
        if not MODEL_NPZ.exists():
            raise unittest.SkipTest(f"{MODEL_NPZ} not found")
        cls.model = R.load_model_int(MODEL_NPZ)

    def test_loads_and_validates(self):
        R.validate_model(self.model)
        self.assertEqual(self.model.layers["conv3"]["W"].shape, (32, 288))

    def test_runs_without_overflow_on_extreme_inputs(self):
        g = rng(80)
        inputs = [np.full(R.INPUT_LEN, 127, np.int8), np.full(R.INPUT_LEN, -128, np.int8),
                  np.zeros(R.INPUT_LEN, np.int8), random_x(g),
                  np.where(np.arange(R.INPUT_LEN) % 2 == 0, 127, -128).astype(np.int8)]
        for x in inputs:
            tr = trace(x, self.model)
            self.assertIn(tr["cls"], range(5))

    def test_worst_case_accumulator_of_every_channel(self):
        # Adversarial input per channel: x_j = -128 where w < 0 (product +128|w|), 127 elsewhere
        # (>= 0 products), then the real accumulator must stay inside int32 and under 128*sum|w|+|b|.
        for name, (k, s, padding, cin, cout) in CONVS.items():
            lay = self.model.layers[name]
            K = k * cin
            for c in range(cout):
                w = lay["W"][c].astype(np.int64)
                xj = np.where(w < 0, -128, 127).astype(np.int8)
                bound = 128 * int(np.abs(w).sum()) + abs(int(lay["bias"][c]))
                self.assertLessEqual(bound, 2 ** 31 - 1, (name, c))
                total = int(lay["bias"][c]) + int((w * xj.astype(np.int64)).sum())
                self.assertLessEqual(abs(total), bound, (name, c))
        # and the real layer function on the worst input of conv3 channel with the largest bound
        lay = self.model.layers["conv3"]
        c = int(np.argmax(128 * np.abs(lay["W"].astype(np.int64)).sum(axis=1)))
        w = lay["W"][c].astype(np.int64).reshape(9, 32)
        a = np.zeros((62, 32), np.int8)
        for t in range(9):                                                 # interior position p = 30 reads 26..34
            a[30 - 4 + t] = np.where(w[t] < 0, -128, 127).astype(np.int8)
        acc = R.conv_acc(a, lay["W"], lay["bias"], 9, 1, "same", "conv3")
        self.assertLessEqual(abs(int(acc[30, c])), 2 ** 31 - 1)

    def test_spec_bounds_of_weights_and_biases(self):
        for name in ("conv1", "conv2", "conv3", "dense"):
            lay = self.model.layers[name]
            K = lay["W"].shape[1]
            self.assertLessEqual(int(np.abs(lay["bias"].astype(np.int64)).max()), 2 ** 31 - 1 - 16256 * K)
            self.assertGreaterEqual(int(lay["W"].min()), -127)


if __name__ == "__main__":
    unittest.main(verbosity=2)

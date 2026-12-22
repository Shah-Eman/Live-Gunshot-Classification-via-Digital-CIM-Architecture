#!/usr/bin/env python3
"""Tests for `quantize.py`, `keras_weights.py` and `make_calib_windows.py` (runbook Step 1.3).

    python sw/quant/test_quantize.py              # about 20 s, numpy only
    python -m unittest discover -s sw/quant -v

Review-gate items covered here
------------------------------
* Every multiplier and shift is inside the spec's range, and the worst-case accumulator of
  every output channel is below the int32 bound: `quantize.py` asserts this itself, and
  these tests check that it really refuses to write a file when a rule is broken
  (`Checks`), and that the written arrays obey the rules (`EndToEnd`).
* Spec 8.2 "Multiplier export": an `m0` that rounds up to 32768 and is renormalized, and
  `n` at both ends of the allowed range (`ChooseM0N`).
* Spec 8.2 "Quantization and rounding" for weights and biases (`QuantizeLayer`).
* The loader reads the real `model_quick.keras` and gets the 15,008 weights and 85 biases
  of spec 5.1 (`KerasWeights`); if Keras is installed it also checks the loader against Keras itself.

Tests that need `sw/models/model_quick.keras` skip themselves if it is not there.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ref"))

import keras_weights as KW  # noqa: E402
import quantize as Q  # noqa: E402
import ref_int as R  # noqa: E402

QUICK = HERE.parent / "models" / "model_quick.keras"
SEED = 20261117


def rng(offset: int = 0) -> np.random.Generator:
    return np.random.default_rng(SEED + offset)


def random_float_weights(seed: int = 0, bias_scale: float = 0.05) -> dict:
    """A random float network of the right shapes (He-normal kernels), as `load_keras_weights` returns."""
    g = rng(500 + seed)
    shapes = {"conv1": (64, 1, 16), "conv2": (9, 16, 32), "conv3": (9, 32, 32), "dense": (32, 5)}
    out = {}
    for name, shape in shapes.items():
        fan_in = int(np.prod(shape[:-1]))
        out[name] = {"kernel": (g.standard_normal(shape) * np.sqrt(2.0 / fan_in)).astype(np.float32),
                     "bias": (g.standard_normal(shape[-1]) * bias_scale).astype(np.float32)}
    return out


class ChooseM0N(unittest.TestCase):
    """Spec 3.3 and the 'Multiplier export' row of 8.2."""

    def test_spec_examples(self):
        # M = 1.0: e = 0, n = 14, m0 = 16384
        m0, n = Q.choose_m0_n([1.0])
        self.assertEqual((int(m0[0]), int(n[0])), (16384, 14))
        # M = 0.5 and M = 0.75
        for M, want in ((0.5, (16384, 15)), (0.75, (24576, 15))):
            m0, n = Q.choose_m0_n([M])
            self.assertEqual((int(m0[0]), int(n[0])), want, f"M={M}")
        self.assertEqual(Q.choose_m0_n([1.0])[0].dtype, np.int16)
        self.assertEqual(Q.choose_m0_n([1.0])[1].dtype, np.uint8)

    def test_rounds_up_to_32768_and_is_renormalized(self):
        # M just below 1: e = -1, n = 15, M * 2^15 = 32767.99672 -> rounds to 32768 -> (16384, n - 1)
        m0, n = Q.choose_m0_n([0.9999999])
        self.assertEqual((int(m0[0]), int(n[0])), (16384, 14))
        # and the same just below every power of two
        for e in (-20, -1, 0, 5, 12):
            M = np.nextafter(2.0 ** (e + 1), 0.0) * (1 - 1e-9)
            m0, n = Q.choose_m0_n([M])
            self.assertEqual(int(m0[0]), 16384, f"e={e}")
            self.assertEqual(int(n[0]), 14 - (e + 1), f"e={e}")

    def test_n_at_both_ends_of_the_range(self):
        # n = 1  <=>  e = 13  <=>  M in [2^13, 2^14)
        self.assertEqual(int(Q.choose_m0_n([2.0 ** 13])[1][0]), 1)
        self.assertEqual(int(Q.choose_m0_n([2.0 ** 14 * 0.999])[1][0]), 1)
        # n = 46  <=>  e = -32  <=>  M in [2^-32, 2^-31)
        self.assertEqual(int(Q.choose_m0_n([2.0 ** -32])[1][0]), 46)
        self.assertEqual(int(Q.choose_m0_n([2.0 ** -31 * 0.999])[1][0]), 46)

    def test_n_out_of_range_is_an_error(self):
        for M in (2.0 ** 14, 2.0 ** 20, 2.0 ** -33, 1e-30):
            with self.assertRaises(Q.ExportError, msg=f"M={M}"):
                Q.choose_m0_n([M])

    def test_bad_multipliers(self):
        for M in (0.0, -1.0, np.nan, np.inf):
            with self.assertRaises(Q.ExportError):
                Q.choose_m0_n([M])

    def test_range_and_accuracy_on_random_multipliers(self):
        M = 10.0 ** rng(1).uniform(-9, 3.9, 50_000)
        m0, n = Q.choose_m0_n(M)
        self.assertTrue(((m0 >= 16384) & (m0 <= 32767)).all())
        self.assertTrue(((n >= 1) & (n <= 46)).all())
        rel = np.abs(m0.astype(np.float64) * np.exp2(-n.astype(np.float64)) - M) / M
        self.assertLess(float(rel.max()), 2.0 ** -14)

    def test_powers_of_two_are_exact(self):
        for e in range(-32, 14):
            m0, n = Q.choose_m0_n([2.0 ** e])
            self.assertEqual(int(m0[0]) * 2.0 ** -int(n[0]), 2.0 ** e)

    def test_uses_frexp_not_log2_boundary(self):
        # numbers whose log2 rounds up to an integer in floating point but which are < 2^e
        M = np.nextafter(8.0, 0.0)                                   # 7.999999999999999
        m0, n = Q.choose_m0_n([M])
        self.assertEqual((int(m0[0]), int(n[0])), (16384, 11))        # renormalized from 32768 at e = 2


class QuantizeLayer(unittest.TestCase):
    """Spec 2.2, 2.4, 2.5."""

    def test_scale_and_range(self):
        k = rng(10).standard_normal((9, 16, 32)).astype(np.float32)
        W, b, m0, n, s_w = Q.quantize_layer(k, np.zeros(32, np.float32), 0.01, 0.02)
        self.assertEqual(W.shape, (32, 144))
        self.assertEqual(W.dtype, np.int8)
        self.assertGreaterEqual(int(W.min()), -127)                    # -128 never appears (2.2)
        flat = k.astype(np.float64).reshape(144, 32)
        np.testing.assert_array_equal(s_w, np.abs(flat).max(axis=0) / 127.0)
        for c in range(32):                                            # the largest |w| of a channel maps to +-127
            self.assertEqual(int(np.abs(W[c]).max()), 127)

    def test_layout_is_w_c_j_with_tap_major_j(self):
        k = np.zeros((3, 2, 4), np.float32)                            # (k, Cin, Cout)
        for t in range(3):
            for ci in range(2):
                for c in range(4):
                    k[t, ci, c] = 1 + t * 100 + ci * 10 + c            # distinct code per element
        W, *_ = Q.quantize_layer(k, np.zeros(4, np.float32), 1.0, 1.0)
        # W[c][j] = kernel[t][ci][c], j = t*Cin + ci; with s_w = max/127 the codes keep their order
        for c in range(4):
            for t in range(3):
                for ci in range(2):
                    j = t * 2 + ci
                    self.assertAlmostEqual(int(W[c, j]) / 127.0 * float(np.abs(k[:, :, c]).max()),
                                           float(k[t, ci, c]), delta=float(np.abs(k[:, :, c]).max()) / 127.0)
        # dense kernel (n_in, n_out): W[c][j] = kernel[j][c]
        kd = rng(11).standard_normal((32, 5)).astype(np.float32)
        Wd, *_ = Q.quantize_layer(kd, np.zeros(5, np.float32), 1.0, 1.0)
        self.assertEqual(Wd.shape, (5, 32))
        self.assertEqual(int(np.argmax(np.abs(Wd[2]))), int(np.argmax(np.abs(kd[:, 2]))))

    def test_all_zero_channel_has_scale_one(self):
        k = rng(12).standard_normal((9, 16, 4)).astype(np.float32)
        k[:, :, 2] = 0.0
        W, b, m0, n, s_w = Q.quantize_layer(k, np.zeros(4, np.float32), 0.01, 0.02)
        self.assertEqual(float(s_w[2]), 1.0)
        self.assertTrue((W[2] == 0).all())

    def test_weights_round_half_up(self):
        # s_w = 127 / 127 = 1 for the first entry, so the others are plain rounding of their value
        k = np.array([[[127.0, 127.0, 127.0, 127.0, 127.0, 127.0]]], np.float32).reshape(1, 1, 6)
        k = np.zeros((6, 1, 1), np.float32)
        k[:, 0, 0] = [127.0, 2.5, -2.5, 0.5, -0.5, -1.5]
        W, *_ = Q.quantize_layer(k, np.zeros(1, np.float32), 1.0, 1.0)
        self.assertEqual(W[0].tolist(), [127, 3, -2, 1, 0, -1])

    def test_bias_formula(self):
        k = np.full((9, 16, 2), 0.5, np.float32)
        s_in, s_out = 0.02, 0.05
        bias = np.array([0.3, -0.7], np.float32)
        W, b, m0, n, s_w = Q.quantize_layer(k, bias, s_in, s_out)
        for c in range(2):
            want = R.round_half_up(np.float64(bias[c]) / (s_in * s_w[c]))
            self.assertEqual(int(b[c]), int(want))
        self.assertEqual(b.dtype, np.int32)

    def test_bias_is_clamped_to_int32_then_rejected_by_the_rule(self):
        k = np.full((9, 16, 1), 0.001, np.float32)
        W, b, m0, n, s_w = Q.quantize_layer(k, np.array([1e9], np.float32), 1e-3, 1e-3)
        self.assertEqual(int(b[0]), 2 ** 31 - 1)                       # clamped (spec 2.5)
        model = _model_with(bias_conv2=int(b[0]))
        with self.assertRaises(Q.ExportError):                         # but the 6.3 rule refuses it
            Q.check_model(model)

    def test_multipliers_use_the_documented_order(self):
        k = rng(13).standard_normal((9, 16, 8)).astype(np.float32)
        s_in, s_out = 0.0123, 0.0456
        W, b, m0, n, s_w = Q.quantize_layer(k, np.zeros(8, np.float32), s_in, s_out)
        M = (s_in * s_w) / s_out
        want = Q.choose_m0_n(M)
        np.testing.assert_array_equal(m0, want[0])
        np.testing.assert_array_equal(n, want[1])


def _model_with(bias_conv2=None, w_conv3=None) -> R.IntModel:
    """A valid random IntModel (like test_ref_int.random_model), optionally with a planted violation."""
    g = rng(600)
    layers = {}
    for name, cout, K in (("conv1", 16, 64), ("conv2", 32, 144), ("conv3", 32, 288), ("dense", 5, 32)):
        layers[name] = {"W": g.integers(-127, 128, (cout, K)).astype(np.int8),
                        "bias": g.integers(-1000, 1001, cout).astype(np.int32),
                        "m0": g.integers(16384, 32768, cout).astype(np.int16),
                        "n": g.integers(21, 27, cout).astype(np.uint8)}
    if bias_conv2 is not None:
        layers["conv2"]["bias"][0] = bias_conv2
    if w_conv3 is not None:
        layers["conv3"]["W"][:] = w_conv3
    return R.IntModel(layers=layers, gap_m0=np.full(32, 24259, np.int16), gap_n=np.full(32, 18, np.uint8),
                      s_in=1 / 127)


class Checks(unittest.TestCase):
    """The exporter refuses to write a file that breaks a rule (spec 3.3, 6.3, 6.5)."""

    def test_a_valid_model_passes_and_reports_the_limits(self):
        rep = Q.check_model(_model_with())
        self.assertEqual(rep["conv3"]["bias_limit_6_3"], 2_142_801_919)           # spec 6.2 table
        self.assertEqual(rep["conv1"]["bias_limit_6_3"], 2_146_443_263)
        self.assertEqual(rep["conv2"]["bias_limit_6_3"], 2_145_142_783)
        self.assertEqual(rep["dense"]["bias_limit_6_3"], 2_146_963_455)
        self.assertEqual(len(rep["conv3"]["worst_case_acc_per_channel"]), 32)

    def test_worst_case_is_128_sum_abs_w_plus_abs_bias(self):
        m = _model_with()
        rep = Q.check_model(m)
        lay = m.layers["conv2"]
        want = 128 * np.abs(lay["W"].astype(np.int64)).sum(axis=1) + np.abs(lay["bias"].astype(np.int64))
        self.assertEqual(rep["conv2"]["worst_case_acc_per_channel"], want.tolist())

    def test_bias_one_over_the_limit_is_rejected(self):
        limit = 2_145_142_783                                          # conv2, K = 144
        Q.check_model(_model_with(bias_conv2=limit))                   # at the limit: fine
        for bad in (limit + 1, -(limit + 1)):
            with self.assertRaises(Q.ExportError):
                Q.check_model(_model_with(bias_conv2=bad))

    def test_worst_case_with_all_127_weights_fits(self):
        rep = Q.check_model(_model_with(w_conv3=127))
        self.assertEqual(rep["conv3"]["worst_case_acc_max"] >= 128 * 127 * 288, True)
        self.assertLess(rep["conv3"]["worst_case_acc_max"], 2 ** 31)

    def test_out_of_range_multiplier_or_shift_is_rejected(self):
        for field, value in (("m0", 16383), ("m0", 0), ("n", 0), ("n", 47)):
            m = _model_with()
            m.layers["conv3"][field][5] = value
            with self.assertRaises(AssertionError, msg=f"{field}={value}"):
                Q.check_model(m)

    def test_gap_channels_must_share_one_pair(self):
        m = _model_with()
        m.gap_m0[7] = 24260
        with self.assertRaises(Q.ExportError):
            Q.check_model(m)

    def test_multiplier_accuracy_check_fires(self):
        m = _model_with()
        M = {"conv1": m.layers["conv1"]["m0"] * np.exp2(-m.layers["conv1"]["n"].astype(float)) * 1.01}
        with self.assertRaises(Q.ExportError):
            Q.check_model(m, M)


class Calibration(unittest.TestCase):
    def test_synthetic_windows(self):
        w = Q.synthetic_windows(40, seed=1)
        self.assertEqual((w.shape, w.dtype), ((40, 8000), np.float32))
        self.assertLessEqual(float(np.abs(w).max()), 1.0)
        self.assertTrue(np.isfinite(w).all())
        np.testing.assert_array_equal(w, Q.synthetic_windows(40, seed=1))
        self.assertFalse(np.array_equal(w, Q.synthetic_windows(40, seed=2)))

    def test_fullscale_input_scale_is_exactly_one_over_127(self):
        wts = random_float_weights(1)
        win = Q.synthetic_windows(30, seed=3) * np.float32(0.5)           # peak 0.5, not full scale
        sc = Q.activation_scales(wts, win, 99.99, "fullscale")
        self.assertEqual(sc["s_in"], 1.0 / 127.0)
        sc2 = Q.activation_scales(wts, win, 99.99, "calibrated")
        self.assertLess(sc2["s_in"], sc["s_in"])                             # follows the real peak
        for k in ("s_in", "s1", "s2", "s3", "sG", "sZ"):
            self.assertGreater(sc[k], 0.0)

    def test_percentile_100_is_the_maximum(self):
        wts = random_float_weights(2)
        win = Q.synthetic_windows(20, seed=4)
        sc = Q.activation_scales(wts, win, 100.0, "fullscale")
        fl = Q.float_forward(wts, win)
        self.assertAlmostEqual(sc["s1"], float(np.abs(fl["a1"]).max()) / 127.0, places=5)
        self.assertAlmostEqual(sc["sZ"], float(np.abs(fl["logits"]).max()) / 127.0, places=5)
        self.assertLess(Q.activation_scales(wts, win, 99.0, "fullscale")["s1"], sc["s1"])

    def test_dead_tensor_is_an_error(self):
        wts = random_float_weights(3)
        wts["conv1"]["kernel"][:] = 0
        wts["conv1"]["bias"][:] = -1.0                                  # ReLU kills everything
        with self.assertRaises(Q.ExportError):
            Q.activation_scales(wts, Q.synthetic_windows(10, seed=5), 99.99, "fullscale")

    def test_invalid_percentile(self):
        for pct in (0, -1, 101, float("nan")):
            with self.assertRaises(Q.ExportError):
                Q.activation_scales({}, np.empty((0, 8000)), pct, "fullscale")

    def test_load_calibration_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "w.npy"
            np.save(p, np.zeros((5, 8000), np.float32))
            self.assertEqual(Q.load_calibration(p, 1000, 1).shape, (5, 8000))
            self.assertEqual(Q.load_calibration(p, 3, 1).shape, (3, 8000))                 # subsampled
            np.save(p, np.zeros((5, 8000, 1), np.float32))
            self.assertEqual(Q.load_calibration(p, 1000, 1).shape, (5, 8000))
            for bad in (np.empty((0, 8000), np.float32), np.zeros((1, 8000), np.int16),
                        np.zeros((5, 7999), np.float32), np.full((2, 8000), 1.5, np.float32),
                        np.full((2, 8000), np.nan, np.float32)):
                np.save(p, bad)
                with self.assertRaises(Q.ExportError):
                    Q.load_calibration(p, 1000, 1)

    def test_float_forward_shapes_and_relu(self):
        fl = Q.float_forward(random_float_weights(4), Q.synthetic_windows(3, seed=6))
        self.assertEqual(fl["a1"].shape, (3, 993, 16))
        self.assertEqual(fl["a2"].shape, (3, 248, 32))
        self.assertEqual(fl["a3"].shape, (3, 62, 32))
        self.assertEqual(fl["gap"].shape, (3, 32))
        self.assertEqual(fl["logits"].shape, (3, 5))
        for k in ("a1", "a2", "a3"):
            self.assertGreaterEqual(float(fl[k].min()), 0.0)

    def test_stratified_subset(self):
        import make_calib_windows as M
        y = np.array([0] * 50 + [1] * 5 + [2] * 30)
        idx = np.arange(len(y))
        keep = M.stratified_subset(y, idx, 10, 1)
        self.assertEqual(sorted(np.bincount(y[keep]).tolist()), [5, 10, 10])
        self.assertEqual(keep.tolist(), sorted(keep.tolist()))
        np.testing.assert_array_equal(keep, M.stratified_subset(y, idx, 10, 1))
        only_train = np.arange(0, 50)                                    # indices outside `idx` are never used
        self.assertTrue(set(M.stratified_subset(y, only_train, 10, 1)) <= set(only_train))


class EndToEnd(unittest.TestCase):
    """Export a random float network on synthetic windows and check what comes out."""

    @classmethod
    def setUpClass(cls):
        cls.weights = random_float_weights(7)
        cls.windows = Q.synthetic_windows(60, seed=8)
        cls.scales = Q.activation_scales(cls.weights, cls.windows, 99.99, "fullscale")
        cls.model, cls.extra = Q.quantize_model(cls.weights, cls.scales)

    def test_arrays_obey_the_spec(self):
        R.validate_model(self.model)
        rep = Q.check_model(self.model)
        for name in Q.LAYER_ORDER:
            self.assertLess(rep[name]["worst_case_acc_max"], 2 ** 31)

    def test_gap_multiplier_order_and_value(self):
        M_gap = self.scales["s3"] / (62.0 * self.scales["sG"])
        self.assertEqual(self.extra["M_gap"], M_gap)
        m0, n = Q.choose_m0_n([M_gap])
        self.assertTrue((self.model.gap_m0 == m0[0]).all())
        self.assertTrue((self.model.gap_n == n[0]).all())

    def test_requantization_matches_ideal_real_rounding(self):
        """Per layer: the integer output equals round_half_up(acc * s_in * s_w / s_out) up to 1 LSB.

        Same check as spec 3.3 promises: m0 / 2^n approximates M to 2^-14, so a result can differ
        from exact real arithmetic by at most 1, and only when the exact value is within about 2^-14
        relative of a rounding boundary. A bug in `(m0, n)`, the bias, the order of the scales or
        the shift would show up here as large differences.
        """
        chain = {"conv1": ("s_in", "s1", "acc1", "a1", 0), "conv2": ("s1", "s2", "acc2", "a2", 0),
                 "conv3": ("s2", "s3", "acc3", "a3", 0), "dense": ("sG", "sZ", "acc_dense", "z", -128)}
        trs = [R.trace(R.quantize_input(w, self.model.s_in), self.model) for w in self.windows[:20]]
        for name, (si, so, ka, ky, lo) in chain.items():
            s_w = self.extra["s_w"][name]
            acc = np.stack([t[ka] for t in trs]).astype(np.float64)
            y = np.stack([t[ky] for t in trs]).astype(np.int64)
            ideal = np.clip(R.round_half_up(acc * (self.scales[si] * s_w) / self.scales[so]), lo, 127).astype(np.int64)
            diff = np.abs(ideal - y)
            self.assertLessEqual(int(diff.max()), 1, name)
            self.assertLess(float(np.mean(diff > 0)), 1e-3, name)
        gs = np.stack([t["gsum"] for t in trs]).astype(np.float64)
        g = np.stack([t["g"] for t in trs]).astype(np.int64)
        ideal = np.clip(R.round_half_up(gs * self.scales["s3"] / (62.0 * self.scales["sG"])), 0, 127).astype(np.int64)
        self.assertLessEqual(int(np.abs(ideal - g).max()), 1)

    def test_integer_pipeline_follows_the_float_network(self):
        # a bug detector, not an accuracy: logits and class of the integer model vs the float model
        sub = self.windows[:30]
        fl = Q.float_forward(self.weights, sub)
        z = np.stack([R.trace(R.quantize_input(w, self.model.s_in), self.model)["z"] for w in sub]).astype(float)
        z *= self.scales["sZ"]
        rel = np.sqrt(np.mean((z - fl["logits"]) ** 2)) / np.sqrt(np.mean(fl["logits"] ** 2))
        self.assertLess(float(rel), 0.35)
        corr = np.corrcoef(z.ravel(), fl["logits"].ravel())[0, 1]
        self.assertGreater(float(corr), 0.95)

    def test_deterministic(self):
        m2, _ = Q.quantize_model(self.weights, Q.activation_scales(self.weights, self.windows, 99.99, "fullscale"))
        for name in Q.LAYER_ORDER:
            for k in R.LAYER_ARRAYS:
                np.testing.assert_array_equal(m2.layers[name][k], self.model.layers[name][k])

    def test_loader_rejects_invalid_hardware_parameters(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.npz"
            Q.save_npz(path, self.model, self.scales, self.extra,
                       {"calib_source": "test", "percentile": 99.99, "n_windows": len(self.windows)})
            with np.load(path) as data:
                original = dict(data)
            for field in ("gap_m0", "gap_n", "conv3_bias"):
                changed = original[field].copy()
                changed[-1] = -2147483648 if field == "conv3_bias" else int(changed[0]) ^ 1
                np.savez(path, **{**original, field: changed})
                with self.subTest(field=field), self.assertRaises(ValueError):
                    R.load_model_int(path)

    def test_npz_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "model_int.npz"
            Q.save_npz(p, self.model, self.scales, self.extra,
                       {"calib_source": "test", "percentile": 99.99, "n_windows": len(self.windows)})
            back = R.load_model_int(p)
            for name in Q.LAYER_ORDER:
                for k in R.LAYER_ARRAYS:
                    np.testing.assert_array_equal(back.layers[name][k], self.model.layers[name][k])
                    self.assertEqual(back.layers[name][k].dtype, self.model.layers[name][k].dtype)
            np.testing.assert_array_equal(back.gap_m0, self.model.gap_m0)
            self.assertEqual(back.s_in, self.model.s_in)
            with np.load(p, allow_pickle=False) as z:                    # no pickled objects, spec keys present
                for name in Q.LAYER_ORDER:
                    for k in R.LAYER_ARRAYS:
                        self.assertIn(f"{name}_{k}", z.files)
                self.assertIn("gap_m0", z.files)
                self.assertEqual(int(z["format_version"]), Q.FORMAT_VERSION)

    def test_dead_channel_survives_the_export(self):
        w = random_float_weights(8)
        w["conv2"]["kernel"][:, :, 4] = 0.0                               # a pruned channel
        w["conv2"]["bias"][4] = 0.0
        wins = Q.synthetic_windows(20, seed=9)
        sc = Q.activation_scales(w, wins, 99.99, "fullscale")
        model, _ = Q.quantize_model(w, sc)
        Q.check_model(model)
        self.assertTrue((model.layers["conv2"]["W"][4] == 0).all())


class KerasWeights(unittest.TestCase):
    """The dependency-free loader (spec 5.1 numbers on the real quick model)."""

    @classmethod
    def setUpClass(cls):
        if not QUICK.exists():
            raise unittest.SkipTest(f"{QUICK} not found")
        cls.w = KW.load_keras_weights(QUICK)

    def test_shapes_and_totals_match_spec_5_1(self):
        self.assertEqual(list(self.w), ["conv1", "conv2", "conv3", "dense"])
        shapes = {"conv1": (64, 1, 16), "conv2": (9, 16, 32), "conv3": (9, 32, 32), "dense": (32, 5)}
        for name, shape in shapes.items():
            self.assertEqual(self.w[name]["kernel"].shape, shape)
            self.assertEqual(self.w[name]["bias"].shape, (shape[-1],))
            self.assertEqual(self.w[name]["kernel"].dtype, np.float32)
        self.assertEqual(sum(v["kernel"].size for v in self.w.values()), 15_008)
        self.assertEqual(sum(v["bias"].size for v in self.w.values()), 85)

    def test_values_are_plausible_trained_weights(self):
        for name, v in self.w.items():
            self.assertTrue(np.isfinite(v["kernel"]).all())
            self.assertGreater(float(np.abs(v["kernel"]).max()), 0.05, name)
            self.assertLess(float(np.abs(v["kernel"]).max()), 5.0, name)

    def test_optimizer_state_proves_the_float_decoding(self):
        # model.weights.h5 also holds Adam's state: the step counter (an int32) and the learning
        # rate must read back as 1000 steps and 0.001, and the second moments must be >= 0.
        with zipfile.ZipFile(QUICK) as z:
            arrays = KW._read_all_builtin(z.read("model.weights.h5"))
        self.assertEqual(int(arrays["/optimizer/vars/0"]), 1000)
        self.assertAlmostEqual(float(arrays["/optimizer/vars/1"]), 0.001, places=7)
        for i in range(3, 18, 2):
            self.assertGreaterEqual(float(arrays[f"/optimizer/vars/{i}"].min()), 0.0)

    def test_matches_keras_when_keras_is_installed(self):
        try:
            import keras
        except ImportError:
            self.skipTest("keras not installed")
        model = keras.saving.load_model(QUICK, compile=False)
        for layer in model.layers:
            if layer.name in self.w:
                k, b = layer.get_weights()
                np.testing.assert_array_equal(self.w[layer.name]["kernel"], k)
                np.testing.assert_array_equal(self.w[layer.name]["bias"], b)

    def test_float_forward_matches_keras_when_installed(self):
        try:
            import keras
        except ImportError:
            self.skipTest("keras not installed")
        model = keras.saving.load_model(QUICK, compile=False)
        win = Q.synthetic_windows(4, seed=10)
        want = np.asarray(model.predict(win[..., None], verbose=0), dtype=np.float64)
        got = Q.float_forward(self.w, win)["logits"]
        np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-3)

    def test_incompatible_architecture_with_same_weights(self):
        with zipfile.ZipFile(QUICK) as archive:
            raw = archive.read("config.json")
        for index, key, value in [(0, "batch_shape", [None, 3200, 1]),
                                  (1, "strides", [4]), (2, "pool_size", [2]),
                                  (7, "activation", "softmax")]:
            cfg = json.loads(raw)
            cfg["config"]["layers"][index]["config"][key] = value
            with self.subTest(key=key), self.assertRaises(KW.WeightsFormatError):
                KW._check_architecture(cfg)

    def test_rejects_garbage(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.keras"
            with zipfile.ZipFile(p, "w") as z:
                z.writestr("config.json", json.dumps({"config": {"layers": []}}))
                z.writestr("model.weights.h5", b"not an hdf5 file at all")
            try:
                import h5py                                                # noqa: F401
                self.skipTest("h5py installed: the fallback would also fail but with its own error type")
            except ImportError:
                pass
            with self.assertRaises(KW.WeightsFormatError):
                KW.load_keras_weights(p)

    def test_layer_path_mapping(self):
        cfg = {"config": {"layers": [{"class_name": "InputLayer", "config": {"name": "input"}},
                                     {"class_name": "Conv1D", "config": {"name": "conv1"}},
                                     {"class_name": "MaxPooling1D", "config": {"name": "pool1"}},
                                     {"class_name": "Conv1D", "config": {"name": "conv2"}},
                                     {"class_name": "Conv1D", "config": {"name": "conv3"}},
                                     {"class_name": "Dense", "config": {"name": "dense"}}]}}
        self.assertEqual(KW._weighted_layers(cfg),
                         [("conv1", "Conv1D", "conv1d"), ("conv2", "Conv1D", "conv1d_1"),
                          ("conv3", "Conv1D", "conv1d_2"), ("dense", "Dense", "dense")])


class CommandLine(unittest.TestCase):
    """`python quantize.py ...` end to end in a subprocess."""

    @classmethod
    def setUpClass(cls):
        if not QUICK.exists():
            raise unittest.SkipTest(f"{QUICK} not found")

    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(HERE / "quantize.py"), *args],
                              capture_output=True, text=True, timeout=300)

    def test_provisional_export_then_verify(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "model_int.npz"
            r = self.run_cli("--synthetic-calib", "30", "--out", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("PROVISIONAL", r.stdout)
            self.assertIn("all spec checks passed", r.stdout)
            rep = json.loads((Path(d) / "model_int_report.json").read_text())
            self.assertTrue(rep["calibration"]["provisional"])
            self.assertFalse(rep["accuracy_reported"])
            with np.load(out, allow_pickle=False) as z:
                self.assertTrue(str(z["calib_source"]).startswith("SYNTHETIC"))
            v = self.run_cli("--verify", str(out))
            self.assertEqual(v.returncode, 0, v.stderr)
            self.assertIn("all spec checks passed", v.stdout)

    def test_real_calibration_file_is_not_marked_provisional(self):
        with tempfile.TemporaryDirectory() as d:
            calib = Path(d) / "c.npy"
            np.save(calib, Q.synthetic_windows(20, seed=11))                # stands in for a real file
            out = Path(d) / "m.npz"
            r = self.run_cli("--calib", str(calib), "--out", str(out), "--percentile", "100")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("PROVISIONAL", r.stdout)

    def test_no_calibration_given_is_an_error(self):
        r = self.run_cli()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--calib", r.stderr)

    def test_broken_calibration_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            calib = Path(d) / "c.npy"
            np.save(calib, np.full((5, 8000), 3.0, np.float32))             # outside [-1, 1]
            out = Path(d) / "m.npz"
            r = self.run_cli("--calib", str(calib), "--out", str(out))
            self.assertEqual(r.returncode, 1)
            self.assertIn("EXPORT FAILED", r.stderr)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

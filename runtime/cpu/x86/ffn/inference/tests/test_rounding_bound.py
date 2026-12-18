"""Soundness of `rounding_bound` against float32 evaluations of the equation in four summation orders.

Runs on any machine with the ML interpreter, the Mac included (no x86 kernel is built):

    python -B -m unittest discover -s cpu/x86/ffn/inference/tests -p 'test_*.py' -v

The float32 emulations sum every inner product sequentially, in reverse, pairwise (numpy's `sum`) and with a fused
multiply-add (exact float64 product, one rounding per step), with the activation rounded to float32; each must stay
within the bound on every output. A real export layer is used when `HFFN_ASSETS` holds it;
the test is skipped otherwise. The ratios printed are diagnostics.
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
RUNTIME = next(p for p in HERE.parents if (p / "common/ffn/hffn_ffn_layers").is_dir())
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RUNTIME / "common/ffn"))

import rounding_bound  # noqa: E402
from hffn_ffn_layers import layers, reference  # noqa: E402
from hffn_ffn_layers.synth import CompactLayer  # noqa: E402

ORDERS = ("sequential", "reverse", "pairwise", "fma")


def terms_by_output(index: np.ndarray, count: int):
    """Slots grouped by their output (stable order) and padded to a rectangle: (slots[count, k], valid)."""
    order = np.argsort(index, kind="stable")
    sizes = np.bincount(index, minlength=count)
    width = int(sizes.max()) if sizes.size else 0
    slots = np.zeros((count, width), dtype=np.int64)
    valid = np.zeros((count, width), dtype=bool)
    start = 0
    for row, size in enumerate(sizes):
        slots[row, :size] = order[start:start + size]
        valid[row, :size] = True
        start += size
    return slots, valid


def inner32(values: np.ndarray, valid: np.ndarray, bias: np.ndarray, order: str) -> np.ndarray:
    """float32 `bias + sum(values)` along the last axis (values: exact float64 products of float32 factors)."""
    values = np.where(valid, values, 0.0)
    if order == "reverse":
        values = values[..., ::-1]
    if order == "pairwise":
        return (bias.astype(np.float32) + values.astype(np.float32).sum(axis=-1, dtype=np.float32)).astype(np.float32)
    acc = np.broadcast_to(bias.astype(np.float32), values.shape[:-1]).copy()
    for j in range(values.shape[-1]):
        if order == "fma":
            acc = (acc.astype(np.float64) + values[..., j]).astype(np.float32)
        else:
            acc = (acc + values[..., j].astype(np.float32)).astype(np.float32)
    return acc


def forward32(layer: CompactLayer, x: np.ndarray, order: str) -> np.ndarray:
    up_hidden = np.repeat(np.arange(layer.d_ff), np.diff(layer.up_offsets))
    slots, valid = terms_by_output(up_hidden, layer.d_ff)
    products = x.astype(np.float64)[:, layer.up_idx[slots]] * layer.up_val.astype(np.float64)[slots]
    z = inner32(products, valid, layer.b_up, order)
    h = reference.gelu_exact(z.astype(np.float64)).astype(np.float32)
    down_hidden = np.repeat(np.arange(layer.d_ff), np.diff(layer.down_offsets))
    slots, valid = terms_by_output(layer.down_idx.astype(np.int64), layer.d_model)
    products = h.astype(np.float64)[:, down_hidden[slots]] * layer.down_val.astype(np.float64)[slots]
    return inner32(products, valid, layer.b_down, order)


class Soundness(unittest.TestCase):
    def check(self, layer: CompactLayer, x: np.ndarray, label: str):
        expected = reference.forward(layer, x)
        bound = rounding_bound.forward_bound(layer, x)
        self.assertTrue(np.all(bound > 0))
        for order in ORDERS:
            error = np.abs(forward32(layer, x, order).astype(np.float64) - expected)
            ratio = float((error / bound).max())
            print(f"{label} {order}: max error {error.max():.3e}, max error/bound {ratio:.3e}, "
                  f"median bound {np.median(bound):.3e}")
            self.assertLessEqual(ratio, 1.0, f"{label} {order}")

    def test_synthetic_layers(self):
        for name in layers.names():
            layer, case = layers.load(name)
            self.check(layer, layers.make_input(case, 8), f"synthetic {name}")

    def test_real_export_layer(self):
        if "HFFN_ASSETS" not in os.environ:
            self.skipTest("HFFN_ASSETS is not set")
        path = Path(os.environ["HFFN_ASSETS"]) / "pythia/exports/pythia410m_sparse80_ffn_only/export/layer6"
        if not path.is_dir():
            self.skipTest(f"no export at {path}")
        sys.path.insert(0, str(RUNTIME / "common/pythia"))
        sys.path.insert(0, str(RUNTIME / "cpu/common/ffn/training"))
        from hffn_ffn_training.layer import export_layers, load
        paths = [p for p in export_layers(path.parent) if p.parent.name == "layer6"]
        raw = load(paths[0])
        a = lambda t: np.ascontiguousarray(t.detach().cpu().numpy())  # noqa: E731
        layer = CompactLayer(
            d_model=int(raw.d_model), d_ff=int(raw.d_ff), groups=a(raw.groups).astype(np.int32),
            up_offsets=a(raw.up_offsets).astype(np.int32), up_idx=a(raw.up_idx).astype(np.int16),
            up_val=a(raw.up_val).astype(np.float32), b_up=a(raw.b_up).astype(np.float32),
            down_offsets=a(raw.down_offsets).astype(np.int32), down_idx=a(raw.down_idx).astype(np.int16),
            down_val=a(raw.down_val).astype(np.float32), b_down=a(raw.b_down).astype(np.float32))
        x = np.random.default_rng(712 + 8).standard_normal((8, layer.d_model), dtype=np.float32)
        self.check(layer, x, "pythia410m_sparse80 layer6 N8")


class Constants(unittest.TestCase):
    def test_gelu_lipschitz_covers_the_derivative(self):
        from math import erf, exp, pi, sqrt
        grid = np.linspace(-20.0, 20.0, 400001)
        derivative = [0.5 * (1 + erf(v / sqrt(2))) + v * exp(-v * v / 2) / sqrt(2 * pi) for v in grid]
        self.assertLess(max(derivative), rounding_bound.GELU_LIPSCHITZ)
        self.assertGreater(max(derivative), 1.128)

    def test_gamma_refuses_too_long_products(self):
        with self.assertRaises(ValueError):
            rounding_bound.gamma(np.array([2 ** 24]))


if __name__ == "__main__":
    unittest.main()


class ExactStructure(unittest.TestCase):
    """The substituted computation is exact in every order (float32 emulations equal the int64 result)."""

    def test_float32_orders_equal_exact(self):
        import exact_structure
        for name in layers.names():
            layer, _ = layers.load(name)
            integer = exact_structure.substitute(layer, 712 * 1000)
            for n in (1, 8):
                xi = exact_structure.inputs(n, layer.d_model, 712 + 2000 + n)
                exact = exact_structure.expected(integer, xi)
                for order in ORDERS:
                    self.assertTrue(np.array_equal(forward32(integer, xi, order), exact), f"{name} {order} N{n}")
                for kind in ("down", "up"):
                    broken, _ = exact_structure.fault(integer, kind, 712 + 3000 + n)
                    self.assertFalse(np.array_equal(forward32(broken, xi, "sequential"), exact), f"{name} {kind}")


class Float64Products(unittest.TestCase):
    """The float64 products of `Float64Layer` equal a direct `np.add.at` evaluation of the same formulas (the oracle,
    the bound) and the int64 result of the substituted values, on the synthetic layers."""

    def test_equals_add_at(self):
        u = rounding_bound
        for name in layers.names():
            layer, case = layers.load(name)
            x = layers.make_input(case, 7).astype(np.float64)
            referee = u.Float64Layer(layer)
            up_deg = np.diff(layer.up_offsets).astype(np.int64)
            up_hidden = np.repeat(np.arange(layer.d_ff), up_deg)
            z = np.tile(layer.b_up.astype(np.float64), (7, 1))
            np.add.at(z.T, up_hidden, (x[:, layer.up_idx] * layer.up_val).T)
            a = np.tile(np.abs(layer.b_up.astype(np.float64)), (7, 1))
            np.add.at(a.T, up_hidden, (np.abs(x[:, layer.up_idx]) * np.abs(layer.up_val.astype(np.float64))).T)
            e_z = u.gamma(up_deg + 1) * a + u.TINY * (up_deg + 1)
            e_h = u.activation_error(z, e_z)
            h = np.abs(reference.gelu_exact(z))
            down_hidden = np.repeat(np.arange(layer.d_ff), np.diff(layer.down_offsets).astype(np.int64))
            idx = layer.down_idx.astype(np.int64)
            w = np.abs(layer.down_val.astype(np.float64))
            d = np.tile(np.abs(layer.b_down.astype(np.float64)), (7, 1))
            np.add.at(d.T, idx, ((h + e_h)[:, down_hidden] * w).T)
            c = np.zeros((7, layer.d_model))
            np.add.at(c.T, idx, (e_h[:, down_hidden] * w).T)
            k = np.bincount(idx, minlength=layer.d_model) + 1
            direct = u.gamma(k) * d + c + u.TINY * k
            np.testing.assert_allclose(referee.bound(x.astype(np.float32)), direct, rtol=1e-12)
            np.testing.assert_allclose(referee.hidden(x)[0], z, rtol=1e-12, atol=1e-12)
            oracle = reference.forward(layer, x.astype(np.float32))
            scale = float(np.abs(oracle).max()) or 1.0
            self.assertLessEqual(float(np.abs(referee.forward(x.astype(np.float32)) - oracle).max()), 1e-12 * scale)

    def test_exact_equals_int64(self):
        import exact_structure
        for name in layers.names():
            layer, _ = layers.load(name)
            integer = exact_structure.substitute(layer, 712 * 1000)
            xi = exact_structure.inputs(7, layer.d_model, 712 + 2007)
            up_hidden = np.repeat(np.arange(layer.d_ff), np.diff(layer.up_offsets).astype(np.int64))
            z = np.tile(integer.b_up.astype(np.int64), (7, 1))
            np.add.at(z.T, up_hidden, (xi.astype(np.int64)[:, layer.up_idx] * integer.up_val.astype(np.int64)).T)
            down_hidden = np.repeat(np.arange(layer.d_ff), np.diff(layer.down_offsets).astype(np.int64))
            y = np.tile(integer.b_down.astype(np.int64), (7, 1))
            np.add.at(y.T, layer.down_idx.astype(np.int64), (z[:, down_hidden] * integer.down_val.astype(np.int64)).T)
            self.assertTrue(np.array_equal(exact_structure.expected(integer, xi), y.astype(np.float32)), name)

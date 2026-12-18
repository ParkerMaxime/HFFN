"""Per-output forward error bound of a float32 evaluation of the HFFN layer equation.

The accuracy rule of the check at the layer level: a per-output rounding bound. For
`z = W_up x + b_up`, `h = gelu(z)`, `y = W_down h + b_down`, evaluated in float32 in any summation order, with or
without FMA contraction, `|y_float32 - y| <= bound` for every output and token, where `bound` is computed here in
float64 from the layer's values and the input. Every constant is a property of the float format, of the equation or
of the documentation of the math library the kernel links (the derivation is in the leaf README, *How it is checked*); none is fitted
to a result.

Check utility only. The layer's compact values are scattered once per layer into float64 matrices of the activation
space (`Float64Layer`, zeros off the support, a slot repeated in the support summed as the compact sum does), and
every inner product of the bound, of the float64 oracle and of the exact structure (`exact_structure.expected`) is a
float64 matrix product over them: the same sums as the direct equation, the zeros adding nothing. These matrices are
the referee's arrays (the oracle of the dense references), built and read by the check only; the kernel under
check reads its own compact storage. The bound's own float64 evaluation, in any order of these products, has a
relative error below `1e-12`, far inside the slack of a worst-case bound, and the oracle's own rounding is counted in
`UNIT`.
"""
from __future__ import annotations

import numpy as np

from hffn_ffn_layers.reference import gelu_exact

# Unit roundoff of float32, plus the oracle's own float64 rounding (which the bound then also covers).
UNIT = 2.0 ** -24 + 2.0 ** -53
# Absolute error of one float32 operation whose result is subnormal or flushed to zero (-ffast-math sets FTZ/DAZ):
# below 2^-126 per operation; counted twice per term for the product and the addition.
TINY = 2.0 ** -125
# sup over z of gelu'(z) = Phi(z) + z phi(z), reached at z = sqrt(2): 0.9214 + 0.2076 = 1.12899..., rounded up.
GELU_LIPSCHITZ = 1.13
# glibc manual, section 19.7 "Known Maximum Errors in Math Functions": the vector versions of functions in the
# x86_64 libmvec library have a maximum error of 4 ulps (the kernel's 8-lane `_ZGVdN8v_erff`); the scalar `erff` of
# the tails is taken under the same bound.
ERF_ULPS = 4
# Evaluation error of gelu(v) = v * 0.5 * (1 + erf(v * c)) in float32, in units of UNIT * |v|:
# 0.5 * (3 + 2 * ERF_ULPS) for the erf argument, the erf itself and the sum 1 + erf, plus 1 for the last product,
# plus 0.5 for second-order terms.
GELU_FACTOR = ERF_ULPS + 3


def scatter(layer, up_values: np.ndarray, down_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`up[d_model, d_ff]` and `down[d_ff, d_model]` in float64: the compact values at their support positions."""
    up_hidden = np.repeat(np.arange(layer.d_ff), np.diff(layer.up_offsets).astype(np.int64))
    down_hidden = np.repeat(np.arange(layer.d_ff), np.diff(layer.down_offsets).astype(np.int64))
    up = np.zeros((layer.d_model, layer.d_ff))
    np.add.at(up, (layer.up_idx.astype(np.int64), up_hidden), np.asarray(up_values, dtype=np.float64))
    down = np.zeros((layer.d_ff, layer.d_model))
    np.add.at(down, (down_hidden, layer.down_idx.astype(np.int64)), np.asarray(down_values, dtype=np.float64))
    return up, down


class Float64Layer:
    """The float64 referee of one layer: its values, their absolute values and the degrees of every inner product."""

    def __init__(self, layer):
        up_val, down_val = layer.up_val.astype(np.float64), layer.down_val.astype(np.float64)
        self.d_model = int(layer.d_model)
        self.up, self.down = scatter(layer, up_val, down_val)
        self.abs_up, self.abs_down = scatter(layer, np.abs(up_val), np.abs(down_val))
        self.b_up, self.b_down = layer.b_up.astype(np.float64), layer.b_down.astype(np.float64)
        # Terms of each inner product, the bias counted: the up degree of each hidden neuron, the down slots of each
        # output.
        self.k_up = np.diff(layer.up_offsets).astype(np.int64) + 1
        self.k_down = np.bincount(layer.down_idx.astype(np.int64), minlength=self.d_model).astype(np.int64) + 1

    def hidden(self, x_nt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`z[N, d_ff]` in float64 and the bound `e_z` of its float32 evaluation."""
        x = x_nt.astype(np.float64)
        z = x @ self.up + self.b_up[None, :]
        absolute = np.abs(self.b_up)[None, :] + np.abs(x) @ self.abs_up
        e_z = gamma(self.k_up)[None, :] * absolute + TINY * self.k_up[None, :]
        return z, e_z

    def forward(self, x_nt: np.ndarray) -> np.ndarray:
        """The float64 oracle: `y[N, d_model]` of the direct equation (exact GELU)."""
        return gelu_exact(self.hidden_values(x_nt)) @ self.down + self.b_down[None, :]

    def hidden_values(self, x_nt: np.ndarray) -> np.ndarray:
        return x_nt.astype(np.float64) @ self.up + self.b_up[None, :]

    def bound(self, x_nt: np.ndarray) -> np.ndarray:
        """`bound[N, d_model]`: the forward error bound of every output of every token."""
        z, e_z = self.hidden(x_nt)
        h = np.abs(gelu_exact(z))
        e_h = activation_error(z, e_z)
        del z, e_z
        # Sum of the absolute computed terms, |b_down| + sum |w| (|h| + e_h), and the error the inputs of the down sum
        # already carry, sum |w| e_h.
        absolute = np.abs(self.b_down)[None, :] + (h + e_h) @ self.abs_down
        carried = e_h @ self.abs_down
        return gamma(self.k_down)[None, :] * absolute + carried + TINY * self.k_down[None, :]


def gamma(k: np.ndarray) -> np.ndarray:
    """`gamma_k = k u / (1 - k u)`: the relative bound of a sum of `k` rounded operations, in any order."""
    k = np.asarray(k, dtype=np.float64)
    if np.any(k * UNIT >= 1.0):
        raise ValueError("an inner product too long for gamma_k")
    return k * UNIT / (1.0 - k * UNIT)


def activation_error(z: np.ndarray, e_z: np.ndarray) -> np.ndarray:
    """Bound of `|gelu_float32(z_float32) - gelu(z)|`: the up error through the Lipschitz constant, plus the
    evaluation error of the activation at the float32 argument (`|z_float32| <= |z| + e_z`)."""
    return GELU_LIPSCHITZ * e_z + GELU_FACTOR * UNIT * (np.abs(z) + e_z) + 4 * TINY


def forward_bound(layer, x_nt: np.ndarray, referee: Float64Layer | None = None) -> np.ndarray:
    """`bound[N, d_model]` of `layer` on `x_nt` (`Float64Layer(layer).bound`)."""
    return (referee or Float64Layer(layer)).bound(x_nt)


def largest_down_slot(layer, x_nt: np.ndarray, referee: Float64Layer | None = None) -> int:
    """Positive control rule: the down slot of largest `|w| max_t |h_t|` on this input."""
    referee = referee or Float64Layer(layer)
    h = np.abs(gelu_exact(referee.hidden_values(x_nt))).max(axis=0)
    down_hidden = np.repeat(np.arange(layer.d_ff), np.diff(layer.down_offsets).astype(np.int64))
    return int(np.argmax(np.abs(layer.down_val.astype(np.float64)) * h[down_hidden]))


def largest_up_slot(layer, x_nt: np.ndarray) -> int:
    """Diagnostic control rule: the up slot of largest `|u| max_t |x_t|` on this input."""
    x = np.abs(x_nt.astype(np.float64)).max(axis=0)
    return int(np.argmax(np.abs(layer.up_val.astype(np.float64)) * x[layer.up_idx]))


def detectable_down_fraction(layer, x_nt: np.ndarray, limit: np.ndarray, referee: Float64Layer | None = None) -> float:
    """Diagnostic: the fraction of down slots whose loss the gate detects for certain on this input.

    A kernel that drops slot `s` (weight `w`, hidden `r`, output `o`) is off the float64 output by at least
    `|w h_t[r]| - bound[t, o]` (its own rounding is within the bound), so the loss is detected for certain when
    `|w h_t[r]| > 2 bound[t, o]` on some token `t`.
    """
    referee = referee or Float64Layer(layer)
    h = np.abs(gelu_exact(referee.hidden_values(x_nt)))
    down_hidden = np.repeat(np.arange(layer.d_ff), np.diff(layer.down_offsets).astype(np.int64))
    down_idx = layer.down_idx.astype(np.int64)
    term = h[:, down_hidden] * np.abs(layer.down_val.astype(np.float64))[None, :]
    seen = (term > 2.0 * limit[:, down_idx]).any(axis=0)
    return float(seen.mean()) if seen.size else 0.0

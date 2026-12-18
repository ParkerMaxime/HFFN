"""Exact structure check: the real support of an export with substituted integer values (see the leaf README, *How it is checked*).

The accuracy rules of the check: exact where exactness is claimed, and at the layer level the exact structure on
substituted values. The kernel runs on the export's own index arrays and offsets (and the routes it
derives from them), with values chosen so that its float32 computation is exact in every summation order, with or
without FMA contraction:

- inputs `x` in {1, 2}, every up weight 1, up biases in {8, .., 15}: every `z` is an integer in [8, 15 + 2 d_model];
- the activation is then the identity in float32: `gelu(z) = z (1 - erfc(z / sqrt 2) / 2)` and
  `z erfc(z / sqrt 2) / 2 < 2^-30` for `z >= 8`, far below half an ulp of `z`, so the correctly rounded value is `z`;
  the kernel computes `(z * 0.5) * (1 + erf(z * c))`, exact when its `erff` returns 1 there, as a correctly rounded
  `erff` does for arguments above 5.6 (a stated assumption: if the library's `erff` returns less than 1, the check
  fails closed);
- down weights in {-1, 1}, down biases in {-3, .., 3}: every partial sum is an integer of magnitude at most
  `3 + d_ff (15 + 2 d_model)`, below `2^24`, so every float32 addition is exact (checked per layer).

The expected output is then an exact integer (integer values below 2^53 in float64, exact in any order) and the kernel
must equal it bit for bit. A missing, duplicated or misplaced down slot moves an output by at least 8; a missing up
slot moves a hidden value by at least 1, and so every output of that hidden neuron by at least 1.
"""
from __future__ import annotations

import dataclasses

import numpy as np

EXACT_LIMIT = 2 ** 24


def substitute(layer, seed: int):
    """The layer with the same support and integer values, drawn from `seed`."""
    rng = np.random.default_rng(seed)
    return dataclasses.replace(
        layer,
        up_val=np.ones(layer.up_val.shape, dtype=np.float32),
        b_up=rng.integers(8, 16, size=layer.b_up.shape).astype(np.float32),
        down_val=rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=layer.down_val.shape),
        b_down=rng.integers(-3, 4, size=layer.b_down.shape).astype(np.float32))


def inputs(n: int, d_model: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(1, 3, size=(n, d_model)).astype(np.float32)


def worst_partial(layer) -> int:
    """An upper bound of every partial sum's magnitude, from the degrees (the exactness condition)."""
    up_deg = np.diff(layer.up_offsets).astype(np.int64)
    z_max = 15 + 2 * (int(up_deg.max()) if up_deg.size else 0)
    k = np.bincount(layer.down_idx.astype(np.int64), minlength=layer.d_model)
    return 3 + int(k.max() if k.size else 0) * z_max


def expected(layer, x: np.ndarray) -> np.ndarray:
    """The exact output, as float32 (exact: below 2^24). Computed with float64 matrix products over the layer's
    support (`rounding_bound.scatter`): every product and partial sum is an integer below 2^53 (the exactness
    condition bounds them by 2^24), so each float64 operation is exact in any order and the result is the int64 one."""
    from rounding_bound import scatter
    if worst_partial(layer) >= EXACT_LIMIT:
        raise ValueError("partial sums could exceed 2^24: the substituted computation is not exact")
    up, down = scatter(layer, layer.up_val, layer.down_val)
    z = x.astype(np.float64) @ up + layer.b_up.astype(np.float64)[None, :]
    if z.size and z.min() < 8:
        raise ValueError("a pre-activation below 8: the activation is not the identity")
    return (z @ down + layer.b_down.astype(np.float64)[None, :]).astype(np.float32)


def fault(layer, kind: str, seed: int):
    """Positive control: one slot, drawn from `seed`, zeroed in the substituted layer."""
    rng = np.random.default_rng(seed)
    if kind == "down":
        slot = int(rng.integers(layer.down_val.size))
        values = layer.down_val.copy()
        values[slot] = 0.0
        return dataclasses.replace(layer, down_val=values), slot
    # An up slot of a hidden neuron that has down slots, so that its loss reaches an output.
    owner = np.repeat(np.arange(layer.d_ff), np.diff(layer.up_offsets).astype(np.int64))
    reaching = np.flatnonzero(np.diff(layer.down_offsets)[owner] > 0)
    slot = int(reaching[rng.integers(reaching.size)])
    values = layer.up_val.copy()
    values[slot] = 0.0
    return dataclasses.replace(layer, up_val=values), slot

"""Bounds of the persistent index types of the CUDA layer arrays, checked before any narrowing.

This module is the adapter of the Nvidia guard onto the shared owner
`runtime/common/bounds/hffn_index_bounds/index_bounds.py`. The owner is not edited: it already carries `size_int32`,
`down_widened` and `not_array`. This file exposes `check_hidden_major` and `IndexBoundError`, as `hffn_cuda/runtime.py`
imports them, and does four things the owner cannot do on the torch side:

- it applies the rule ids and the decision order of the guard on torch arrays: sizes through the owner's `check_size`,
  then `not_tensor` / `not_1d` per array, then the dtype rules on the torch dtype (so a `torch.int64` message stays a
  `torch.int64` message), then the conversion, then the owner call;
- it converts only the four index and offset tensors (`.numpy()`, a view: no copy, no allocation of the size of a
  support). The two value arrays are not converted: the owner reads them only for `.size` and `.ndim`, so a stride-0
  view of that array's own `numel()` is passed instead; a `bfloat16`, `float16` or `requires_grad` value array, which
  `.numpy()` would refuse with a `TypeError`, is accepted, and the two count rules (`count_up_val`, `count_down_val`)
  still fire;
- it refuses a tensor that is not on the CPU with the adapter-only rule `not_cpu` (never added to the owner), instead of
  letting `.numpy()` raise a `TypeError`. No caller passes one: every caller builds its layers on CPU and moves them to
  the device afterwards;
- it finds the owner from `__file__`, so the entry points that insert `hffn_cuda` on `sys.path` by their own paths are
  not edited.

Each refusal raises `IndexBoundError` whose `rule` is one of the ids of the owner's table, plus `not_cpu` (adapter only).
The Nvidia path also refuses `size_int32` (unreachable for a real export, `d_model`, `d_ff` <= 4096).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy
import torch


def _owner():
    """The shared owner, found from this file's own path (no absolute path, no count of parent folders)."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "common" / "bounds"
        if (candidate / "hffn_index_bounds" / "index_bounds.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            from hffn_index_bounds import index_bounds
            return index_bounds
    raise ImportError("the owner runtime/common/bounds/hffn_index_bounds is not beside this module: the tree that "
                      "carries hffn_cuda must carry runtime/common/bounds as well")


OWNER = _owner()
IndexBoundError = OWNER.IndexBoundError          # re-exported: every `except` and every `.rule` reader keeps working

OFFSET_DTYPE = torch.int32                       # persistent offsets (kernel `const int*`)
INDEX_DTYPE = torch.int16                        # persistent indices (kernel `const short*`)
# The torch mirror of the owner's `INTEGER_DTYPES`: uint16, uint32 and uint64 are refused by both.
INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
NOT_CPU = "not_cpu"                              # adapter-only rule id, never added to the owner


def _fail(rule: str, message: str) -> None:
    raise IndexBoundError(rule, message)


def _vector(name: str, tensor) -> None:
    """The witness's own two rules, in its own order: a tensor, one-dimensional."""
    if not isinstance(tensor, torch.Tensor):
        _fail("not_tensor", f"{name} must be a tensor, got {type(tensor).__name__}")
    if tensor.dim() != 1:
        _fail("not_1d", f"{name} must be one-dimensional, got shape {tuple(tensor.shape)}")


def _exact(rule: str, name: str, tensor: torch.Tensor, dtype: torch.dtype) -> None:
    """A dtype the kernels read as given: refused on the torch dtype, before any conversion."""
    if tensor.dtype != dtype:
        _fail(rule, f"{name} must be {dtype} (the type the kernels read), got {tensor.dtype}")


def _integer(rule: str, name: str, tensor: torch.Tensor) -> None:
    """An array the caller widens: its dtype is one of ``INTEGER_DTYPES``."""
    if tensor.dtype not in INTEGER_DTYPES:
        _fail(rule, f"{name} must have an integer dtype, got {tensor.dtype}")


def _values(tensor: torch.Tensor) -> numpy.ndarray:
    """A stride-0 view of ``tensor.numel()`` entries: no copy, and never the tensor's own dtype (which may not convert).

    The owner reads a value array for ``.size`` and ``.ndim`` only (``_vector`` and the two count rules), so this view
    carries exactly the length the witness reads and allocates nothing of the size of a support.
    """
    return numpy.broadcast_to(numpy.empty((), dtype=numpy.uint8), (tensor.numel(),))


def _numpy(name: str, tensor: torch.Tensor) -> numpy.ndarray:
    """The tensor as a NumPy view (no copy). A device tensor is refused by a rule, not by a ``TypeError``."""
    if tensor.device.type != "cpu":
        _fail(NOT_CPU, f"{name} is on device {tensor.device}: this guard reads CPU tensors, and the caller moves its "
                       f"layers to the device after the guard")
    return tensor.numpy()


def check_hidden_major(d_model, d_ff, up_offsets, up_idx, up_val, down_offsets, down_idx, down_val) -> None:
    """Refuses (``IndexBoundError``) a hidden-major storage that ``from_hidden_major`` would not hold exactly.

    The decision order is the witness's: the two sizes (through the owner's ``check_size``: ``size_type``,
    ``size_negative``, ``size_int32``), then per array in the witness's order ``not_tensor`` and ``not_1d``, then the
    dtype rules on the torch dtype, then the four index and offset conversions, then the owner's check with
    ``down_widened=True`` (the Nvidia callers widen the down side). The two value arrays are never converted.
    """
    d_model, d_ff = OWNER.check_size("d_model", d_model), OWNER.check_size("d_ff", d_ff)
    for name, tensor in (("up_offsets", up_offsets), ("up_idx", up_idx), ("up_val", up_val),
                         ("down_offsets", down_offsets), ("down_idx", down_idx), ("down_val", down_val)):
        _vector(name, tensor)
    _exact("dtype_up_offsets", "up_offsets", up_offsets, OFFSET_DTYPE)
    _exact("dtype_up_idx", "up_idx", up_idx, INDEX_DTYPE)
    _integer("dtype_down_offsets", "down_offsets", down_offsets)
    _integer("dtype_down_idx", "down_idx", down_idx)
    OWNER.check_hidden_major(d_model, d_ff,
                             _numpy("up_offsets", up_offsets), _numpy("up_idx", up_idx), _values(up_val),
                             _numpy("down_offsets", down_offsets), _numpy("down_idx", down_idx), _values(down_val),
                             down_widened=True)

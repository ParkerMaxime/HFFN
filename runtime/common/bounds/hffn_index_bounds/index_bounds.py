"""Bounds of the persistent index types of the x86 layer arrays, checked before any narrowing.

The x86 kernels read offsets as ``const int*`` and indices as ``const short*``: an index is the mathematical one only in
``[0, 32767]`` and an offset only in ``[0, 2**31 - 1]``. Two constructors of the x86 inference leaves narrow a computed
value to those types without a check: the reverse schedule of ``hffn.compact.dual_route`` (``offsets`` int32 of terminal
value ``nnz_down``, ``hidden`` int16) and ``HFFNLayer.from_export`` of ``hffn_pythia_x86.runtime`` (``out_offsets`` int32,
``out_hidden`` int16). ``check_hidden_major`` accepts the canonical hidden-major storage of those constructors whose every
index and offset survives the types, and raises ``IndexBoundError`` otherwise. The caller runs it before its first cast.

NumPy only, no PyTorch: the x86 FFN inference runtime must import without it (``tests/test_no_torch.py``). A consumer that
holds torch CPU tensors passes ``tensor.numpy()``, a view that copies nothing.

It only reads: it never writes, copies, converts or keeps an input, and it allocates no array of the size of a support
(reductions to scalars, plus one boolean vector of ``d_ff`` entries per offsets array). Bounds are compared on Python
integers, never in a fixed-width array type. Order: declarations first (types, sizes, terminal bounds, O(1)), then the
offsets (O(d_ff)), then the index ranges (O(nnz)), so a declared size beyond a bound is refused before any scan.

The hidden bound is read on the values, not on ``d_ff``: a layer whose neurons above 32767 own no down slot narrows nothing
out of range and constructs as before.

Each refusal raises ``IndexBoundError`` whose ``rule`` is one of the ids below (``up`` and ``down`` name the side; the
checks run in the order of the table):

===========================  =====================================================================================
rule                         refuses when
===========================  =====================================================================================
size_type                    d_model or d_ff is not an integer (``operator.index``)
size_negative                d_model or d_ff is negative
size_int32                   d_model or d_ff does not fit the ``int`` of the kernel entries
not_array                    an array argument is not a numpy array
not_1d                       an array argument is not one-dimensional
dtype_up_offsets             up_offsets is not int32
dtype_up_idx                 up_idx is not int16
dtype_down_offsets           down_offsets has not the dtype of its side (int32, or any integer dtype if widened)
dtype_down_idx               down_idx has not the dtype of its side (int16, or any integer dtype if widened)
count_up_val                 up_val does not have one entry per up slot
count_down_val               down_val does not have one entry per down slot
terminal_up                  the up slot count does not fit an int32 terminal offset
terminal_down                the down slot count does not fit an int32 terminal offset
offsets_length_up            up_offsets does not have d_ff + 1 entries
offsets_length_down          down_offsets does not have d_ff + 1 entries
offsets_start_up             up_offsets does not start at 0
offsets_start_down           down_offsets does not start at 0
offsets_end_up               up_offsets does not end at the up slot count
offsets_end_down             down_offsets does not end at the down slot count
offsets_monotone_up          up_offsets decreases somewhere
offsets_monotone_down        down_offsets decreases somewhere
index_negative_up_idx        an up_idx entry is negative
index_negative_down_idx      a down_idx entry is negative
index_range_up_idx           an up_idx entry is not below d_model
index_range_down_idx         a down_idx entry is not below d_model
hidden_bound                 a down slot is owned by a hidden neuron above 32767 (the hidden index is int16)
===========================  =====================================================================================
"""
from __future__ import annotations

import operator

import numpy as np

INT16_MAX = int(np.iinfo(np.int16).max)   # 32767: largest index an int16 array holds
INT32_MAX = int(np.iinfo(np.int32).max)   # 2**31 - 1: largest offset an int32 array holds, largest kernel `int`
OFFSET_DTYPE = np.dtype(np.int32)         # persistent offsets (kernel `const int*`)
INDEX_DTYPE = np.dtype(np.int16)          # persistent indices (kernel `const short*`)
# The explicit set of integer dtypes of a widened down array: unsigned 16, 32 and 64 bit are refused, their comparison
# semantics differing between numpy and torch.
INTEGER_DTYPES = tuple(np.dtype(kind) for kind in (np.uint8, np.int8, np.int16, np.int32, np.int64))


class IndexBoundError(ValueError):
    """A layer storage that the persistent index types cannot hold exactly, refused before any cast.

    ``rule`` is the id of the check that refused it (see the table of the module docstring); ``str(error)`` is the
    message.
    """

    def __init__(self, rule: str, message: str) -> None:
        super().__init__(f"index_bounds: {message}")
        self.rule = rule


def _fail(rule: str, message: str) -> None:
    raise IndexBoundError(rule, message)


def check_size(name: str, value) -> int:
    """A declared dimension: an integer (``operator.index``), from 0 to the largest kernel ``int``."""
    try:
        size = operator.index(value)
    except TypeError:
        _fail("size_type", f"{name} must be an integer, got {type(value).__name__}")
    if size < 0:
        _fail("size_negative", f"{name} must be >= 0, got {size}")
    if size > INT32_MAX:
        _fail("size_int32", f"{name} {size} does not fit the int of the kernel entries (max {INT32_MAX})")
    return size


def check_terminal(side: str, terminal: int) -> None:
    """A terminal offset (a slot count) that an int32 offset holds: 0 <= terminal <= 2**31 - 1."""
    if not 0 <= terminal <= INT32_MAX:
        _fail(f"terminal_{side}", f"{side} terminal offset {terminal} does not fit int32 (max {INT32_MAX})")


def _vector(name: str, array) -> None:
    if not isinstance(array, np.ndarray):
        _fail("not_array", f"{name} must be a numpy array, got {type(array).__name__}")
    if array.ndim != 1:
        _fail("not_1d", f"{name} must be one-dimensional, got shape {array.shape}")


def _dtype(rule: str, name: str, array: np.ndarray, exact: np.dtype, widened: bool) -> None:
    """``exact`` for an array the kernel reads as given; any dtype of ``INTEGER_DTYPES`` for one the caller widens."""
    if widened:
        if array.dtype not in INTEGER_DTYPES:
            _fail(rule, f"{name} must have an integer dtype, got {array.dtype}")
    elif array.dtype != exact:
        _fail(rule, f"{name} must be {exact} (the type the kernels read), got {array.dtype}")


def _offsets(side: str, name: str, offsets: np.ndarray, rows: int, slots: int) -> None:
    """``offsets`` of ``rows`` rows over ``slots`` slots: ``rows + 1`` entries, from 0 to ``slots``, non-decreasing."""
    if offsets.size != rows + 1:
        _fail(f"offsets_length_{side}", f"{name} must have {rows + 1} entries, got {offsets.size}")
    first, last = int(offsets[0]), int(offsets[-1])
    if first != 0:
        _fail(f"offsets_start_{side}", f"{name} must start at 0, got {first}")
    if last != slots:
        _fail(f"offsets_end_{side}", f"{name} must end at the slot count {slots}, got {last}")
    # Adjacent comparison, no subtraction: no difference is formed in the offsets' own (possibly narrow) type.
    if rows and bool((offsets[1:] < offsets[:-1]).any()):
        _fail(f"offsets_monotone_{side}", f"{name} must be non-decreasing")


def _index_range(side: str, name: str, index: np.ndarray, bound: int) -> None:
    """Every entry of ``index`` in ``[0, bound)``; ``side`` is 'up' or 'down' (``index_range_up_idx``, ...)."""
    if index.size == 0:
        return
    low, high = int(index.min()), int(index.max())
    if low < 0:
        _fail(f"index_negative_{side}_idx", f"{name} has a negative entry ({low})")
    if high >= bound:
        _fail(f"index_range_{side}_idx", f"{name} has an entry {high} outside [0, {bound})")


def check_hidden_major(d_model, d_ff, up_offsets, up_idx, up_val, down_offsets, down_idx, down_val,
                       *, down_widened: bool = False) -> None:
    """Refuses (``IndexBoundError``) a hidden-major storage that the x86 constructors would not hold exactly.

    Up side, read as given by the kernels: ``up_offsets`` int32 ``[d_ff + 1]`` from 0 to ``nnz_up``, non-decreasing;
    ``up_idx`` int16 ``[nnz_up]`` in ``[0, d_model)``; ``up_val`` one-dimensional ``[nnz_up]``. Down side: the same
    types when the kernels read the arrays as given (``down_widened=False``, ``hffn.compact.CompactKernel``, whose
    ``baseline`` route reads the hidden-major down arrays), or any integer dtype of ``INTEGER_DTYPES`` when the caller
    widens them first (``down_widened=True``, ``HFFNLayer.from_export``, which calls ``.long()``); ``[d_ff + 1]`` offsets
    from 0 to ``nnz_down``, non-decreasing, and ``[nnz_down]`` indices in ``[0, d_model)``. Both slot counts fit an int32
    terminal offset, and no down slot is owned by a hidden neuron above 32767 (the hidden index of the reverse schedule
    is int16). Value dtypes and the biases are not read (outside the index spaces).
    """
    d_model, d_ff = check_size("d_model", d_model), check_size("d_ff", d_ff)
    for name, array in (("up_offsets", up_offsets), ("up_idx", up_idx), ("up_val", up_val),
                        ("down_offsets", down_offsets), ("down_idx", down_idx), ("down_val", down_val)):
        _vector(name, array)
    _dtype("dtype_up_offsets", "up_offsets", up_offsets, OFFSET_DTYPE, False)
    _dtype("dtype_up_idx", "up_idx", up_idx, INDEX_DTYPE, False)
    _dtype("dtype_down_offsets", "down_offsets", down_offsets, OFFSET_DTYPE, down_widened)
    _dtype("dtype_down_idx", "down_idx", down_idx, INDEX_DTYPE, down_widened)
    nnz_up, nnz_down = up_idx.size, down_idx.size
    if up_val.size != nnz_up:
        _fail("count_up_val", f"up_val has {up_val.size} slots, up_idx {nnz_up}")
    if down_val.size != nnz_down:
        _fail("count_down_val", f"down_val has {down_val.size} slots, down_idx {nnz_down}")
    check_terminal("up", nnz_up)
    check_terminal("down", nnz_down)      # the terminal value of the reverse schedule's offsets (int32)
    _offsets("up", "up_offsets", up_offsets, d_ff, nnz_up)
    _offsets("down", "down_offsets", down_offsets, d_ff, nnz_down)
    _index_range("up", "up_idx", up_idx, d_model)
    _index_range("down", "down_idx", down_idx, d_model)
    first_wide = INT16_MAX + 1             # first hidden neuron an int16 cannot hold
    if d_ff > first_wide and int(down_offsets[first_wide]) != nnz_down:
        _fail("hidden_bound", f"a down slot is owned by a hidden neuron >= {first_wide}, which the int16 hidden index "
              f"(max {INT16_MAX}) cannot hold")

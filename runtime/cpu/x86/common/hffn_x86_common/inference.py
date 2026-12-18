"""Build and ctypes entries of the shared x86 inference kernels.

- kernel: ``runtime/cpu/x86/common/kernels/hffn_compact_g4_inference.cpp``, read where it is;
- training N = 1 sidecar: ``hffn_compact_g4_inference_n1.cpp``; it includes the shared kernel source and exports only
  the materializing entry;
- libraries: ``runtime/cpu/x86/common/build/``, one file per source and flag set (tag of the content).

One flag set for every kernel built from this package. A leaf that builds another source passes its own build
directory to ``build``.
"""
from __future__ import annotations

import ctypes
import hashlib
import _imp
import importlib.util as _importlib_util
import os
import subprocess
import sys as _sys
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = next(p for p in HERE.parents if (p / "runtime" / "common" / "pythia" / "hffn_pythia").is_dir())
COMMON = ROOT / "runtime/cpu/x86/common"
BUILD = COMMON / "build"

INFERENCE = COMMON / "kernels/hffn_compact_g4_inference.cpp"
INFERENCE_N1 = COMMON / "kernels/hffn_compact_g4_inference_n1.cpp"

# The owner's backward-route bundle, exported once here and read by both training consumers (ffn/training
# build.py and llm/training build_entry.py). FLAGS is built from ISA_FLAGS with the same content and order as
# before, so the ffn/training command text is unchanged character for character.
ISA_FLAGS = ["-mavx2", "-mfma"]
DOWN_TOKEN_CONTIGUOUS = "-DHFFN_G4_DOWN_TOKEN_CONTIGUOUS"
FLAGS = ["-O3", "-ffast-math", "-mno-recip", *ISA_FLAGS, "-std=c++17", "-fPIC", "-shared", "-pthread"]
N1_FLAGS = ["-fvisibility=hidden", "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _recipe():
    key = "hffn_cpu_plain_dylib"
    _imp.acquire_lock()
    try:
        if key not in _sys.modules:
            spec = _importlib_util.spec_from_file_location(key, ROOT / "runtime/cpu/common/recipe/plain_dylib.py")
            module = _importlib_util.module_from_spec(spec)
            _sys.modules[key] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                del _sys.modules[key]
                raise
        return _sys.modules[key]
    finally:
        _imp.release_lock()


def build(source: Path, build_dir: Path, extra_flags: tuple[str, ...] = (), dependencies: tuple[Path, ...] = ()) -> Path:
    return _recipe().build(source, build_dir, "g++", FLAGS, "so", extra_flags, dependencies)


def inference_lib() -> Path:
    return build(INFERENCE, BUILD)


def inference_n1_lib() -> Path:
    return build(INFERENCE_N1, BUILD, tuple(N1_FLAGS), (INFERENCE,))


def sources() -> dict[str, str]:
    return {str(path.relative_to(ROOT)): sha256(path) for path in (INFERENCE, INFERENCE_N1)}


_P, _I, _F, _L = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int64


def _bind(lib: ctypes.CDLL, name: str, argtypes: list) -> ctypes._CFuncPtr:
    function = getattr(lib, name)
    function.argtypes, function.restype = argtypes, None
    return function


class InferenceKernel:
    """The slots entry of the dual route of the shared x86 inference kernel."""

    def __init__(self, path: Path, n1_path: Path | None = None):
        self._lib = ctypes.CDLL(str(path))
        self.forward_dual_slots_nt = _bind(self._lib, "hffn_compact_forward_dual_slots_nt_f32", [_I] + [_P] * 12 + [_I] * 3 + [_P] * 6)
        self._n1_lib = None
        if n1_path is not None:
            self._n1_lib = ctypes.CDLL(str(n1_path))
            self.forward_dual_slots_n1_nt = _bind(self._n1_lib, "hffn_compact_forward_dual_slots_n1_nt_f32", [_I] + [_P] * 12 + [_I] * 3 + [_P] * 6)


class TrainingInferenceForward:
    """Route the N = 1 training call to its dedicated sibling inference entry."""

    def __init__(self, kernel: InferenceKernel):
        self._kernel = kernel

    def forward_dual_slots_nt(self, threads, x_nt, hidden_groups, b_up, up_offsets, up_idx, up_val, b_down,
                              down_output_offsets, down_hidden, down_val, down_slots, output_groups, n, h, f,
                              x_t, y_nt, y_t, z, activation, timing):
        forward = self._kernel.forward_dual_slots_n1_nt if n == 1 else self._kernel.forward_dual_slots_nt
        forward(threads, x_nt, hidden_groups, b_up, up_offsets, up_idx, up_val, b_down,
                down_output_offsets, down_hidden, down_val, down_slots, output_groups, n, h, f,
                x_t, y_nt, y_t, z, activation, timing)

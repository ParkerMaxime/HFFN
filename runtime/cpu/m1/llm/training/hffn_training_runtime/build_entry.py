"""Build constants of the M1 leaf, read by the shared ``compact_torch_extension`` (macOS arm64, clang++).

Both build branches take the down-route bundle of the M1 training kernel from ``hffn_m1_common.training``, so this leaf
compiles the shared training kernel with the macros the FFN training leaf's kernel build carries. ``NAME`` is the
leaf's own.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "runtime" / "common" / "pythia" / "hffn_pythia").is_dir())
_M1_COMMON = _ROOT / "runtime/cpu/m1/common"
if str(_M1_COMMON) not in sys.path:
    sys.path.insert(0, str(_M1_COMMON))
from hffn_m1_common.training import BASE_EXTRA_CFLAGS, BASE_FLAGS, DOWN_BUNDLE  # noqa: E402

NAME = "hffn_compact_g4_dualroute_cpu_v1"
COMPILER = "clang++"
FLAGS = [*BASE_FLAGS, *DOWN_BUNDLE]
LINK_ARGUMENTS = ["-ltorch", "-ltorch_cpu", "-lc10", "-undefined", "dynamic_lookup"]
# First attempt through torch.utils.cpp_extension.load (kept); without Ninja the command above is used.
# (outcome B, kernel_identical=false): the load recipe does not build the same machine code as the
# command branch. The 21 kernel bodies are equal, but two kernel cold parts (validate .cold.2, adamw_f32 .cold.1) and 14
# pybind11/libc++ binding symbols differ; cause not isolated. Both branches are kept; Ninja is absent from ML, so the command
# branch is the one that runs.
TORCH_LOAD = {"extra_cflags": [*BASE_EXTRA_CFLAGS, *DOWN_BUNDLE], "extra_ldflags": ["-pthread"]}

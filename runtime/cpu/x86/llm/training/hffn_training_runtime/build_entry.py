"""Build constants of the x86 leaf, read by the shared ``compact_torch_extension`` (Linux x86_64, g++)."""
import sys as _sys
from pathlib import Path as _Path

# The owner's backward-route bundle lives once in hffn_x86_common; this file imports it (never a copied literal).
# compact_torch_extension imports this module at import time, possibly before forward_entry.py has put the common
# package on sys.path, so the path is set here as well.
_COMMON = next(p for p in _Path(__file__).resolve().parents if (p / "runtime" / "common" / "pythia" / "hffn_pythia").is_dir()) / "runtime/cpu/x86/common"
if str(_COMMON) not in _sys.path:
    _sys.path.insert(0, str(_COMMON))

from hffn_x86_common.inference import DOWN_TOKEN_CONTIGUOUS, ISA_FLAGS  # noqa: E402

NAME = "hffn_compact_g4_training_x86"
COMPILER = "g++"
# -mno-recip: with -ffast-math GCC computes a vectorised sqrtf by a reciprocal square root, which returns NaN for a
# denormal input when the process does not flush denormals (a Python process does not): the AdamW update of an entry
# whose second moment is denormal then becomes NaN.
# The owner's route bundle (ISA flags + down macro) is spliced in before the loader flags; there is ONE -std
# (-std=c++20, required by the headers of PyTorch 2.14), and it is not the last flag.
FLAGS = ["-O3", "-ffast-math", "-mno-recip", *ISA_FLAGS, DOWN_TOKEN_CONTIGUOUS, "-std=c++20", "-fPIC", "-shared", "-pthread"]
LINK_ARGUMENTS = ["-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_python"]
TORCH_LOAD = None  # no first attempt through torch.utils.cpp_extension.load on x86

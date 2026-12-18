"""HFFN CPU inference runtime for Pythia on x86_64."""
import sys
from pathlib import Path

# The shared Pythia package lives in the `common/pythia` of the first level above this leaf that has one.
_shared = next(p / "common" / "pythia" for p in Path(__file__).resolve().parents if (p / "common" / "pythia" / "hffn_pythia").is_dir())
if str(_shared) not in sys.path:
    sys.path.insert(0, str(_shared))
# The shared index-bound guard (`hffn_index_bounds`, numpy only) lives in the `common/bounds` of the first level above this leaf that has it.
_bounds = next(p / "common" / "bounds" for p in Path(__file__).resolve().parents if (p / "common" / "bounds" / "hffn_index_bounds").is_dir())
if str(_bounds) not in sys.path:
    sys.path.insert(0, str(_bounds))

from .model import load_pythia  # noqa: E402

__all__ = ["load_pythia"]

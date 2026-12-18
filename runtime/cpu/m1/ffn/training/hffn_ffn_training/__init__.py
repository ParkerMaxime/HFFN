"""One FFN training step on the M1 CPU: the forward is the dual entry of the compact G4 inference kernel of
``runtime/cpu/m1/ffn/inference`` with ``z`` stored; backward and AdamW are those of the G4 training kernel of
``runtime/cpu/common/llm/training``, unchanged."""
import sys
from pathlib import Path

# The Pythia modules (the reverse-route constructor, the compact layer) exist once, at the shared level: first ancestor that has common/pythia/hffn_pythia.
_PYTHIA = next(p / "common/pythia" for p in Path(__file__).resolve().parents if (p / "common/pythia/hffn_pythia").is_dir())
if str(_PYTHIA) not in sys.path:
    sys.path.insert(0, str(_PYTHIA))

# layer.py and step.py exist once for x86 and M1, at the shared level: they join this package by its path.
__path__.append(str(next(p for p in Path(__file__).resolve().parents if (p / "runtime" / "common" / "pythia" / "hffn_pythia").is_dir())
                    / "runtime/cpu/common/ffn/training/hffn_ffn_training"))

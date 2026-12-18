"""The down-route build bundle of the M1 training kernel, defined once.

The bundle is two preprocessor macros of the shared training kernel
``runtime/cpu/common/llm/training/native/hffn_compact_g4_training.cpp``:

- ``HFFN_G4_DOWN_TOKEN_CONTIGUOUS``: the token-contiguous down gradient of the backward;
- ``HFFN_G4_DOWN_BLOCK8``: the block of eight slots of the down gradient.

The M1 ffn/training leaf builds that kernel with the two macros (``hffn_ffn_training/build.py``, ``FLAGS``); this
module gives them one definition, so the llm/training leaf builds the same kernel with the same bundle.

The up macro (``HFFN_G4_UP_TOKEN_CONTIGUOUS``) is not part of the bundle: the up side belongs to the ffn/training leaf.
"""
from __future__ import annotations

# The two macros, in the order the FFN training leaf's FLAGS carry them.
DOWN_BUNDLE = ["-DHFFN_G4_DOWN_TOKEN_CONTIGUOUS", "-DHFFN_G4_DOWN_BLOCK8"]

# The up flag of the ffn/training leaf, never passed by the llm/training leaf.
UP_TOKEN_CONTIGUOUS = "-DHFFN_G4_UP_TOKEN_CONTIGUOUS"

# The base flags of both M1 training builds, before the bundle.
BASE_FLAGS = ["-O3", "-ffast-math", "-std=c++17", "-fPIC", "-dynamiclib", "-pthread"]

# The torch.utils.cpp_extension branch of the llm/training leaf (``TORCH_LOAD["extra_cflags"]``), before the bundle.
BASE_EXTRA_CFLAGS = ["-O3", "-ffast-math", "-std=c++17", "-pthread"]

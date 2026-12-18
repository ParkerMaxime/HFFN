# `cpu/m1/common`: the M1 CPU common level

`hffn_m1_common/training.py` holds, once, the build bundle of the M1 training kernel: the two down-route macros
`-DHFFN_G4_DOWN_TOKEN_CONTIGUOUS` and `-DHFFN_G4_DOWN_BLOCK8`, the up macro `-DHFFN_G4_UP_TOKEN_CONTIGUOUS` that only the
FFN training leaf passes, and the two base flag lists (the plain dynamic-library build and the
`torch.utils.cpp_extension` build). The M1 FFN training leaf (`cpu/m1/ffn/training/hffn_ffn_training/build.py`) and the M1
LLM training leaf (`cpu/m1/llm/training/hffn_training_runtime/build_entry.py`) both read it, so that the flag set has one
definition. It is pure Python (standard library); the kernel it names is `cpu/common/llm/training/native/hffn_compact_g4_training.cpp`.

The leaves find this level as `runtime/cpu/m1/common` above them: use and copy the `runtime/` tree.

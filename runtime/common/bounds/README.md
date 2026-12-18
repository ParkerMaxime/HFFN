# `common/bounds`: bounds of the persistent index types

`hffn_index_bounds/index_bounds.py` is the one guard that checks, before any narrowing, that the hidden-major storage of a
layer fits the types the kernels read: offsets as `const int*` (`[0, 2**31 - 1]`) and indices as `const short*`
(`[0, 32767]`). `check_hidden_major` accepts a canonical storage whose every index and offset survives the types and raises
`IndexBoundError` (with a rule id) otherwise; the rule table is in the module docstring. NumPy only, no PyTorch: the x86 FFN
inference runtime imports it without PyTorch (`cpu/x86/ffn/inference/tests/test_no_torch.py`).

Consumers: the x86 FFN inference leaf (`hffn/compact.py`), the x86 LLM inference leaf (`hffn_pythia_x86/runtime.py`) and,
through the adapter `gpu/nvidia/common/kernels/hffn_cuda/index_bounds.py` (which keeps the guard's rule ids on torch arrays
and refuses a non-CPU tensor with the adapter-only rule `not_cpu`), the Nvidia leaves. Each finds this level as the first
ancestor that holds `common/bounds`.

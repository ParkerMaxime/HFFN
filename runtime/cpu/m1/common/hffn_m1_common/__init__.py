"""M1-level common package of the HFFN runtime.

It holds the build bundle of the M1 training kernel once, for both M1 training leaves: the ffn/training leaf's
``build.py`` and the llm/training leaf's ``build_entry.py`` read it, so the flag set has one source and one definition.
"""

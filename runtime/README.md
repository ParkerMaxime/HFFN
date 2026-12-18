# HFFN runtime

Hidden-FFN (HFFN) stores, executes, trains and updates fixed-support sparse feed-forward networks (FFN) **by hidden
neuron**. For `z = W_up x + b_up`, `h = activation(z)`, `y = W_down h + b_down`, hidden neuron `r` owns its active incoming
connections `(up_idx[r], up_val[r])`, its bias `b_up[r]` and its active outgoing connections `(down_idx[r],
down_val[r])`. The sum of all hidden contributions is the original sparse FFN, up to precision and reduction order: HFFN
changes the layout and the scheduling of the same computation, it approximates neither the activation nor the support.

> Compact when a quantity is bounded by the support (active weight values, indices and offsets, gradients of active
> weights, their AdamW states); dense when it is bounded by the activation space (`x`, `z`, `h`, `y`, their gradients and
> the reduction buffers).

No dense `W_up` or `W_down`, no dense gradient or AdamW moment and no mask exists in an HFFN path; a dense matrix appears
only in the dense control of a check and in the float64 oracle. One call processes the whole block of `N` tokens.

This folder is **one tree, to be used and copied as one tree**: the leaves find the shared levels above them (as the first
ancestor folder that holds them), so they work wherever `runtime/` is placed, with no path to set. It is the third
published version (v3), which replaces v2: a unified runtime of sixteen leaves, measured against its predecessor (A, v2) and
against dense in the same processes, with its limits written down (see *Degree of optimisation*). Results:
[`RESULTS.md`](RESULTS.md) for the protocol, the runs and the limits that apply to every leaf, and the `RESULTS.md` of each
leaf for its tables.

## What is here

A leaf is `<hardware>/<ffn|llm>/<inference|training>`: `ffn` is an isolated FFN, `llm` is a model with attention around
the FFN (Pythia, GPT-NeoX). Only the FFN is executed by HFFN; embeddings, attention, norms, residuals, the head, the KV
cache and the optimiser of the non-FFN weights are the dense PyTorch of the model, on every hardware.

| Leaf | Folder | What it runs |
|---|---|---|
| x86 CPU, FFN inference | [`cpu/x86/ffn/inference`](cpu/x86/ffn/inference/README.md) | the AVX2/FMA kernel (T threads) on an isolated FFN, with its deterministic test layers |
| x86 CPU, FFN training | [`cpu/x86/ffn/training`](cpu/x86/ffn/training/README.md) | one FFN training step (forward with `z` stored, backward, AdamW) |
| x86 CPU, LLM inference | [`cpu/x86/llm/inference`](cpu/x86/llm/inference/README.md) | Pythia 70M, 160M and 410M, FFNs on the x86 kernel inside PyTorch |
| x86 CPU, LLM training | [`cpu/x86/llm/training`](cpu/x86/llm/training/README.md) | Pythia with compact G4 FFN modules (parameters, gradients, AdamW state) |
| M1 CPU, FFN inference | [`cpu/m1/ffn/inference`](cpu/m1/ffn/inference/README.md) | the compact G4 kernel (four fixed groups of hidden neurons, exact offsets) on an isolated FFN, with its dense control |
| M1 CPU, LLM inference | [`cpu/m1/llm/inference/compact`](cpu/m1/llm/inference/compact/README.md) | Pythia on the compact G4 kernel of the M1 CPU FFN inference leaf: loader, model, parity checks |
| M1 CPU, FFN training | [`cpu/m1/ffn/training`](cpu/m1/ffn/training/README.md) | one FFN training step on the compact G4 kernel |
| M1 CPU, LLM training | [`cpu/m1/llm/training`](cpu/m1/llm/training/README.md) | Pythia with compact G4 FFN modules |
| M1 GPU, FFN inference | [`gpu/m1/ffn/inference`](gpu/m1/ffn/inference/README.md) | an exported FFN on the Metal FFN kernel |
| M1 GPU, FFN training | [`gpu/m1/ffn/training`](gpu/m1/ffn/training/README.md) | one FFN training step in one native Metal context (forward with `z` stored, backward, AdamW); the owner of the M1 GPU backward and update |
| M1 GPU, LLM inference | [`gpu/m1/llm/inference/pythia_torch_attention`](gpu/m1/llm/inference/pythia_torch_attention/README.md) | Pythia with the FFNs on Metal, the rest on PyTorch/MPS |
| M1 GPU, LLM training | [`gpu/m1/llm/training`](gpu/m1/llm/training/README.md) | Pythia training with the FFNs as compact Metal modules; backward and update through the native context of the FFN training leaf |
| Nvidia GPU, FFN inference | [`gpu/nvidia/ffn/inference`](gpu/nvidia/ffn/inference/README.md) | the CUDA kernels on an isolated FFN |
| Nvidia GPU, FFN training | [`gpu/nvidia/ffn/training`](gpu/nvidia/ffn/training/README.md) | one FFN training step on CUDA |
| Nvidia GPU, LLM inference | [`gpu/nvidia/llm/inference`](gpu/nvidia/llm/inference/README.md) | Pythia, FFNs on the CUDA kernels inside PyTorch |
| Nvidia GPU, LLM training | [`gpu/nvidia/llm/training`](gpu/nvidia/llm/training/README.md) | Pythia training with the FFNs on the shared CUDA kernels; backward and update from the Nvidia FFN training leaf |

Shared levels, each at the highest level it covers (a leaf never carries its own copy):

| Level | Folder | Holds |
|---|---|---|
| Index bounds | [`common/bounds`](common/bounds/README.md) | the guard of the persistent index and offset types of the kernels, shared by the x86 and Nvidia leaves |
| FFN, all hardware | [`common/ffn`](common/ffn/README.md) | deterministic generator and fingerprints of the test layers, float64 oracle, dense PyTorch reference |
| Pythia, all hardware | [`common/pythia`](common/pythia/README.md) | export reader, two-arm loader, end-to-end token check, training gates, prompt-token generator, source verification |
| CPU FFN training | [`cpu/common/ffn/training`](cpu/common/ffn/training/README.md) | the training step, module, checkpoint API and the check batch of the M1 and x86 FFN training leaves |
| CPU LLM training | [`cpu/common/llm/training`](cpu/common/llm/training/README.md) | the G4 training kernel and its binding, the compact runtime and the gates of the M1 and x86 LLM training leaves |
| M1 CPU | [`cpu/m1/common`](cpu/m1/common/README.md) | the build bundle of the M1 training kernel, read by the M1 FFN and LLM training leaves |
| CPU build recipes | [`cpu/common/recipe`](cpu/common/recipe/README.md) | the two build calls of the CPU leaves (compact extension, plain dynamic library) |
| x86 CPU | [`cpu/x86/common`](cpu/x86/common/README.md) | the x86 inference kernel, shared by its four leaves, and its Python build and binding |
| Nvidia GPU | [`gpu/nvidia/common/kernels`](gpu/nvidia/common/kernels/README.md) | the CUDA kernels and runtime, shared by the four Nvidia leaves |
| M1 GPU, primitives | `gpu/m1/common/hffn_m1` | the Metal sources and Python emitters shared by the M1 GPU leaves (activation, AdamW, backward plan and sums, fused edges); no README of its own |
| M1 GPU | [`gpu/m1/llm/inference/native_transformer`](gpu/m1/llm/inference/native_transformer/README.md) | the Metal FFN runtime, used by the M1 GPU leaves |

Training leaves take the FFN forward from the kernel of their sibling inference leaf and, for an LLM training leaf, the backward and the AdamW update from the FFN training leaf of its hardware (the M1 GPU LLM training leaf reaches the native context of `gpu/m1/ffn/training` through an adapter); no leaf carries a second copy of a mechanism.

## Requirements

- Python 3.10 or later with PyTorch, `numpy`, `transformers` and `safetensors` (the versions of the Mac checks of the candidate were
  PyTorch 2.10.0, transformers 5.9.0, numpy 2.4.3, safetensors 0.7.0). Each leaf with extra requirements has a
  `requirements.txt`. The M1 GPU LLM training leaf binds the native context of the FFN training leaf to PyTorch tensors
  and needs PyTorch 2.10.0 exactly.
- CPU leaves: a C++ compiler (`clang++` on macOS arm64; `g++` 9 or later, 13 or later for the x86 LLM training leaf, on
  Linux x86_64 with AVX2 and FMA). Kernels are built on first use into a `build/` folder of the leaf.
- Nvidia leaves: CUDA 12, a PyTorch build with CUDA and CuPy for CUDA 12 (kernels are compiled at run time by NVRTC); the
  checks and the measurements of the candidate used PyTorch 2.8.0 built for CUDA 12.9 (the dense float32 control of the Nvidia
  LLM training leaf leaves its parity bound under PyTorch 2.14.1).
- M1 GPU leaves: an Apple GPU with PyTorch MPS. Never set `PYTORCH_ENABLE_MPS_FALLBACK`: the scripts refuse it.
- `HFFN_PYTHON` names the interpreter the shell scripts use (default `python` of the `PATH`).

## Assets: nothing is distributed

No checkpoint, export or dataset is part of this tree. A check that needs a real model reads it from the folder named by
the environment variable `HFFN_ASSETS` (no default; the scripts stop when it is not set):

```text
$HFFN_ASSETS/pythia/models/base/<model>/                                     base checkpoint (pythia70m, pythia160m, pythia410m)
$HFFN_ASSETS/pythia/exports/<model>_sparse<P>_ffn_only/export/layer<k>/hffn_training_compact_g4_v2.pt
$HFFN_ASSETS/pythia/exports/<model>_sparse<P>_ffn_only/export/manifest_compact_g4_v2.json   read by the CPU FFN training check
$HFFN_ASSETS/homogeneous/models/<cell>/export/hidden_ffn_format.pt          isolated-FFN exports (cells such as 512_2048_d020)
                                                                             (also `export/sparse_dense.pt`; read by the M1 CPU FFN inference check)
```

`<P>` is the density in percent (10, 20, 30, 50, 70, 80). **Naming:** in these folder names `sparse20` means a density of
20 % (20 % of the weights are kept), not 20 % of zeros; the published tables write `d20`. The pruned models are WANDA
supports (irregular degree per hidden neuron, exact offsets); the `homogeneous/models` cells are synthetic
teacher-student FFNs on random supports of the stated density (also irregular, despite the historical folder name).

Tests of the leaves that can run without an asset build their layers from the deterministic generator of `common/ffn`
(fixed seed, fingerprints pinned in `common/ffn/reference/fingerprints.json`).

**The prompt tokens are generated, not distributed.** `common/pythia/hffn_pythia/wikitext2_test_tokens.json` derives
from the WikiText-2 raw v1 test split (CC BY-SA). Generate it once, from the base checkpoint's tokenizer and the Arrow file
of the test split:

```bash
python -B common/pythia/tools/make_prompt_tokens.py $HFFN_ASSETS/pythia/models/base/pythia70m <wikitext-test.arrow>
```

It writes the file in place and the checks compare its SHA-256 with the pinned
`a6ea1a41a54531b5b6120f8eaebf24ad7275083e2f7c11ac5f50be7b7f955178`. A `.gitignore` keeps it out of version control.

## Verification state of this tree

This tree is the frozen candidate of v3 (the five hardware trees frozen in the candidates `candidate_v3`, `_r1`, `_r2`, `_r3_m1` and `_r4`) cleaned for publication: path resolution, comments, capsule and ablation tags, removed switches and dead code changed; the kernel sources are the measured ones (the `sources/` manifests of the x86 and Nvidia LLM leaves and `common/pythia/hffn_pythia/verify_sources.py` check this). The full every-export checks and gates of the candidate (2026-12-16) are its prerequisites, bound to the trees by their frozen digest, and are not repeated here. The tree is copied alone to an empty folder, outside any repository, and on each hardware the native build and, per leaf, the checks of the table below were run there (2026-12-18; the M1 leaves on the Mac, the x86 and Nvidia leaves on the tower), among them the targeted parity of the leaves whose executed code the cleaning touched (the build-path discovery of the M1 and x86 training leaves, the guard of the x86 FFN inference check, the source manifests of the x86 and Nvidia LLM leaves). These checks time nothing; no figure of this file is a performance number. **Two of the fifteen rows are not passes of the full check of their leaf** and say so: M1 CPU LLM inference (exit 1, only on the final count of exports, one export being given) and Nvidia LLM training (the update-gate test only). The M1 CPU FFN inference leaf received its own check, `check.sh`, on 2026-12-18 (a port of the gate that qualified the leaf, with its entry, exports, `N` set, bound and control rule; it was run on the copy after the other rows, on the 19 exports). Every other row ran the command named and exited 0.

| Leaf | Check run on the copy | Result |
|---|---|---|
| M1 CPU FFN inference | `check.sh` (the 19 homogeneous exports of `$HFFN_ASSETS/homogeneous/models`, build included), after a `check.sh smoke` | Exit 0 both. Full: 19 of 19 exports, 95 of 95 rows (`N` = 1, 4, 8, 128, 130; the stores entry at `N` = 8, the dual entry elsewhere, as the kernel's own counters read), 0 failed, 19 of 19 positive controls detected (smallest margin 510 times the bound), coverage complete, `check: PASSED`; largest `gap_rel` 2.5e-06 against the bound 1e-4 (dense float32 control: 1.9e-06), the two calls of every row bitwise equal. Smoke: 3 exports, 12 rows, 3 controls, exit 0. sha256 of `check_exports.py`: `9a175ca75e5ebc488d0d45f44b1cada31966d6adca4ff280fe70441706e34647`. Measured on the copy, one Mac, 2026-12-18. |
| M1 CPU FFN training | `check.sh smoke` | Exit 0 on the second run: gates 2, 2 API and 3 passed on `synth/homog_256_1024`, `synth/homog_512_2048`, `synth/irreg_512_2048`, `pythia70m/d10` and `pythia410m/d80`, batch coverage 5/5. The first run (same command) stopped with exit 1 at its final recheck (`AssertionError: source/asset/artifact drift`); it coincided with the generated file `wikitext2_test_tokens.json` being copied into the tree for the tests, which the source inventory of the check covers (the cause is reported by the run that executed it; the logs do not record the copy), and it is not read as a pass. |
| M1 CPU LLM inference | `check.sh <base checkpoints dir> <exports dir>` on one export (`pythia70m_sparse10_ffn_only`) | **Exit 1, not a pass of the full check.** On the one export given: 6 of 6 layers `PASSED` (deterministic, max\|y-float64\| 1.33e-05 against 1.71e-05 for dense float32), 0 unexplained HFFN tokens `PASSED`, negative control detected. The script then ends with `check: expected 18 sparse exports, found 1` and `check: FAILED`: that last line, the count of exports, is the only cause of the exit 1 (the check expects the 18 exports of the project and was given one). The every-export check is the candidate's prerequisite and was not repeated. A first run, before the prompt-token file had been generated, stopped on its absence and is not read. |
| M1 CPU LLM training | `check.sh <base checkpoints dir> <exports dir> <export name>` | Exit 0 on the second run: model gate `PASSED` (worst hffn/dense32 gradient ratio ffn 0.59, non-ffn 0.39, limit 10; worst hffn loss 1.1e-05, limit 1e-04), update gate `PASSED`, `check: PASSED`. A first run, given a wrong path to the base checkpoints, stopped on the loader (`Pythia loader requires ...`) and is not read. |
| M1 GPU FFN inference | `python -B smoke_homogeneous_ffn.py --synthetic 128 512 256`, then `--model 256_1024 --n 1 4 128` | Exit 0 both: `passed: true`, repeat bitwise true and workspace growth 0 at `N` = 1, 4 and 128 (largest max abs error 6.2e-08 on the synthetic layer, 5.3e-07 on the model layer). |
| M1 GPU FFN training | `zsh build_train_step_runner.sh`, then `zsh check.sh check` | Exit 0 both. Gates `passed`: the native smokes (route codec, exact GELU, accurate erf), the AdamW runner (max abs error against CPU 8.9e-08), the dense AdamW state (inactive slots 0), the dense learning trajectory (20 epochs, functional and strict pass), and the in-process export gate on 10 exports (160 of 160 planned cells: 40 clean passed, 120 injected faults detected). |
| M1 GPU LLM inference | `check.sh check <label> <export name>` (`pythia70m_sparse10_ffn_only`) | Exit 0: layers 6 of 6 passed (max error 3.220e-05), `check: PASSED`. This check says nothing of the intermittent parity failure at `N = 512` written as a limit of the leaf. |
| M1 GPU LLM training | `bash build_bridge.sh`, then `check.sh check <label> <export name>` (`pythia70m_sparse10_ffn_only`) | Exit 0 both: layers 6 of 6 passed, model steps 1 of 1 passed, `check: PASSED`. |
| x86 FFN inference | the stdlib tests of `tests/` (`python -B -m unittest tests.test_coverage tests.test_rounding_bound`), `python -B coverage.py guard`, then `check_exports.py --scope sampled --models pythia70m --densities 10` | Tests: exit 0, 28 tests `OK` (a first invocation, `unittest discover -s tests -t .`, exited 1 with `Start directory is not importable` because `tests/` is not a package: it ran no test and is not read). The pytest tests of `tests/` were not run in this check. Guard: exit 0 (`guard: ok`). Export check: exit 0, `PASSED` 27/27 rows, 0 failed, controls 27/27 detected, coverage complete at scope `sampled` on a subset of the exports. |
| x86 FFN training | `check.sh smoke` | Exit 0, batch coverage 5/5 (`synth/irreg_512_2048` last). |
| x86 LLM inference | `check.sh <base checkpoints dir> <exports dir>` on one export | Exit 0, `check: PASSED`, negative control detected. The source manifest of the leaf was verified by the same `check.sh`. |
| x86 LLM training | `check.sh <base checkpoints dir> <exports dir> <export name>` | Exit 0, update gate `PASSED`, `check: PASSED`. |
| Nvidia FFN inference, FFN training | `check.sh` of each of the two leaves | Exit 0 both, `check: PASSED`. Inference: 14 block sizes `N`, largest max abs error against float64 4.9e-06 (tolerance 2e-05), same bits on repeat. Training: the six gates of the homogeneous layer and the three guards true. |
| Nvidia LLM inference | `check.sh <base checkpoints dir> <exports dir>` on one export | Exit 0, 0 unexplained HFFN tokens, `check: PASSED`. |
| Nvidia LLM training | `python -B checks/test_update_gate.py` only | **Exit 0, but `check.sh` and `qualification.py` of this leaf were not run on the copy** (`qualification.py` needs a git base, which a copy taken alone outside the repository does not have). Only the update-gate test was run: `test_update_gate: PASSED`. This is not a pass of the leaf's check. |

The LLM leaves run on one export of the copy (their `check.sh` takes the export names as arguments; with none it runs every export): the every-export check belongs to the candidate.

## Degree of optimisation

This is v3 of a unified runtime, not an optimised one. Within each hardware the kernels were chosen by parity and by no
loss of time or memory against the earlier per-leaf versions; they were not tuned for speed, and where a leaf loses against
its published predecessor or against dense the loss is written as a limit in `RESULTS.md`; in this version no leaf loses time
against v2 on its frozen cells and one leaf loses memory on one cell (M1 GPU LLM inference, see its `RESULTS.md`). In particular: the CPU kernels use no matrix
unit, no AVX-512, AMX, BF16 or INT8 path; the Nvidia kernels are a port of the Metal kernels, with the thresholds first
measured on an Apple M1; training runs one block of tokens per call and the larger blocks favour the dense control on CPU.
Optimisation proposals remain open on several leaves and are not part of this version; the figures are the base against which
they would be measured. Three unifications of duplicated code (the x86 inference reverse schedule, the N = 1 sidecar binding of the x86 FFN training leaf, the grad-first write of the M1 LLM training leaf) are open and carried as limits. The boundary of the format is
reported, not hidden: at high density, metadata and indirection make HFFN slower than dense.

## What is not included

- Checkpoints, exports, datasets, the run folders and the bench that produced the published figures. The figures can be
  read in the `RESULTS.md` files, not regenerated from this tree. Each leaf's `check.sh` (or its tests) checks parity and
  does not time.
- The native Metal attention of `native_transformer`: set aside, not developed and not a production path.
- MoE, multilayer and lateral variants: not part of this tree.

## Licence

MIT, one file for the whole tree: [`LICENSE`](LICENSE).

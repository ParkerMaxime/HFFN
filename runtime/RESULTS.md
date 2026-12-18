# Results — v3 of the runtime (2026-12-18)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Measured on the frozen candidate of every leaf (see *Code provenance*): sixteen leaves, on one Apple M1 Mac (base M1, 16 GB, passively cooled) and on one tower of the local network (Intel i5-9400F, GeForce GTX 1660 6 GiB) for the x86 and Nvidia leaves, 2026-12-17 and 2026-12-18. This file gives the protocol, the runs, the reading and the limits shared by every leaf; each leaf's own `RESULTS.md` holds its tables. v3 replaces v2 as the published version of the runtime.

Every figure carries its evidence class: **measured** (read in a run with status `passed`, exit code 0 and full coverage, named by its run), **estimated** (a calculation or a partial counter) or **hypothesis** (an explanation that no control isolates). Unless a line says otherwise, a figure here is measured. Nothing here is a claim of convergence equivalence, of a global speed-up or of generalisation to other hardware.

## What was measured

For each of the sixteen leaves, four arms in the same processes: **B** (this version, v3), **A** (the version published before, v2, run again here from its published tree), a **copy** of B (an independent instance, the control of the noise) and the **dense control** (the same fixed support executed as the dense PyTorch FFN or model of the leaf, never a production path). A leaf is compared three ways: B against A on the leaf's frozen cells (does B replace A), B against dense on every cell of its grid, and the memory of each arm.

- FFN leaves: one isolated FFN at block sizes `N` of 1 to 512 tokens (inference) or one training step (forward, backward, AdamW), on `512_2048` at several densities and on other `d_model x d_ff` shapes; the frozen cells are `512_2048_d010` at `N1` (or `N4`/`N8` on x86) and `N512`, `512_2048_d075` at `N64` and `1024_4096_d010` at `N512`.
- LLM leaves: the whole request of a Pythia model (inference: prefill and decode at batch 1 and 4, Pythia-70M and 410M at several densities; training: one step of batch 1 and 32 or 128 tokens); the frozen cells are Pythia-70M at 10 % and 80 % density. A whole-model ratio is bounded by the dense non-FFN parts: an FFN-only figure is never projected onto the model.

## Protocol

- Timing and noise rule `hffn-measure-v10`, with the full protocol for a publication. The bench is prepared and frozen before the run and is not distributed.
- *Process and arms.* A fresh process holds one export; it builds each arm once, in an order balanced over the processes, checks each arm's output digest, warms up, then runs whole cycles of interleaved rows. At most four arms; where they do not fit in memory the tool takes the pair or the sequential form from measured sizes.
- *Stop and statement.* Processes come in waves; a cell closes when the half-width of its copy is at most `log 1.02`. The ratio of a cell is the median over the processes of the per-process log-ratio, with the exact order-statistic 95 % interval; `delta` is the noise band of that arm and cell (at least 0.5 %). A *gain* is `1 - ratio > delta`, *no loss* is `ratio <= 1 + delta`. A cell still open at its bound is *not within the 2 % band*: it is reported with its ratios, intervals and `delta`, states no gain and no bound, and the no-loss of B against A reads it at its measured `delta`.
- *Parity first.* No gate runs inside a timed item: the parity of the leaf is held in a ledger keyed by the files executed, the gates, the export, the environment and the toolchain; a digest that differs stops the item. The parity of this publication is that of the full every-export checks of 2026-12-16 (prerequisites, bound to the trees by their frozen digest), not rerun.
- *Memory.* Each judged arm is read in fresh, untimed processes (5 per arm on M1 CPU, 2 elsewhere); a difference is stated only beyond `max(2 %, mu)`, `mu` the spread of the control arms. Primary readings: M1 CPU the interval maximum of the process physical footprint; M1 GPU the process footprint less the MPS allocator's reserve not in use (native Metal buffers stay counted); x86 the process peak resident set; Nvidia the CUDA peak allocated memory.
- *Dense after the pause.* On x86 the machine declares a 0.05 s untimed pause after each sample of a dense arm: without it a dense sample slowed the windows after it (3.5x on the smallest cell). The x86 FFN items of this version ran under it; the x86 LLM items ran before it was declared (their carry-over after the dense arm was 0.98 to 1.01, measured).
- Absolute times of different runs are never compared; no figure of this file is compared with a figure of v2 (the v2 figures were measured on other machines, since retired).
<!-- END HAND-WRITTEN: introduction -->

## Results

Every leaf's `RESULTS.md` holds its figures, every measured cell, its memory cells, its coverage and its runs.

## B against A, per leaf (the frozen cells)

| Leaf | Frozen cells read | Time loss | Gain beyond delta | Not within the 2 % band | Memory B/A within | Memory B/A range |
|---|---|---|---|---|---|---|
| [M1 CPU FFN inference](cpu/m1/ffn/inference/RESULTS.md) | 4 | none | 0 | 0 | 3/3 | 1.002-1.008 |
| [M1 CPU FFN training](cpu/m1/ffn/training/RESULTS.md) | 4 | none | 0 | 0 | 3/3 | 0.991-1.014 |
| [M1 CPU LLM inference](cpu/m1/llm/inference/compact/RESULTS.md) | 4 | none | 0 | 0 | 4/4 | 1.000-1.005 |
| [M1 CPU LLM training](cpu/m1/llm/training/RESULTS.md) | 4 | none | 4 | 0 | 2/2 | 0.999-1.004 |
| [M1 GPU FFN inference](gpu/m1/ffn/inference/RESULTS.md) | 4 | none | 0 | 0 | 3/3 | 0.995-1.007 |
| [M1 GPU FFN training](gpu/m1/ffn/training/RESULTS.md) | 4 | none | 0 | 0 | 3/3 | 0.993-1.005 |
| [M1 GPU LLM inference](gpu/m1/llm/inference/pythia_torch_attention/RESULTS.md) | 4 | none | 0 | 0 | 3/4 | 0.997-1.036 |
| [M1 GPU LLM training](gpu/m1/llm/training/RESULTS.md) | 3 | none | 3 | 0 | 2/2 | 0.994-0.998 |
| [x86 FFN inference](cpu/x86/ffn/inference/RESULTS.md) | 4 | none | 0 | 1 | 3/3 | 1.000-1.000 |
| [x86 FFN training](cpu/x86/ffn/training/RESULTS.md) | 4 | none | 0 | 1 | 3/3 | 1.000-1.000 |
| [x86 LLM inference](cpu/x86/llm/inference/RESULTS.md) | 4 | none | 0 | 0 | 4/4 | 1.000-1.000 |
| [x86 LLM training](cpu/x86/llm/training/RESULTS.md) | 4 | none | 4 | 0 | 2/2 | 0.999-1.000 |
| [Nvidia FFN inference](gpu/nvidia/ffn/inference/RESULTS.md) | 4 | none | 0 | 0 | 3/3 | 1.000-1.000 |
| [Nvidia FFN training](gpu/nvidia/ffn/training/RESULTS.md) | 4 | none | 0 | 0 | 3/3 | 1.000-1.000 |
| [Nvidia LLM inference](gpu/nvidia/llm/inference/RESULTS.md) | 4 | none | 0 | 0 | 4/4 | 1.000-1.000 |
| [Nvidia LLM training](gpu/nvidia/llm/training/RESULTS.md) | 4 | none | 0 | 0 | 2/2 | 1.000-1.000 |

## B against dense, per leaf (every cell measured)

| Leaf | Cells | Median B / dense [min-max] | Statements | Memory cells | Cells of the design not measured |
|---|---|---|---|---|---|
| [M1 CPU FFN inference](cpu/m1/ffn/inference/RESULTS.md) | 96 | 2.384 [0.090-9.678] | gain 19, loss 73, not within the 2 % band 2, within the band 2 | 16 | 6 |
| [M1 CPU FFN training](cpu/m1/ffn/training/RESULTS.md) | 102 | 0.445 [0.051-7.756] | gain 77, loss 22, within the band 3 | 17 | 0 |
| [M1 CPU LLM inference](cpu/m1/llm/inference/compact/RESULTS.md) | 23 | 1.168 [0.606-6.385] | gain 10, loss 13 | 14 | 13 |
| [M1 CPU LLM training](cpu/m1/llm/training/RESULTS.md) | 6 | 0.960 [0.850-1.675] | gain 3, loss 2, within the band 1 | 3 | 12 |
| [M1 GPU FFN inference](gpu/m1/ffn/inference/RESULTS.md) | 102 | 1.057 [0.430-3.636] | gain 39, loss 55, within the band 8 | 17 | 0 |
| [M1 GPU FFN training](gpu/m1/ffn/training/RESULTS.md) | 96 | 0.558 [0.133-3.326] | gain 86, loss 8, within the band 2 | 16 | 6 |
| [M1 GPU LLM inference](gpu/m1/llm/inference/pythia_torch_attention/RESULTS.md) | 16 | 0.709 [0.445-2.210] | gain 14, loss 2 | 10 | 20 |
| [M1 GPU LLM training](gpu/m1/llm/training/RESULTS.md) | 3 | 1.064 [0.942-1.074] | gain 1, loss 2 | 2 | 12 |
| [x86 FFN inference](cpu/x86/ffn/inference/RESULTS.md) | 41 | 0.612 [0.141-5.273] | gain 14, loss 9, not within the 2 % band 18 | 10 | 0 |
| [x86 FFN training](cpu/x86/ffn/training/RESULTS.md) | 40 | 0.335 [0.049-3.810] | gain 8, loss 5, not within the 2 % band 27 | 10 | 0 |
| [x86 LLM inference](cpu/x86/llm/inference/RESULTS.md) | 16 | 0.811 [0.588-2.903] | gain 9, loss 6, within the band 1 | 10 | 0 |
| [x86 LLM training](cpu/x86/llm/training/RESULTS.md) | 6 | 0.964 [0.914-1.308] | gain 3, loss 2, within the band 1 | 3 | 0 |
| [Nvidia FFN inference](gpu/nvidia/ffn/inference/RESULTS.md) | 40 | 1.041 [0.288-5.515] | gain 20, loss 20 | 10 | 0 |
| [Nvidia FFN training](gpu/nvidia/ffn/training/RESULTS.md) | 40 | 1.023 [0.272-4.519] | gain 20, loss 20 | 10 | 0 |
| [Nvidia LLM inference](gpu/nvidia/llm/inference/RESULTS.md) | 16 | 0.941 [0.859-2.417] | gain 9, loss 7 | 10 | 0 |
| [Nvidia LLM training](gpu/nvidia/llm/training/RESULTS.md) | 6 | 1.136 [0.914-1.322] | gain 2, loss 4 | 3 | 0 |

<!-- BEGIN HAND-WRITTEN: reading and limits -->
## Reading

- *Measured.* B loses no time against A on any frozen cell of the sixteen leaves read (time no-loss at the measured `delta`). A gain of B over A, beyond `delta`, is stated on the frozen cells of M1 CPU LLM training, x86 LLM training and M1 GPU LLM training only; on the other leaves B / A is within the band: B replaces A without a stated gain, which the repository accepts only with a functional reason (the unification of the paths of v3, and the fixes listed in each leaf's `README.md`).
- *Measured.* Against dense, B is faster on the sparse cells and slower at high density and at small blocks on several leaves: the expected boundary of the format. 
- *Measured.* Memory: B is within the band of A on every memory cell of every leaf except one: see Limit 1.

## Limits

1. **M1 GPU LLM inference, memory.** On `pythia70m_sparse80/decode_b1` the memory of B is 1.036 times that of A (band 0.0233): a memory loss of B against A on a frozen cell. `memory_B_over_A` of the other three cells is within (0.997-1.007). This is the one criterion of the replacement rule that B does not meet in the campaign (run `queue/m1-gpu/runs/publication-m1-r3-20261218T0931Z.4.m1-gpu-llm-inference.ba_20261218T102236Z`, ratio 1.0362 against the bound 1 + max(0.02, mu) = 1.0233, measured). The leaf is published under the user's verdict of 2026-12-18 (promote, the loss written as a limit); no memory no-loss is stated on that cell.
2. **Intermittent parity failure, M1 GPU LLM inference.** The parity of `gpu/m1/llm/inference/pythia_torch_attention` shows an intermittent failure at `N = 512` (cause not established; written 2026-12-16). The leaf is published with it.
3. **Cells not within the 2 % band.** `x86-ffn-inference 512_2048_d010/N4` (B/A 0.979, delta 0.039, n 40) and `x86-ffn-training 512_2048_d010/N8` (B/A 0.985, delta 0.031, n 16) did not close at their bound; the B / dense cells marked so in each leaf's table (18 and 27 on the x86 FFN grids, 2 on M1 CPU FFN inference) state no gain and no bound.
4. **Cells cut or undeclared.** The grid of a family was cut where the timed processes would pass its time limit (6 h on the Mac): 57 cells of the M1 LLM-extension grids (M1 CPU LLM inference 13, M1 GPU LLM inference 20, M1 CPU LLM training 12, M1 GPU LLM training 12) were not measured, and 12 cells of the `128_512` export (M1 CPU FFN inference and M1 GPU FFN training, `N1` to `N512`) are not declared by the adapters of those leaves. The tower ran no extension grid. A cell not listed in a leaf's table is not measured, not 'unaffected'.
5. **Cells that do not fit memory.** A training cell whose precheck finds that it does not fit the tower's card (5.62 GiB) ends as *not readable* with no figure; no cell of the tables of this version is in that case. Heat moved the HFFN / dense ratio by 4.6 % on one M1 CPU cell and by 0 % on M1 GPU (measured, a control of the campaign); its effect on the tower was not tested.
6. **Nvidia LLM training** was measured under torch 2.8.0+cu129 only: the dense float32 control leaves its parity bound under torch 2.14.1.
7. **One machine of each kind.** The M1 is cooled passively and one unit; the tower holds the x86 and the Nvidia leaves. A ratio holds for that machine and those cells. The tower replaces the retired cloud machines of v2: no figure is compared with v2's.
8. **Dense control.** `dense` is the fixed-support masked dense control of each leaf; on x86 FFN inference the best-of-dense envelope is reported beside the eager control.
9. **Bridging costs.** Where a consumer leaf was moved onto the path of an owner (M1 GPU LLM training onto the native FFN training context; the training leaves onto their inference kernels), the host-side costs of bridging (layout conversion, staging copies, output allocation, handle conversion, host synchronisation per call, and native state the adapter leaves allocated unused) stay in the consumer's entry point or adapter; their estimated counts are inside the times and memory above: the Nvidia leaves, 8 NumPy objects and 6 Python checks per layer (192 and 144 for a 24-layer export) at construction; M1 GPU LLM training, 6 `dispatch_sync`, 6 GIL release/acquire and 6 `torch_command_buffer` per step on Pythia-70M; M1 GPU FFN training, one `CFBridgingRetain` / `CFRelease` pair per call. M1 GPU LLM training also needs PyTorch 2.10.0 exactly (the bridge reads an internal header of it).
10. **Three unifications are open** and are carried by this version: the reverse (by-feature) schedule of the x86 inference leaf is not on the one shared constructor; the N = 1 sidecar binding of the x86 FFN training leaf is declared twice; the M1 LLM training leaf does not use the grad-first write of the x86 one. None changes a result of this version: the first two are a duplicated constructor and a duplicated declaration; the third is a memory item (the M1 LLM training leaf keeps a gradient scratch that the x86 one does not write, 644,736,576 B at 410M and 80 % density, a counted size).
11. **Parity is the prerequisites'.** The full every-export checks and gates of 2026-12-16 are bound to these trees by a frozen digest and were not repeated for this publication; the cleaned copy was checked by its import and bounded smoke on its own (see `README.md`).
12. **The figures come from a bench that is not distributed**: they can be read here, not regenerated from this tree. A new measurement follows the protocol above.
13. **Not compared.** No figure of this version is compared with a figure of v2, nor across the M1 and the tower.

## Code provenance

The trees measured are the frozen candidates of the five hardware levels (M1 CPU, shared CPU, M1 GPU, x86, Nvidia), taken from the repository at the commits of the candidate (`4ae5a086`, `a529af07`, `c964350a`, `eaa48a18`, `edb4b537`); the published tree is these sources cleaned (comments, path resolution, removed switches and capsule tags; no kernel source changed beyond the ablation-tag cleaning). The tree is identified by one digest, computed outside this file (a file cannot hold its own hash, so this `runtime/RESULTS.md` is the one file left out of the digest) and recomputable from the folder that holds `runtime/`: `find runtime -type f ! -path runtime/RESULTS.md | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256` (paths relative, sorted, sha256 of path and content). Digest of the published tree: `658a24b28fd86316b01969cd15f664cf356e115425bb581e0935acf2908b2c91` (311 files besides this one, 2026-12-18). It includes the check added to the M1 CPU FFN inference leaf on 2026-12-18 (`check.sh`, `check_exports.py`); the digest before it, of 309 files, was `e30de222849d1333bb2176e23f4aaa5c15ee05168c20fc6c640740dabda62147`. The candidate's frozen trees and the kernel sources are unchanged by this addition.
<!-- END HAND-WRITTEN: reading and limits -->

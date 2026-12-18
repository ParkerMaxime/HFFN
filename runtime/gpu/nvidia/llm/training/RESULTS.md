# Results — Nvidia LLM training (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

Machine: the pc-gamer tower (GeForce GTX 1660, 6 GiB). Arms, in the same processes: **B** (this version), **A** (the previous published version, v2), **copy** (an independent copy of B, the control of the noise) and **dense** (the leaf's fixed-support masked dense control). `B / A` below 1 means B is faster (or uses less memory) than A; `B / dense` below 1 means B is faster than the dense control. A statement of gain or loss is made only beyond `delta`, the noise band of that arm and cell (memory: beyond `max(2 %, mu)`).

Measured under torch 2.8.0+cu129 only: the dense float32 control of this leaf leaves its parity bound under torch 2.14.1 (a limit of the control, not of B).
<!-- END HAND-WRITTEN: introduction -->

## Figures

![B / dense, every cell, by export](figures/b_over_dense.png)
![B / dense, map of the grid](figures/b_over_dense_map.png)
![B / A on the frozen cells](figures/b_over_a.png)
![memory ratios](figures/memory.png)

## B against A on the frozen cells

| Cell | status | B / A [interval] | delta | n | time reading | memory B / A (threshold) |
|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | closed | 1.000 [0.995-1.003] | 0.0050 | 8 | no loss | 1.0000 (0.0200) within |
| `pythia70m_sparse10/b1_t32` | closed | 0.997 [0.993-1.000] | 0.0050 | 8 | no loss | no memory cell |
| `pythia70m_sparse80/b1_t128` | closed | 1.000 [0.998-1.001] | 0.0050 | 8 | no loss | 1.0000 (0.0200) within |
| `pythia70m_sparse80/b1_t32` | closed | 0.999 [0.998-1.002] | 0.0050 | 8 | no loss | no memory cell |

## B against dense, every cell measured

6 cells; `B / dense` median 1.136 [0.914-1.322]; statements: gain 2, loss 4. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | 0.986 [0.985-0.990] | 0.0050 | 8 | gain | 3.749e-02 | 3.806e-02 | 0.001 |
| `pythia70m_sparse10/b1_t32` | 0.914 [0.913-0.917] | 0.0050 | 8 | gain | 3.323e-02 | 3.630e-02 | -0.003 |
| `pythia70m_sparse50/b1_t128` | 1.199 [1.198-1.201] | 0.0050 | 6 | loss | 4.556e-02 | 3.794e-02 | -0.004 |
| `pythia70m_sparse50/b1_t32` | 1.072 [1.068-1.076] | 0.0050 | 6 | loss | 3.882e-02 | 3.611e-02 | 0.004 |
| `pythia70m_sparse80/b1_t128` | 1.322 [1.320-1.325] | 0.0050 | 8 | loss | 5.034e-02 | 3.798e-02 | 0.003 |
| `pythia70m_sparse80/b1_t32` | 1.213 [1.209-1.220] | 0.0059 | 8 | loss | 4.391e-02 | 3.609e-02 | 0.000 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | 947.1 | 947.1 | 1144.9 | 1.0000 | 0.8272 | 0.0200 |
| `pythia70m_sparse50/b1_t128` | 1062.3 | - | 1144.9 | - | 0.9278 | 0.0200 |
| `pythia70m_sparse80/b1_t128` | 1158.3 | 1158.3 | 1144.9 | 1.0000 | 1.0117 | 0.0200 |

## Coverage

Cells measured: 6 (B / A 4, B / dense 6); memory cells 3; cells of the design not measured: 0; cells without a figure: 0.

## Runs

- `ba` item, 4 cells, read for memory and time: `queue/nvidia/runs/publication-tower-20261216T194853Z.14.nvidia-llm-training.ba_20261217T150824Z`
- `dense` item, 2 cells, read for memory and time: `queue/nvidia/runs/publication-tower-20261216T194853Z.15.nvidia-llm-training.dense_20261217T151721Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
<!-- END HAND-WRITTEN: limits -->

# Results — M1 CPU LLM training (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

Machine: Apple M1 Mac (base M1, 16 GB, passively cooled). Arms, in the same processes: **B** (this version), **A** (the previous published version, v2), **copy** (an independent copy of B, the control of the noise) and **dense** (the leaf's fixed-support masked dense control). `B / A` below 1 means B is faster (or uses less memory) than A; `B / dense` below 1 means B is faster than the dense control. A statement of gain or loss is made only beyond `delta`, the noise band of that arm and cell (memory: beyond `max(2 %, mu)`).
<!-- END HAND-WRITTEN: introduction -->

## Figures

![B / dense, every cell, by export](figures/b_over_dense.png)
![B / dense, map of the grid](figures/b_over_dense_map.png)
![B / A on the frozen cells](figures/b_over_a.png)
![memory ratios](figures/memory.png)

## B against A on the frozen cells

| Cell | status | B / A [interval] | delta | n | time reading | memory B / A (threshold) |
|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | closed | 0.906 [0.859-0.908] | 0.0555 | 8 | gain | 0.9991 (0.0200) within |
| `pythia70m_sparse10/b1_t32` | closed | 0.969 [0.967-0.984] | 0.0162 | 8 | gain | no memory cell |
| `pythia70m_sparse80/b1_t128` | closed | 0.547 [0.529-0.551] | 0.0355 | 8 | gain | 1.0038 (0.0200) within |
| `pythia70m_sparse80/b1_t32` | closed | 0.765 [0.747-0.773] | 0.0239 | 8 | gain | no memory cell |

## B against dense, every cell measured

6 cells; `B / dense` median 0.960 [0.850-1.675]; statements: gain 3, loss 2, within the band 1. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | 0.915 [0.912-0.925] | 0.0500 | 8 | gain | 1.837e-01 | 1.997e-01 | 0.017 |
| `pythia70m_sparse10/b1_t32` | 0.850 [0.841-0.863] | 0.0500 | 8 | gain | 1.373e-01 | 1.602e-01 | 0.020 |
| `pythia70m_sparse20/b1_t128` | 1.006 [0.972-1.009] | 0.0500 | 6 | within the band | 2.019e-01 | 2.004e-01 | -0.049 |
| `pythia70m_sparse20/b1_t32` | 0.885 [0.876-0.887] | 0.0500 | 10 | gain | 1.422e-01 | 1.607e-01 | -0.058 |
| `pythia70m_sparse80/b1_t128` | 1.675 [1.658-1.706] | 0.0500 | 8 | loss | 3.309e-01 | 1.967e-01 | 0.019 |
| `pythia70m_sparse80/b1_t32` | 1.122 [1.107-1.131] | 0.0500 | 8 | loss | 1.757e-01 | 1.562e-01 | 0.007 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | 1430.9 | 1432.2 | 1582.1 | 0.9991 | 0.9044 | 0.0200 |
| `pythia70m_sparse20/b1_t128` | 1450.5 | - | 1576.9 | - | 0.9199 | 0.0200 |
| `pythia70m_sparse80/b1_t128` | 1614.8 | 1608.6 | 1552.2 | 1.0038 | 1.0403 | 0.0200 |

## Coverage

Cells measured: 6 (B / A 4, B / dense 6); memory cells 3; cells of the design not measured: 12; cells without a figure: 0.

| Cell | why it has no figure |
|---|---|
| `pythia160m_sparse10/b1_t128` | cut by the design of the request (7 x 2 arms x 9.20 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-training.2.dense) |
| `pythia160m_sparse10/b1_t32` | cut by the design of the request (7 processes x 107.0 s (frame §5.15: 90 to 107 s per pair process, upper end (T-4) |
| `pythia160m_sparse20/b1_t128` | cut by the design of the request (7 x 2 arms x 12.97 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-training.3.dens) |
| `pythia160m_sparse20/b1_t32` | cut by the design of the request (7 processes x 107.0 s (frame §5.15: 90 to 107 s per pair process, upper end (T-4) |
| `pythia160m_sparse80/b1_t128` | cut by the design of the request (7 x 2 arms x 16.11 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-training.4.dens) |
| `pythia160m_sparse80/b1_t32` | cut by the design of the request (7 processes x 107.0 s (frame §5.15: 90 to 107 s per pair process, upper end (T-4) |
| `pythia410m_sparse10/b1_t128` | cut by the design of the request (7 x 2 arms x 22.45 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-training.5.dens) |
| `pythia410m_sparse10/b1_t32` | cut by the design of the request (7 processes x 107.0 s (frame §5.15: 90 to 107 s per pair process, upper end (T-4) |
| `pythia410m_sparse20/b1_t128` | cut by the design of the request (7 x 2 arms x 23.62 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-training.6.dens) |
| `pythia410m_sparse20/b1_t32` | cut by the design of the request (7 processes x 107.0 s (frame §5.15: 90 to 107 s per pair process, upper end (T-4) |
| `pythia410m_sparse80/b1_t128` | cut by the design of the request (7 x 2 arms x 43.39 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-training.7.dens) |
| `pythia410m_sparse80/b1_t32` | cut by the design of the request (7 processes x 107.0 s (frame §5.15: 90 to 107 s per pair process, upper end (T-4) |

## Runs

- `ba` item, 4 cells, read for memory and time: `queue/m1-cpu/runs/publication-m1-20261216T194810Z.6.m1-cpu-llm-training.ba_20261217T113702Z`
- `dense` item, 2 cells, read for memory and time: `queue/m1-cpu/runs/publication-m1-20261216T194810Z.7.m1-cpu-llm-training.dense_20261217T115507Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
<!-- END HAND-WRITTEN: limits -->

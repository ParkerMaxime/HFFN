# Results — M1 GPU LLM training (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

Machine: Apple M1 Mac (base M1, 16 GB, passively cooled). Arms, in the same processes: **B** (this version), **A** (the previous published version, v2), **copy** (an independent copy of B, the control of the noise) and **dense** (the leaf's fixed-support masked dense control). `B / A` below 1 means B is faster (or uses less memory) than A; `B / dense` below 1 means B is faster than the dense control. A statement of gain or loss is made only beyond `delta`, the noise band of that arm and cell (memory: beyond `max(2 %, mu)`).

Both the time and the memory of the three frozen cells are read in the item of `candidate_v3_r3_m1`, which ran the leaf again with the item ceiling sized from the first campaign (two cells of the first campaign were not resolved at its 30 minute ceiling).
<!-- END HAND-WRITTEN: introduction -->

## Figures

![B / dense, every cell, by export](figures/b_over_dense.png)
![B / dense, map of the grid](figures/b_over_dense_map.png)
![B / A on the frozen cells](figures/b_over_a.png)
![memory ratios](figures/memory.png)

## B against A on the frozen cells

| Cell | status | B / A [interval] | delta | n | time reading | memory B / A (threshold) |
|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | closed | 0.944 [0.936-0.950] | 0.0093 | 12 | gain | 0.9944 (0.0200) within |
| `pythia70m_sparse10/b1_t32` | closed | 0.937 [0.933-0.944] | 0.0079 | 12 | gain | no memory cell |
| `pythia70m_sparse80/b1_t32` | closed | 0.869 [0.863-0.873] | 0.0068 | 12 | gain | 0.9978 (0.0200) within |

## B against dense, every cell measured

3 cells; `B / dense` median 1.064 [0.942-1.074]; statements: gain 1, loss 2. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | 1.064 [1.056-1.084] | 0.0189 | 12 | loss | 2.187e-01 | 2.027e-01 | 0.003 |
| `pythia70m_sparse10/b1_t32` | 0.942 [0.937-0.949] | 0.0082 | 12 | gain | 1.716e-01 | 1.831e-01 | 0.002 |
| `pythia70m_sparse80/b1_t32` | 1.074 [1.061-1.082] | 0.0118 | 12 | loss | 2.007e-01 | 1.820e-01 | -0.008 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | 1261.6 | 1268.7 | 1485.2 | 0.9944 | 0.8494 | 0.0200 |
| `pythia70m_sparse80/b1_t32` | 1396.0 | 1399.0 | 1432.6 | 0.9978 | 0.9744 | 0.0200 |

## Coverage

Cells measured: 3 (B / A 3, B / dense 3); memory cells 2; cells of the design not measured: 12; cells without a figure: 0.

| Cell | why it has no figure |
|---|---|
| `pythia160m_sparse10/b1_t128` | cut by the design of the request (7 x 2 arms x 10.23 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-training.1.dens) |
| `pythia160m_sparse10/b1_t32` | cut by the design of the request (7 processes x 92.0 s (frame §5.15: about 46 s per arm block, M1 GPU sequential f) |
| `pythia160m_sparse20/b1_t128` | cut by the design of the request (7 x 2 arms x 11.28 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-training.2.dens) |
| `pythia160m_sparse20/b1_t32` | cut by the design of the request (7 processes x 92.0 s (frame §5.15: about 46 s per arm block, M1 GPU sequential f) |
| `pythia160m_sparse80/b1_t128` | cut by the design of the request (7 x 2 arms x 18.94 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-training.3.dens) |
| `pythia160m_sparse80/b1_t32` | cut by the design of the request (7 processes x 92.0 s (frame §5.15: about 46 s per arm block, M1 GPU sequential f) |
| `pythia410m_sparse10/b1_t128` | cut by the design of the request (7 x 2 arms x 24.13 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-training.4.dens) |
| `pythia410m_sparse10/b1_t32` | cut by the design of the request (7 processes x 92.0 s (frame §5.15: about 46 s per arm block, M1 GPU sequential f) |
| `pythia410m_sparse20/b1_t128` | cut by the design of the request (7 x 2 arms x 32.07 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-training.5.dens) |
| `pythia410m_sparse20/b1_t32` | cut by the design of the request (7 processes x 92.0 s (frame §5.15: about 46 s per arm block, M1 GPU sequential f) |
| `pythia410m_sparse80/b1_t128` | cut by the design of the request (7 processes x 92.0 s (frame §5.15: about 46 s per arm block, M1 GPU sequential f) |
| `pythia410m_sparse80/b1_t32` | cut by the design of the request (7 processes x 92.0 s (frame §5.15: about 46 s per arm block, M1 GPU sequential f) |

## Runs

- `ba` item, 3 cells, read for memory and time: `queue/m1-gpu/runs/publication-m1-r3-20261218T0931Z.6.m1-gpu-llm-training.ba_20261218T102757Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
<!-- END HAND-WRITTEN: limits -->

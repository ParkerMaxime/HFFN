# Results — x86 LLM training (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

Machine: the pc-gamer tower (Intel i5-9400F, 6 cores) of the local network. Arms, in the same processes: **B** (this version), **A** (the previous published version, v2), **copy** (an independent copy of B, the control of the noise) and **dense** (the leaf's fixed-support masked dense control). `B / A` below 1 means B is faster (or uses less memory) than A; `B / dense` below 1 means B is faster than the dense control. A statement of gain or loss is made only beyond `delta`, the noise band of that arm and cell (memory: beyond `max(2 %, mu)`).

The B/A item is the second run of the item (`candidate_v3_r2`, request `publication-tower-r1-20261217T1550Z`): the first run reached its item ceiling (EXIT 124) and is kept as a record, not read. The items ran before the pause after the dense arm was declared on the x86 machine.
<!-- END HAND-WRITTEN: introduction -->

## Figures

![B / dense, every cell, by export](figures/b_over_dense.png)
![B / dense, map of the grid](figures/b_over_dense_map.png)
![B / A on the frozen cells](figures/b_over_a.png)
![memory ratios](figures/memory.png)

## B against A on the frozen cells

| Cell | status | B / A [interval] | delta | n | time reading | memory B / A (threshold) |
|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | closed | 0.954 [0.940-0.965] | 0.0153 | 12 | gain | 1.0002 (0.0200) within |
| `pythia70m_sparse10/b1_t32` | closed | 0.976 [0.961-0.984] | 0.0154 | 8 | gain | no memory cell |
| `pythia70m_sparse80/b1_t128` | closed | 0.696 [0.571-0.706] | 0.2198 | 8 | gain | 0.9989 (0.0200) within |
| `pythia70m_sparse80/b1_t32` | closed | 0.844 [0.843-0.866] | 0.0256 | 8 | gain | no memory cell |

## B against dense, every cell measured

6 cells; `B / dense` median 0.964 [0.914-1.308]; statements: gain 3, loss 2, within the band 1. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | 0.935 [0.924-0.941] | 0.0121 | 12 | gain | 5.105e-01 | 5.332e-01 | -0.030 |
| `pythia70m_sparse10/b1_t32` | 0.914 [0.900-0.931] | 0.0189 | 8 | gain | 3.782e-01 | 4.191e-01 | -0.011 |
| `pythia70m_sparse20/b1_t128` | 0.979 [0.959-1.015] | 0.0361 | 6 | within the band | 5.303e-01 | 5.319e-01 | 0.017 |
| `pythia70m_sparse20/b1_t32` | 0.949 [0.928-0.954] | 0.0231 | 6 | gain | 3.827e-01 | 4.145e-01 | 0.009 |
| `pythia70m_sparse80/b1_t128` | 1.308 [1.287-1.312] | 0.0164 | 8 | loss | 6.650e-01 | 5.191e-01 | -0.005 |
| `pythia70m_sparse80/b1_t32` | 1.104 [1.100-1.118] | 0.0122 | 8 | loss | 4.516e-01 | 4.121e-01 | 0.001 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `pythia70m_sparse10/b1_t128` | 2138.8 | 2138.4 | 2311.5 | 1.0002 | 0.9253 | 0.0200 |
| `pythia70m_sparse20/b1_t128` | 2174.1 | - | 2310.9 | - | 0.9408 | 0.0200 |
| `pythia70m_sparse80/b1_t128` | 2373.9 | 2376.4 | 2309.6 | 0.9989 | 1.0278 | 0.0200 |

## Coverage

Cells measured: 6 (B / A 4, B / dense 6); memory cells 3; cells of the design not measured: 0; cells without a figure: 0.

## Runs

- `dense` item, 2 cells, read for memory and time: `queue/x86/runs/publication-tower-20261216T194853Z.7.x86-llm-training.dense_20261217T134822Z`
- `ba` item, 4 cells, read for memory and time: `queue/x86/runs/publication-tower-r1-20261217T1550Z.0.x86-llm-training.ba_20261217T155418Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
<!-- END HAND-WRITTEN: limits -->

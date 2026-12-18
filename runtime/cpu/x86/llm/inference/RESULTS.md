# Results — x86 LLM inference (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

Machine: the pc-gamer tower (Intel i5-9400F, 6 cores) of the local network. Arms, in the same processes: **B** (this version), **A** (the previous published version, v2), **copy** (an independent copy of B, the control of the noise) and **dense** (the leaf's fixed-support masked dense control). `B / A` below 1 means B is faster (or uses less memory) than A; `B / dense` below 1 means B is faster than the dense control. A statement of gain or loss is made only beyond `delta`, the noise band of that arm and cell (memory: beyond `max(2 %, mu)`).

The items of this leaf ran before the pause after the dense arm was declared on the x86 machine; their carry-over after the dense arm was 0.98 to 1.01 (measured).
<!-- END HAND-WRITTEN: introduction -->

## Figures

![B / dense, every cell, by export](figures/b_over_dense.png)
![B / dense, map of the grid](figures/b_over_dense_map.png)
![B / A on the frozen cells](figures/b_over_a.png)
![memory ratios](figures/memory.png)

## B against A on the frozen cells

| Cell | status | B / A [interval] | delta | n | time reading | memory B / A (threshold) |
|---|---|---|---|---|---|---|
| `pythia70m_sparse10/decode_b1` | closed | 1.000 [0.984-1.009] | 0.0159 | 8 | no loss | 0.9998 (0.0200) within |
| `pythia70m_sparse10/prefill_b1` | closed | 0.999 [0.984-1.008] | 0.0153 | 8 | no loss | 1.0000 (0.0200) within |
| `pythia70m_sparse80/decode_b1` | closed | 0.996 [0.990-1.006] | 0.0097 | 8 | no loss | 1.0002 (0.0200) within |
| `pythia70m_sparse80/prefill_b1` | closed | 1.000 [0.983-1.018] | 0.0181 | 20 | no loss | 1.0001 (0.0200) within |

## B against dense, every cell measured

16 cells; `B / dense` median 0.811 [0.588-2.903]; statements: gain 9, loss 6, within the band 1. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `pythia410m_sparse10/decode_b1` | 0.602 [0.597-0.614] | 0.0186 | 6 | gain | 3.120e-02 | 5.158e-02 | 0.029 |
| `pythia410m_sparse10/decode_b4` | 0.588 [0.563-0.592] | 0.0437 | 6 | gain | 4.808e-02 | 8.316e-02 | 0.008 |
| `pythia410m_sparse10/prefill_b1` | 0.605 [0.590-0.610] | 0.0251 | 6 | gain | 2.466e-01 | 4.079e-01 | 0.004 |
| `pythia410m_sparse10/prefill_b4` | 0.727 [0.696-0.760] | 0.0461 | 6 | gain | 1.011e+00 | 1.402e+00 | -0.033 |
| `pythia410m_sparse20/decode_b1` | 0.680 [0.672-0.687] | 0.0124 | 6 | gain | 3.505e-02 | 5.154e-02 | 0.003 |
| `pythia410m_sparse20/decode_b4` | 0.648 [0.623-0.655] | 0.0403 | 6 | gain | 5.402e-02 | 8.365e-02 | -0.008 |
| `pythia410m_sparse20/prefill_b1` | 0.795 [0.792-0.803] | 0.0105 | 6 | gain | 3.260e-01 | 4.089e-01 | 0.002 |
| `pythia410m_sparse20/prefill_b4` | 1.013 [0.981-1.060] | 0.0466 | 6 | within the band | 1.421e+00 | 1.404e+00 | 0.033 |
| `pythia410m_sparse80/decode_b1` | 1.147 [1.122-1.177] | 0.0267 | 6 | loss | 5.902e-02 | 5.151e-02 | 0.009 |
| `pythia410m_sparse80/decode_b4` | 1.091 [1.061-1.129] | 0.0348 | 12 | loss | 9.228e-02 | 8.308e-02 | 0.007 |
| `pythia410m_sparse80/prefill_b1` | 1.942 [1.907-1.956] | 0.0183 | 6 | loss | 7.878e-01 | 4.059e-01 | -0.000 |
| `pythia410m_sparse80/prefill_b4` | 2.903 [2.768-3.008] | 0.0487 | 6 | loss | 3.852e+00 | 1.339e+00 | -0.026 |
| `pythia70m_sparse10/decode_b1` | 0.820 [0.817-0.829] | 0.0107 | 8 | gain | 6.524e-03 | 7.961e-03 | -0.004 |
| `pythia70m_sparse10/prefill_b1` | 0.802 [0.791-0.813] | 0.0150 | 8 | gain | 3.508e-02 | 4.370e-02 | 0.002 |
| `pythia70m_sparse80/decode_b1` | 1.037 [1.024-1.048] | 0.0127 | 8 | loss | 8.274e-03 | 7.930e-03 | -0.005 |
| `pythia70m_sparse80/prefill_b1` | 1.403 [1.387-1.426] | 0.0164 | 20 | loss | 6.161e-02 | 4.398e-02 | -0.025 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `pythia410m_sparse10/decode_b4` | 2288.0 | - | 3056.8 | - | 0.7485 | 0.0200 |
| `pythia410m_sparse10/prefill_b4` | 2288.1 | - | 3057.0 | - | 0.7485 | 0.0200 |
| `pythia410m_sparse20/decode_b4` | 2288.2 | - | 3056.9 | - | 0.7485 | 0.0200 |
| `pythia410m_sparse20/prefill_b4` | 2288.2 | - | 3056.9 | - | 0.7485 | 0.0200 |
| `pythia410m_sparse80/decode_b4` | 3127.1 | - | 3306.1 | - | 0.9459 | 0.0200 |
| `pythia410m_sparse80/prefill_b4` | 3127.1 | - | 3306.2 | - | 0.9458 | 0.0200 |
| `pythia70m_sparse10/decode_b1` | 1171.1 | 1171.3 | 1219.4 | 0.9998 | 0.9604 | 0.0200 |
| `pythia70m_sparse10/prefill_b1` | 1171.3 | 1171.3 | 1219.4 | 1.0000 | 0.9606 | 0.0200 |
| `pythia70m_sparse80/decode_b1` | 1171.3 | 1171.1 | 1219.4 | 1.0002 | 0.9606 | 0.0200 |
| `pythia70m_sparse80/prefill_b1` | 1171.2 | 1171.1 | 1219.3 | 1.0001 | 0.9605 | 0.0200 |

## Coverage

Cells measured: 16 (B / A 4, B / dense 16); memory cells 10; cells of the design not measured: 0; cells without a figure: 0.

## Runs

- `ba` item, 4 cells, read for memory and time: `queue/x86/runs/publication-tower-20261216T194853Z.4.x86-llm-inference.ba_20261217T120118Z`
- `dense` item, 12 cells, read for memory and time: `queue/x86/runs/publication-tower-20261216T194853Z.5.x86-llm-inference.dense_20261217T122617Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
<!-- END HAND-WRITTEN: limits -->

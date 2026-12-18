# Results — Nvidia LLM inference (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

Machine: the pc-gamer tower (GeForce GTX 1660, 6 GiB). Arms, in the same processes: **B** (this version), **A** (the previous published version, v2), **copy** (an independent copy of B, the control of the noise) and **dense** (the leaf's fixed-support masked dense control). `B / A` below 1 means B is faster (or uses less memory) than A; `B / dense` below 1 means B is faster than the dense control. A statement of gain or loss is made only beyond `delta`, the noise band of that arm and cell (memory: beyond `max(2 %, mu)`).
<!-- END HAND-WRITTEN: introduction -->

## Figures

![B / dense, every cell, by export](figures/b_over_dense.png)
![B / dense, map of the grid](figures/b_over_dense_map.png)
![B / A on the frozen cells](figures/b_over_a.png)
![memory ratios](figures/memory.png)

## B against A on the frozen cells

| Cell | status | B / A [interval] | delta | n | time reading | memory B / A (threshold) |
|---|---|---|---|---|---|---|
| `pythia70m_sparse10/decode_b1` | closed | 0.999 [0.998-1.001] | 0.0050 | 8 | no loss | 1.0000 (0.0200) within |
| `pythia70m_sparse10/prefill_b1` | closed | 1.000 [0.999-1.001] | 0.0050 | 8 | no loss | 1.0000 (0.0200) within |
| `pythia70m_sparse80/decode_b1` | closed | 1.000 [0.998-1.001] | 0.0050 | 8 | no loss | 1.0000 (0.0200) within |
| `pythia70m_sparse80/prefill_b1` | closed | 1.000 [0.999-1.001] | 0.0050 | 8 | no loss | 1.0000 (0.0200) within |

## B against dense, every cell measured

16 cells; `B / dense` median 0.941 [0.859-2.417]; statements: gain 9, loss 7. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `pythia410m_sparse10/decode_b1` | 0.927 [0.925-0.932] | 0.0052 | 6 | gain | 1.530e-02 | 1.646e-02 | 0.011 |
| `pythia410m_sparse10/decode_b4` | 0.931 [0.929-0.935] | 0.0050 | 6 | gain | 1.538e-02 | 1.650e-02 | 0.006 |
| `pythia410m_sparse10/prefill_b1` | 0.931 [0.930-0.934] | 0.0050 | 6 | gain | 3.367e-02 | 3.625e-02 | 0.001 |
| `pythia410m_sparse10/prefill_b4` | 0.859 [0.855-0.863] | 0.0050 | 6 | gain | 1.242e-01 | 1.443e-01 | -0.003 |
| `pythia410m_sparse20/decode_b1` | 0.929 [0.927-0.935] | 0.0063 | 6 | gain | 1.527e-02 | 1.642e-02 | 0.012 |
| `pythia410m_sparse20/decode_b4` | 0.937 [0.931-0.938] | 0.0068 | 6 | gain | 1.550e-02 | 1.656e-02 | 0.005 |
| `pythia410m_sparse20/prefill_b1` | 1.272 [1.269-1.274] | 0.0050 | 6 | loss | 4.593e-02 | 3.617e-02 | -0.002 |
| `pythia410m_sparse20/prefill_b4` | 1.206 [1.199-1.214] | 0.0063 | 6 | loss | 1.735e-01 | 1.444e-01 | -0.001 |
| `pythia410m_sparse80/decode_b1` | 0.935 [0.929-0.940] | 0.0071 | 6 | gain | 1.522e-02 | 1.628e-02 | 0.034 |
| `pythia410m_sparse80/decode_b4` | 1.819 [1.761-1.855] | 0.0329 | 6 | loss | 2.989e-02 | 1.642e-02 | 0.001 |
| `pythia410m_sparse80/prefill_b1` | 2.417 [2.410-2.421] | 0.0050 | 6 | loss | 8.775e-02 | 3.620e-02 | -0.000 |
| `pythia410m_sparse80/prefill_b4` | 2.365 [2.356-2.377] | 0.0053 | 6 | loss | 3.424e-01 | 1.448e-01 | -0.001 |
| `pythia70m_sparse10/decode_b1` | 0.941 [0.938-0.942] | 0.0050 | 8 | gain | 4.635e-03 | 4.930e-03 | -0.000 |
| `pythia70m_sparse10/prefill_b1` | 1.011 [1.009-1.013] | 0.0050 | 8 | loss | 7.151e-03 | 7.054e-03 | 0.007 |
| `pythia70m_sparse80/decode_b1` | 0.941 [0.938-0.943] | 0.0050 | 8 | gain | 4.645e-03 | 4.926e-03 | -0.009 |
| `pythia70m_sparse80/prefill_b1` | 1.281 [1.254-1.303] | 0.0215 | 8 | loss | 9.103e-03 | 7.115e-03 | -0.001 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `pythia410m_sparse10/decode_b4` | 957.3 | - | 1603.4 | - | 0.5971 | 0.0200 |
| `pythia410m_sparse10/prefill_b4` | 1113.5 | - | 1750.6 | - | 0.6361 | 0.0200 |
| `pythia410m_sparse20/decode_b4` | 1078.9 | - | 1603.4 | - | 0.6729 | 0.0200 |
| `pythia410m_sparse20/prefill_b4` | 1235.1 | - | 1750.6 | - | 0.7055 | 0.0200 |
| `pythia410m_sparse80/decode_b4` | 1798.9 | - | 1603.4 | - | 1.1219 | 0.0200 |
| `pythia410m_sparse80/prefill_b4` | 1955.1 | - | 1750.6 | - | 1.1168 | 0.0200 |
| `pythia70m_sparse10/decode_b1` | 243.4 | 243.4 | 285.6 | 1.0000 | 0.8521 | 0.0200 |
| `pythia70m_sparse10/prefill_b1` | 265.4 | 265.4 | 306.5 | 1.0000 | 0.8659 | 0.0200 |
| `pythia70m_sparse80/decode_b1` | 296.2 | 296.2 | 285.6 | 1.0000 | 1.0370 | 0.0200 |
| `pythia70m_sparse80/prefill_b1` | 318.2 | 318.2 | 306.5 | 1.0000 | 1.0381 | 0.0200 |

## Coverage

Cells measured: 16 (B / A 4, B / dense 16); memory cells 10; cells of the design not measured: 0; cells without a figure: 0.

## Runs

- `ba` item, 4 cells, read for memory and time: `queue/nvidia/runs/publication-tower-20261216T194853Z.12.nvidia-llm-inference.ba_20261217T143229Z`
- `dense` item, 12 cells, read for memory and time: `queue/nvidia/runs/publication-tower-20261216T194853Z.13.nvidia-llm-inference.dense_20261217T144322Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
<!-- END HAND-WRITTEN: limits -->

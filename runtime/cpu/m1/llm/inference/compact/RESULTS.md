# Results — M1 CPU LLM inference (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../../RESULTS.md`](../../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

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
| `pythia70m_sparse10/decode_b1` | closed | 1.000 [0.998-1.002] | 0.0050 | 8 | no loss | 1.0032 (0.0200) within |
| `pythia70m_sparse10/prefill_b1` | closed | 0.998 [0.989-1.002] | 0.0095 | 8 | no loss | 1.0052 (0.0200) within |
| `pythia70m_sparse80/decode_b1` | closed | 1.001 [0.998-1.004] | 0.0050 | 8 | no loss | 0.9997 (0.0200) within |
| `pythia70m_sparse80/prefill_b1` | closed | 1.003 [0.998-1.014] | 0.0107 | 8 | no loss | 1.0044 (0.0200) within |

## B against dense, every cell measured

23 cells; `B / dense` median 1.168 [0.606-6.385]; statements: gain 10, loss 13. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `pythia410m_sparse10/decode_b1` | 0.606 [0.593-0.612] | 0.0500 | 6 | gain | 2.997e-02 | 4.948e-02 | 0.054 |
| `pythia410m_sparse10/decode_b4` | 0.617 [0.608-0.634] | 0.0500 | 6 | gain | 6.894e-02 | 1.115e-01 | -0.004 |
| `pythia410m_sparse10/prefill_b1` | 0.889 [0.861-0.908] | 0.0500 | 6 | gain | 1.943e-01 | 2.190e-01 | 0.075 |
| `pythia410m_sparse10/prefill_b4` | 1.277 [1.221-1.287] | 0.0500 | 6 | loss | 7.448e-01 | 5.851e-01 | 0.041 |
| `pythia410m_sparse20/decode_b1` | 0.690 [0.675-0.694] | 0.0500 | 6 | gain | 3.394e-02 | 4.905e-02 | 0.027 |
| `pythia410m_sparse20/decode_b4` | 0.696 [0.689-0.697] | 0.0500 | 6 | gain | 7.587e-02 | 1.117e-01 | 0.003 |
| `pythia410m_sparse20/prefill_b1` | 1.516 [1.456-1.579] | 0.0500 | 12 | loss | 3.122e-01 | 2.051e-01 | 0.035 |
| `pythia410m_sparse20/prefill_b4` | 2.008 [1.955-2.106] | 0.0500 | 6 | loss | 1.183e+00 | 5.852e-01 | 0.053 |
| `pythia410m_sparse30/decode_b1` | 0.772 [0.763-0.774] | 0.0500 | 6 | gain | 3.816e-02 | 4.916e-02 | 0.020 |
| `pythia410m_sparse30/decode_b4` | 0.771 [0.756-0.792] | 0.0500 | 6 | gain | 8.454e-02 | 1.073e-01 | 0.015 |
| `pythia410m_sparse30/prefill_b1` | 2.090 [1.997-2.190] | 0.0500 | 8 | loss | 4.268e-01 | 2.044e-01 | 0.044 |
| `pythia410m_sparse30/prefill_b4` | 2.850 [2.738-2.905] | 0.0500 | 6 | loss | 1.661e+00 | 5.762e-01 | 0.037 |
| `pythia410m_sparse50/decode_b1` | 0.908 [0.906-0.916] | 0.0500 | 6 | gain | 4.532e-02 | 4.951e-02 | 0.009 |
| `pythia410m_sparse50/prefill_b1` | 3.183 [3.083-3.340] | 0.0500 | 6 | loss | 6.384e-01 | 2.031e-01 | 0.034 |
| `pythia410m_sparse50/prefill_b4` | 4.339 [4.229-4.396] | 0.0500 | 6 | loss | 2.537e+00 | 5.874e-01 | 0.049 |
| `pythia410m_sparse80/decode_b1` | 1.168 [1.148-1.184] | 0.0500 | 6 | loss | 5.847e-02 | 4.903e-02 | -0.003 |
| `pythia410m_sparse80/decode_b4` | 1.214 [1.187-1.266] | 0.0500 | 6 | loss | 1.388e-01 | 1.087e-01 | 0.002 |
| `pythia410m_sparse80/prefill_b1` | 4.413 [4.247-4.612] | 0.0500 | 10 | loss | 9.114e-01 | 2.059e-01 | 0.074 |
| `pythia410m_sparse80/prefill_b4` | 6.385 [6.154-6.631] | 0.0500 | 10 | loss | 3.836e+00 | 5.979e-01 | 0.087 |
| `pythia70m_sparse10/decode_b1` | 0.810 [0.794-0.828] | 0.0500 | 8 | gain | 5.954e-03 | 7.336e-03 | -0.001 |
| `pythia70m_sparse10/prefill_b1` | 0.907 [0.873-0.925] | 0.0500 | 8 | gain | 2.652e-02 | 2.932e-02 | -0.006 |
| `pythia70m_sparse80/decode_b1` | 1.061 [1.056-1.074] | 0.0500 | 8 | loss | 8.341e-03 | 7.853e-03 | 0.065 |
| `pythia70m_sparse80/prefill_b1` | 2.340 [2.167-2.409] | 0.0800 | 8 | loss | 6.507e-02 | 2.846e-02 | 0.023 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `pythia410m_sparse10/decode_b4` | 1404.8 | - | 1828.0 | - | 0.7685 | 0.0253 |
| `pythia410m_sparse10/prefill_b4` | 1502.2 | - | 1912.9 | - | 0.7853 | 0.0253 |
| `pythia410m_sparse20/decode_b4` | 1532.4 | - | 1832.0 | - | 0.8365 | 0.0253 |
| `pythia410m_sparse20/prefill_b4` | 1669.3 | - | 1911.4 | - | 0.8733 | 0.0253 |
| `pythia410m_sparse30/decode_b4` | 1652.7 | - | 1827.5 | - | 0.9044 | 0.0253 |
| `pythia410m_sparse30/prefill_b4` | 1817.3 | - | 1912.2 | - | 0.9504 | 0.0253 |
| `pythia410m_sparse50/decode_b1` | 1844.4 | - | 1824.3 | - | 1.0110 | 0.0253 |
| `pythia410m_sparse50/prefill_b4` | 2037.0 | - | 1900.8 | - | 1.0717 | 0.0253 |
| `pythia410m_sparse80/decode_b4` | 2223.9 | - | 1827.7 | - | 1.2168 | 0.0253 |
| `pythia410m_sparse80/prefill_b4` | 2371.9 | - | 1905.4 | - | 1.2448 | 0.0253 |
| `pythia70m_sparse10/decode_b1` | 699.6 | 697.4 | 530.9 | 1.0032 | 1.3178 | 0.0200 |
| `pythia70m_sparse10/prefill_b1` | 720.9 | 717.2 | 553.3 | 1.0052 | 1.3029 | 0.0200 |
| `pythia70m_sparse80/decode_b1` | 747.7 | 747.9 | 524.6 | 0.9997 | 1.4252 | 0.0200 |
| `pythia70m_sparse80/prefill_b1` | 771.1 | 767.7 | 542.5 | 1.0044 | 1.4213 | 0.0200 |

## Coverage

Cells measured: 23 (B / A 4, B / dense 23); memory cells 14; cells of the design not measured: 13; cells without a figure: 0.

| Cell | why it has no figure |
|---|---|
| `pythia160m_sparse20/decode_b1` | cut by the design of the request (7 x 2 arms x 4.87 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.dens) |
| `pythia160m_sparse20/decode_b4` | cut by the design of the request (7 x 2 arms x 4.87 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.dens) |
| `pythia160m_sparse20/prefill_b1` | cut by the design of the request (7 x 2 arms x 4.87 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.dens) |
| `pythia160m_sparse20/prefill_b4` | cut by the design of the request (7 x 2 arms x 4.87 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.dens) |
| `pythia410m_sparse50/decode_b4` | cut by the design of the request (7 x 2 arms x 17.84 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.den) |
| `pythia410m_sparse70/decode_b1` | cut by the design of the request (7 x 2 arms x 21.83 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.den) |
| `pythia410m_sparse70/decode_b4` | cut by the design of the request (7 x 2 arms x 21.83 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.den) |
| `pythia410m_sparse70/prefill_b1` | cut by the design of the request (7 x 2 arms x 21.83 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.den) |
| `pythia410m_sparse70/prefill_b4` | cut by the design of the request (7 x 2 arms x 21.83 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.den) |
| `pythia70m_sparse20/decode_b1` | cut by the design of the request (7 x 2 arms x 3.85 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.dens) |
| `pythia70m_sparse20/decode_b4` | cut by the design of the request (7 x 2 arms x 3.85 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.dens) |
| `pythia70m_sparse20/prefill_b1` | cut by the design of the request (7 x 2 arms x 3.85 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.dens) |
| `pythia70m_sparse20/prefill_b4` | cut by the design of the request (7 x 2 arms x 3.85 s (smoke pubsmoke.20261216T172055Z.m1-cpu-llm-inference.1.dens) |

## Runs

- `ba` item, 4 cells, read for memory and time: `queue/m1-cpu/runs/publication-m1-20261216T194810Z.4.m1-cpu-llm-inference.ba_20261217T103217Z`
- `dense` item, 19 cells, read for memory and time: `queue/m1-cpu/runs/publication-m1-20261216T194810Z.5.m1-cpu-llm-inference.dense_20261217T104059Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../../RESULTS.md`](../../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
<!-- END HAND-WRITTEN: limits -->

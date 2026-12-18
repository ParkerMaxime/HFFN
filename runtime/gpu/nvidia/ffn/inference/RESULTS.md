# Results — Nvidia FFN inference (v3)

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
| `1024_4096_d010/N512` | closed | 1.001 [0.993-1.003] | 0.0078 | 8 | no loss | 1.0000 (0.0200) within |
| `512_2048_d010/N1` | closed | 0.996 [0.995-1.003] | 0.0067 | 8 | no loss | no memory cell |
| `512_2048_d010/N512` | closed | 1.002 [0.998-1.005] | 0.0050 | 8 | no loss | 1.0000 (0.0200) within |
| `512_2048_d075/N64` | closed | 1.000 [0.999-1.001] | 0.0050 | 8 | no loss | 1.0000 (0.0200) within |

## B against dense, every cell measured

40 cells; `B / dense` median 1.041 [0.288-5.515]; statements: gain 20, loss 20. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `1024_4096_d010/N1` | 0.288 [0.288-0.290] | 0.0050 | 6 | gain | 6.855e-05 | 2.343e-04 | 0.001 |
| `1024_4096_d010/N8` | 0.846 [0.840-0.850] | 0.0072 | 6 | gain | 2.256e-04 | 2.645e-04 | -0.008 |
| `1024_4096_d010/N64` | 0.720 [0.714-0.722] | 0.0081 | 6 | gain | 3.637e-04 | 5.062e-04 | -0.002 |
| `1024_4096_d010/N512` | 0.755 [0.742-0.765] | 0.0173 | 8 | gain | 2.515e-03 | 3.329e-03 | -0.001 |
| `256_1024_d010/N1` | 0.697 [0.678-0.703] | 0.0290 | 6 | gain | 5.958e-05 | 8.518e-05 | -0.004 |
| `256_1024_d010/N8` | 0.985 [0.982-0.995] | 0.0098 | 6 | gain | 8.416e-05 | 8.502e-05 | 0.003 |
| `256_1024_d010/N64` | 0.876 [0.870-0.881] | 0.0074 | 6 | gain | 8.509e-05 | 9.752e-05 | 0.002 |
| `256_1024_d010/N512` | 0.790 [0.787-0.793] | 0.0050 | 6 | gain | 1.867e-04 | 2.349e-04 | 0.005 |
| `512_2048/N1` | 0.628 [0.619-0.634] | 0.0137 | 6 | gain | 6.060e-05 | 9.454e-05 | 0.009 |
| `512_2048/N8` | 2.240 [2.205-2.255] | 0.0159 | 6 | loss | 2.224e-04 | 1.010e-04 | 0.002 |
| `512_2048/N64` | 1.552 [1.528-1.571] | 0.0157 | 6 | loss | 2.782e-04 | 1.801e-04 | 0.005 |
| `512_2048/N512` | 1.451 [1.438-1.464] | 0.0095 | 6 | loss | 1.293e-03 | 8.991e-04 | -0.001 |
| `512_2048_d005/N1` | 0.624 [0.622-0.641] | 0.0265 | 6 | gain | 6.040e-05 | 9.370e-05 | -0.010 |
| `512_2048_d005/N8` | 0.836 [0.828-0.843] | 0.0093 | 6 | gain | 8.416e-05 | 9.975e-05 | -0.003 |
| `512_2048_d005/N64` | 0.550 [0.546-0.552] | 0.0056 | 6 | gain | 9.899e-05 | 1.781e-04 | -0.001 |
| `512_2048_d005/N512` | 0.424 [0.424-0.426] | 0.0050 | 6 | gain | 3.727e-04 | 8.825e-04 | -0.000 |
| `512_2048_d010/N1` | 0.623 [0.607-0.647] | 0.0374 | 8 | gain | 6.023e-05 | 9.411e-05 | 0.013 |
| `512_2048_d010/N8` | 0.973 [0.957-0.981] | 0.0172 | 6 | gain | 1.028e-04 | 9.984e-05 | -0.003 |
| `512_2048_d010/N64` | 0.776 [0.770-0.778] | 0.0070 | 6 | gain | 1.385e-04 | 1.844e-04 | -0.001 |
| `512_2048_d010/N512` | 0.696 [0.691-0.698] | 0.0072 | 8 | gain | 6.162e-04 | 8.854e-04 | 0.005 |
| `512_2048_d020/N1` | 0.629 [0.625-0.642] | 0.0216 | 6 | gain | 6.084e-05 | 9.473e-05 | -0.006 |
| `512_2048_d020/N8` | 1.679 [1.668-1.685] | 0.0064 | 6 | loss | 1.656e-04 | 9.970e-05 | -0.009 |
| `512_2048_d020/N64` | 1.185 [1.180-1.196] | 0.0089 | 6 | loss | 2.095e-04 | 1.776e-04 | -0.005 |
| `512_2048_d020/N512` | 1.146 [1.140-1.151] | 0.0050 | 6 | loss | 1.012e-03 | 8.854e-04 | -0.005 |
| `512_2048_d050/N1` | 0.773 [0.769-0.789] | 0.0206 | 6 | gain | 7.324e-05 | 9.421e-05 | -0.003 |
| `512_2048_d050/N8` | 3.314 [3.299-3.326] | 0.0050 | 6 | loss | 3.267e-04 | 1.000e-04 | -0.003 |
| `512_2048_d050/N64` | 2.340 [2.337-2.353] | 0.0055 | 6 | loss | 4.164e-04 | 1.789e-04 | -0.001 |
| `512_2048_d050/N512` | 2.107 [2.103-2.111] | 0.0050 | 6 | loss | 1.865e-03 | 8.887e-04 | -0.005 |
| `512_2048_d075/N1` | 0.975 [0.969-0.986] | 0.0112 | 6 | gain | 9.152e-05 | 9.484e-05 | -0.004 |
| `512_2048_d075/N8` | 4.605 [4.566-4.649] | 0.0095 | 6 | loss | 4.597e-04 | 1.003e-04 | -0.004 |
| `512_2048_d075/N64` | 3.307 [3.295-3.324] | 0.0051 | 8 | loss | 5.899e-04 | 1.781e-04 | -0.002 |
| `512_2048_d075/N512` | 3.048 [3.037-3.052] | 0.0050 | 6 | loss | 2.701e-03 | 8.902e-04 | 0.002 |
| `512_2048_d090/N1` | 1.097 [1.080-1.126] | 0.0266 | 6 | loss | 1.030e-04 | 9.455e-05 | -0.005 |
| `512_2048_d090/N8` | 5.383 [5.292-5.485] | 0.0188 | 6 | loss | 5.380e-04 | 1.007e-04 | -0.002 |
| `512_2048_d090/N64` | 3.866 [3.797-3.890] | 0.0181 | 6 | loss | 6.888e-04 | 1.789e-04 | -0.002 |
| `512_2048_d090/N512` | 3.609 [3.587-3.613] | 0.0063 | 6 | loss | 3.198e-03 | 8.904e-04 | 0.006 |
| `512_2048_d100/N1` | 1.154 [1.141-1.168] | 0.0120 | 6 | loss | 1.073e-04 | 9.371e-05 | 0.011 |
| `512_2048_d100/N8` | 5.515 [5.462-5.552] | 0.0097 | 6 | loss | 5.463e-04 | 1.002e-04 | 0.009 |
| `512_2048_d100/N64` | 4.430 [4.425-4.438] | 0.0050 | 6 | loss | 7.857e-04 | 1.785e-04 | 0.003 |
| `512_2048_d100/N512` | 4.301 [4.297-4.307] | 0.0050 | 6 | loss | 3.819e-03 | 8.870e-04 | 0.004 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `1024_4096_d010/N512` | 18.9 | 18.9 | 58.1 | 1.0000 | 0.3245 | 0.0200 |
| `256_1024_d010/N512` | 3.8 | - | 14.6 | - | 0.2609 | 0.0200 |
| `512_2048/N512` | 10.6 | - | 25.1 | - | 0.4229 | 0.0200 |
| `512_2048_d005/N512` | 7.6 | - | 25.1 | - | 0.3037 | 0.0200 |
| `512_2048_d010/N512` | 8.2 | 8.2 | 25.1 | 1.0000 | 0.3275 | 0.0200 |
| `512_2048_d020/N512` | 9.4 | - | 25.1 | - | 0.3753 | 0.0200 |
| `512_2048_d050/N512` | 13.0 | - | 25.1 | - | 0.5186 | 0.0200 |
| `512_2048_d075/N64` | 9.9 | 9.9 | 17.3 | 1.0000 | 0.5741 | 0.0200 |
| `512_2048_d090/N512` | 17.8 | - | 25.1 | - | 0.7096 | 0.0200 |
| `512_2048_d100/N512` | 19.0 | - | 25.1 | - | 0.7572 | 0.0200 |

## Coverage

Cells measured: 40 (B / A 4, B / dense 40); memory cells 10; cells of the design not measured: 0; cells without a figure: 0.

## Runs

- `ba` item, 4 cells, read for memory and time: `queue/nvidia/runs/publication-tower-20261216T194853Z.8.nvidia-ffn-inference.ba_20261217T135428Z`
- `dense` item, 36 cells, read for memory and time: `queue/nvidia/runs/publication-tower-20261216T194853Z.9.nvidia-ffn-inference.dense_20261217T135952Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
<!-- END HAND-WRITTEN: limits -->

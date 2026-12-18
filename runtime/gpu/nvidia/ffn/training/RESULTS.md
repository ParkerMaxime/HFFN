# Results — Nvidia FFN training (v3)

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
| `1024_4096_d010/N512` | closed | 0.999 [0.983-1.011] | 0.0155 | 20 | no loss | 1.0000 (0.0200) within |
| `512_2048_d010/N1` | closed | 1.001 [1.000-1.002] | 0.0050 | 8 | no loss | no memory cell |
| `512_2048_d010/N512` | closed | 0.999 [0.987-1.002] | 0.0116 | 8 | no loss | 1.0000 (0.0200) within |
| `512_2048_d075/N64` | closed | 0.998 [0.996-1.004] | 0.0060 | 8 | no loss | 1.0000 (0.0200) within |

## B against dense, every cell measured

40 cells; `B / dense` median 1.023 [0.272-4.519]; statements: gain 20, loss 20. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `1024_4096_d010/N1` | 0.379 [0.378-0.379] | 0.0050 | 6 | gain | 1.295e-03 | 3.438e-03 | -0.003 |
| `1024_4096_d010/N8` | 0.406 [0.405-0.407] | 0.0050 | 6 | gain | 1.409e-03 | 3.484e-03 | -0.002 |
| `1024_4096_d010/N64` | 0.417 [0.416-0.419] | 0.0050 | 6 | gain | 1.632e-03 | 3.940e-03 | -0.004 |
| `1024_4096_d010/N512` | 0.863 [0.858-0.866] | 0.0089 | 20 | gain | 8.302e-03 | 9.651e-03 | -0.005 |
| `256_1024_d010/N1` | 0.281 [0.276-0.293] | 0.0457 | 16 | gain | 2.470e-04 | 8.304e-04 | -0.022 |
| `256_1024_d010/N8` | 0.273 [0.269-0.282] | 0.0309 | 6 | gain | 2.465e-04 | 8.386e-04 | -0.054 |
| `256_1024_d010/N64` | 0.279 [0.275-0.282] | 0.0134 | 6 | gain | 2.564e-04 | 8.515e-04 | -0.030 |
| `256_1024_d010/N512` | 0.662 [0.636-0.672] | 0.0413 | 6 | gain | 5.593e-04 | 8.526e-04 | -0.004 |
| `512_2048/N1` | 0.977 [0.972-0.991] | 0.0146 | 6 | gain | 1.116e-03 | 1.138e-03 | -0.008 |
| `512_2048/N8` | 1.068 [1.058-1.074] | 0.0100 | 6 | loss | 1.211e-03 | 1.139e-03 | -0.000 |
| `512_2048/N64` | 1.116 [1.110-1.122] | 0.0053 | 6 | loss | 1.318e-03 | 1.180e-03 | -0.002 |
| `512_2048/N512` | 1.758 [1.757-1.771] | 0.0075 | 6 | loss | 4.727e-03 | 2.716e-03 | -0.001 |
| `512_2048_d005/N1` | 0.275 [0.272-0.276] | 0.0088 | 6 | gain | 3.138e-04 | 1.136e-03 | 0.009 |
| `512_2048_d005/N8` | 0.272 [0.270-0.274] | 0.0083 | 6 | gain | 3.088e-04 | 1.139e-03 | -0.001 |
| `512_2048_d005/N64` | 0.278 [0.276-0.281] | 0.0113 | 6 | gain | 3.286e-04 | 1.176e-03 | 0.004 |
| `512_2048_d005/N512` | 0.434 [0.432-0.437] | 0.0071 | 6 | gain | 1.170e-03 | 2.708e-03 | -0.000 |
| `512_2048_d010/N1` | 0.416 [0.412-0.419] | 0.0096 | 8 | gain | 4.750e-04 | 1.143e-03 | -0.003 |
| `512_2048_d010/N8` | 0.415 [0.412-0.420] | 0.0120 | 6 | gain | 5.231e-04 | 1.140e-03 | 0.011 |
| `512_2048_d010/N64` | 0.435 [0.433-0.436] | 0.0050 | 6 | gain | 5.124e-04 | 1.182e-03 | 0.006 |
| `512_2048_d010/N512` | 0.762 [0.753-0.764] | 0.0113 | 8 | gain | 2.044e-03 | 2.710e-03 | -0.004 |
| `512_2048_d020/N1` | 0.702 [0.692-0.703] | 0.0136 | 6 | gain | 7.996e-04 | 1.141e-03 | -0.000 |
| `512_2048_d020/N8` | 0.738 [0.731-0.742] | 0.0095 | 6 | gain | 8.432e-04 | 1.143e-03 | -0.002 |
| `512_2048_d020/N64` | 0.782 [0.780-0.784] | 0.0050 | 6 | gain | 9.257e-04 | 1.183e-03 | -0.003 |
| `512_2048_d020/N512` | 1.334 [1.333-1.336] | 0.0050 | 6 | loss | 3.568e-03 | 2.708e-03 | -0.000 |
| `512_2048_d050/N1` | 1.542 [1.533-1.552] | 0.0065 | 6 | loss | 1.757e-03 | 1.142e-03 | 0.001 |
| `512_2048_d050/N8` | 1.717 [1.702-1.720] | 0.0087 | 6 | loss | 1.953e-03 | 1.144e-03 | -0.004 |
| `512_2048_d050/N64` | 1.792 [1.780-1.803] | 0.0064 | 6 | loss | 2.102e-03 | 1.180e-03 | -0.002 |
| `512_2048_d050/N512` | 2.578 [2.564-2.589] | 0.0055 | 6 | loss | 6.957e-03 | 2.710e-03 | 0.001 |
| `512_2048_d075/N1` | 2.216 [2.176-2.245] | 0.0186 | 6 | loss | 2.528e-03 | 1.143e-03 | -0.004 |
| `512_2048_d075/N8` | 2.493 [2.469-2.527] | 0.0136 | 6 | loss | 2.856e-03 | 1.141e-03 | -0.004 |
| `512_2048_d075/N64` | 2.595 [2.572-2.607] | 0.0088 | 8 | loss | 3.062e-03 | 1.183e-03 | -0.001 |
| `512_2048_d075/N512` | 3.387 [3.380-3.393] | 0.0050 | 6 | loss | 9.191e-03 | 2.709e-03 | 0.001 |
| `512_2048_d090/N1` | 2.639 [2.600-2.648] | 0.0152 | 6 | loss | 3.020e-03 | 1.141e-03 | -0.005 |
| `512_2048_d090/N8` | 3.000 [2.940-3.014] | 0.0205 | 6 | loss | 3.425e-03 | 1.143e-03 | -0.006 |
| `512_2048_d090/N64` | 3.059 [3.048-3.074] | 0.0050 | 6 | loss | 3.609e-03 | 1.182e-03 | -0.006 |
| `512_2048_d090/N512` | 3.725 [3.716-3.734] | 0.0050 | 6 | loss | 1.007e-02 | 2.713e-03 | -0.001 |
| `512_2048_d100/N1` | 2.962 [2.959-2.984] | 0.0072 | 6 | loss | 3.370e-03 | 1.137e-03 | -0.003 |
| `512_2048_d100/N8` | 3.355 [3.335-3.388] | 0.0098 | 6 | loss | 3.808e-03 | 1.135e-03 | -0.008 |
| `512_2048_d100/N64` | 3.541 [3.528-3.547] | 0.0050 | 6 | loss | 4.140e-03 | 1.175e-03 | -0.006 |
| `512_2048_d100/N512` | 4.519 [4.495-4.526] | 0.0053 | 6 | loss | 1.215e-02 | 2.703e-03 | -0.004 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `1024_4096_d010/N512` | 81.3 | 81.3 | 235.2 | 1.0000 | 0.3459 | 0.0200 |
| `256_1024_d010/N512` | 11.9 | - | 36.6 | - | 0.3244 | 0.0200 |
| `512_2048/N512` | 52.5 | - | 84.9 | - | 0.6180 | 0.0200 |
| `512_2048_d005/N512` | 23.7 | - | 76.9 | - | 0.3087 | 0.0200 |
| `512_2048_d010/N512` | 29.3 | 29.3 | 78.5 | 1.0000 | 0.3735 | 0.0200 |
| `512_2048_d020/N512` | 40.5 | - | 81.7 | - | 0.4962 | 0.0200 |
| `512_2048_d050/N512` | 74.2 | - | 91.3 | - | 0.8122 | 0.0200 |
| `512_2048_d075/N64` | 100.4 | 100.4 | 86.2 | 1.0000 | 1.1650 | 0.0200 |
| `512_2048_d090/N512` | 119.7 | - | 105.6 | - | 1.1334 | 0.0200 |
| `512_2048_d100/N512` | 130.1 | - | 107.3 | - | 1.2129 | 0.0200 |

## Coverage

Cells measured: 40 (B / A 4, B / dense 40); memory cells 10; cells of the design not measured: 0; cells without a figure: 0.

## Runs

- `ba` item, 4 cells, read for memory and time: `queue/nvidia/runs/publication-tower-20261216T194853Z.10.nvidia-ffn-training.ba_20261217T140956Z`
- `dense` item, 36 cells, read for memory and time: `queue/nvidia/runs/publication-tower-20261216T194853Z.11.nvidia-ffn-training.dense_20261217T141735Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
<!-- END HAND-WRITTEN: limits -->

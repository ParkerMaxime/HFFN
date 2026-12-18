# Results — x86 FFN training (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

Machine: the pc-gamer tower (Intel i5-9400F, 6 cores) of the local network. Arms, in the same processes: **B** (this version), **A** (the previous published version, v2), **copy** (an independent copy of B, the control of the noise) and **dense** (the leaf's fixed-support masked dense control). `B / A` below 1 means B is faster (or uses less memory) than A; `B / dense` below 1 means B is faster than the dense control. A statement of gain or loss is made only beyond `delta`, the noise band of that arm and cell (memory: beyond `max(2 %, mu)`).

The items of this leaf ran under the pause after the dense arm that the x86 machine declares (0.05 s, untimed). The figures are those of the second run of the two items (`candidate_v3_r4`); the first run, before the pause, is kept as a record and not read.
<!-- END HAND-WRITTEN: introduction -->

## Figures

![B / dense, every cell, by export](figures/b_over_dense.png)
![B / dense, map of the grid](figures/b_over_dense_map.png)
![B / A on the frozen cells](figures/b_over_a.png)
![memory ratios](figures/memory.png)

## B against A on the frozen cells

| Cell | status | B / A [interval] | delta | n | time reading | memory B / A (threshold) |
|---|---|---|---|---|---|---|
| `1024_4096_d010/N512` | closed | 1.001 [0.978-1.017] | 0.0235 | 16 | no loss | 0.9999 (0.0200) within |
| `512_2048_d010/N8` | not_resolved_at_bound | 0.985 [0.955-1.013] | 0.0305 | 16 | not within the 2 % band | no memory cell |
| `512_2048_d010/N512` | closed | 0.993 [0.979-0.998] | 0.0142 | 8 | no loss | 0.9999 (0.0200) within |
| `512_2048_d075/N64` | closed | 1.003 [0.994-1.012] | 0.0089 | 12 | no loss | 1.0001 (0.0200) within |

## B against dense, every cell measured

40 cells; `B / dense` median 0.335 [0.049-3.810]; statements: gain 8, loss 5, not within the 2 % band 27. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `1024_4096_d010/N1` | 0.070 [0.064-0.071] | 0.0892 | 8 | not within the 2 % band | 3.589e-03 | 5.330e-02 | 0.006 |
| `1024_4096_d010/N8` | 0.065 [0.059-0.068] | 0.0987 | 8 | not within the 2 % band | 3.477e-03 | 5.458e-02 | 0.021 |
| `1024_4096_d010/N64` | 0.133 [0.120-0.134] | 0.1047 | 8 | not within the 2 % band | 8.200e-03 | 6.331e-02 | -0.004 |
| `1024_4096_d010/N512` | 0.445 [0.436-0.460] | 0.0350 | 16 | gain | 6.047e-02 | 1.353e-01 | -0.010 |
| `256_1024_d010/N1` | 0.095 [0.094-0.136] | 0.4317 | 8 | not within the 2 % band | 3.559e-04 | 3.679e-03 | 0.029 |
| `256_1024_d010/N8` | 0.125 [0.114-0.167] | 0.3391 | 8 | not within the 2 % band | 3.628e-04 | 3.769e-03 | 0.029 |
| `256_1024_d010/N64` | 0.273 [0.260-0.339] | 0.2414 | 8 | not within the 2 % band | 1.296e-03 | 4.476e-03 | -0.023 |
| `256_1024_d010/N512` | 0.612 [0.562-0.701] | 0.1437 | 8 | not within the 2 % band | 6.030e-03 | 9.945e-03 | 0.008 |
| `512_2048/N1` | 0.182 [0.166-0.230] | 0.2668 | 8 | not within the 2 % band | 2.514e-03 | 1.415e-02 | 0.009 |
| `512_2048/N8` | 0.166 [0.151-0.188] | 0.1327 | 8 | not within the 2 % band | 2.295e-03 | 1.449e-02 | 0.000 |
| `512_2048/N64` | 0.326 [0.300-0.333] | 0.0847 | 8 | not within the 2 % band | 5.387e-03 | 1.670e-02 | -0.003 |
| `512_2048/N512` | 1.063 [1.034-1.100] | 0.0354 | 6 | loss | 3.612e-02 | 3.462e-02 | 0.001 |
| `512_2048_d005/N1` | 0.049 [0.045-0.064] | 0.2969 | 8 | not within the 2 % band | 6.355e-04 | 1.399e-02 | 0.009 |
| `512_2048_d005/N8` | 0.055 [0.047-0.062] | 0.1865 | 8 | not within the 2 % band | 5.906e-04 | 1.385e-02 | 0.058 |
| `512_2048_d005/N64` | 0.109 [0.102-0.110] | 0.0680 | 8 | not within the 2 % band | 1.720e-03 | 1.612e-02 | -0.011 |
| `512_2048_d005/N512` | 0.345 [0.333-0.359] | 0.0405 | 6 | gain | 1.149e-02 | 3.401e-02 | -0.008 |
| `512_2048_d010/N1` | 0.069 [0.066-0.073] | 0.0522 | 8 | not within the 2 % band | 9.962e-04 | 1.421e-02 | 0.000 |
| `512_2048_d010/N8` | 0.072 [0.069-0.078] | 0.0813 | 16 | not within the 2 % band | 9.150e-04 | 1.524e-02 | -0.019 |
| `512_2048_d010/N64` | 0.149 [0.141-0.159] | 0.0645 | 8 | not within the 2 % band | 2.427e-03 | 1.693e-02 | 0.009 |
| `512_2048_d010/N512` | 0.497 [0.475-0.505] | 0.0465 | 8 | gain | 1.662e-02 | 3.382e-02 | -0.005 |
| `512_2048_d020/N1` | 0.126 [0.115-0.127] | 0.0914 | 8 | not within the 2 % band | 1.729e-03 | 1.391e-02 | -0.003 |
| `512_2048_d020/N8` | 0.149 [0.123-0.155] | 0.2067 | 8 | not within the 2 % band | 2.464e-03 | 1.433e-02 | -0.019 |
| `512_2048_d020/N64` | 0.245 [0.219-0.248] | 0.1193 | 8 | not within the 2 % band | 3.917e-03 | 1.642e-02 | 0.009 |
| `512_2048_d020/N512` | 0.739 [0.721-0.763] | 0.0322 | 6 | gain | 2.570e-02 | 3.473e-02 | 0.003 |
| `512_2048_d050/N1` | 0.298 [0.275-0.377] | 0.2637 | 8 | not within the 2 % band | 4.243e-03 | 1.448e-02 | -0.004 |
| `512_2048_d050/N8` | 0.263 [0.240-0.264] | 0.0949 | 8 | not within the 2 % band | 3.830e-03 | 1.482e-02 | 0.008 |
| `512_2048_d050/N64` | 0.481 [0.436-0.490] | 0.1042 | 8 | not within the 2 % band | 8.153e-03 | 1.704e-02 | -0.010 |
| `512_2048_d050/N512` | 1.690 [1.616-1.766] | 0.0459 | 6 | loss | 5.822e-02 | 3.490e-02 | -0.002 |
| `512_2048_d075/N1` | 0.492 [0.489-0.628] | 0.2758 | 8 | not within the 2 % band | 6.489e-03 | 1.320e-02 | -0.002 |
| `512_2048_d075/N8` | 0.414 [0.410-0.418] | 0.0097 | 6 | gain | 5.582e-03 | 1.357e-02 | -0.001 |
| `512_2048_d075/N64` | 0.730 [0.723-0.736] | 0.0092 | 12 | gain | 1.147e-02 | 1.561e-02 | 0.011 |
| `512_2048_d075/N512` | 2.613 [2.503-2.657] | 0.0442 | 6 | loss | 8.550e-02 | 3.289e-02 | -0.006 |
| `512_2048_d090/N1` | 0.658 [0.650-0.875] | 0.3295 | 8 | not within the 2 % band | 7.937e-03 | 1.200e-02 | 0.005 |
| `512_2048_d090/N8` | 0.538 [0.531-0.707] | 0.3134 | 8 | not within the 2 % band | 6.651e-03 | 1.237e-02 | 0.001 |
| `512_2048_d090/N64` | 0.934 [0.906-0.964] | 0.0326 | 6 | gain | 1.357e-02 | 1.455e-02 | -0.027 |
| `512_2048_d090/N512` | 3.148 [3.064-3.291] | 0.0456 | 6 | loss | 9.978e-02 | 3.141e-02 | -0.011 |
| `512_2048_d100/N1` | 0.859 [0.846-1.128] | 0.3129 | 8 | not within the 2 % band | 9.243e-03 | 1.076e-02 | -0.006 |
| `512_2048_d100/N8` | 0.711 [0.704-0.725] | 0.0192 | 6 | gain | 7.855e-03 | 1.107e-02 | -0.003 |
| `512_2048_d100/N64` | 1.273 [1.224-1.297] | 0.0398 | 6 | loss | 1.681e-02 | 1.329e-02 | 0.009 |
| `512_2048_d100/N512` | 3.810 [3.473-4.044] | 0.0972 | 8 | not within the 2 % band | 1.192e-01 | 3.075e-02 | -0.012 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `1024_4096_d010/N512` | 678.5 | 678.5 | 1248.6 | 0.9999 | 0.5434 | 0.0200 |
| `256_1024_d010/N512` | 537.9 | - | 894.6 | - | 0.6012 | 0.0200 |
| `512_2048/N512` | 584.0 | - | 988.9 | - | 0.5905 | 0.0200 |
| `512_2048_d005/N512` | 562.2 | - | 968.7 | - | 0.5803 | 0.0200 |
| `512_2048_d010/N512` | 568.0 | 568.0 | 971.6 | 0.9999 | 0.5846 | 0.0200 |
| `512_2048_d020/N512` | 576.9 | - | 978.8 | - | 0.5894 | 0.0200 |
| `512_2048_d050/N512` | 603.9 | - | 999.6 | - | 0.6042 | 0.0200 |
| `512_2048_d075/N64` | 609.4 | 609.3 | 988.5 | 1.0001 | 0.6164 | 0.0200 |
| `512_2048_d090/N512` | 637.8 | - | 1016.3 | - | 0.6276 | 0.0200 |
| `512_2048_d100/N512` | 648.4 | - | 1021.8 | - | 0.6345 | 0.0200 |

## Coverage

Cells measured: 40 (B / A 4, B / dense 40); memory cells 10; cells of the design not measured: 0; cells without a figure: 0.

## Runs

- `ba` item, 4 cells, read for memory and time: `queue/x86/runs/publication-tower-r4-ba-20261218T1500Z.1.x86-ffn-training.ba_20261218T154537Z`
- `dense` item, 36 cells, read for memory and time: `queue/x86/runs/publication-tower-r4-dense-20261218T1500Z.1.x86-ffn-training.dense_20261218T171755Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
- `512_2048_d010/N8` did not close within the 2 % band at its bound: B / A 0.985 [0.955-1.013], delta 0.0305, n 16. It states no gain and no bound; the no-loss reading holds at its measured delta.
- 27 of the 40 B / dense cells are marked *not within the 2 % band*: their figures are reported with their intervals and state no gain and no bound.
<!-- END HAND-WRITTEN: limits -->

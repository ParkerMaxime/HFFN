# Results — x86 FFN inference (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

Machine: the pc-gamer tower (Intel i5-9400F, 6 cores) of the local network. Arms, in the same processes: **B** (this version), **A** (the previous published version, v2), **copy** (an independent copy of B, the control of the noise) and **dense** (the leaf's fixed-support masked dense control). `B / A` below 1 means B is faster (or uses less memory) than A; `B / dense` below 1 means B is faster than the dense control. A statement of gain or loss is made only beyond `delta`, the noise band of that arm and cell (memory: beyond `max(2 %, mu)`).

The items of this leaf ran under the pause after the dense arm that the x86 machine declares (0.05 s, untimed, after each priming or timed sample of a dense arm): without it a dense sample slowed the windows after it by up to 3.5x on the small-`N` cells. The figures are those of the second run of the two items (`candidate_v3_r4`); the first run, before the pause, is kept as a record and not read.
<!-- END HAND-WRITTEN: introduction -->

## Figures

![B / dense, every cell, by export](figures/b_over_dense.png)
![B / dense, map of the grid](figures/b_over_dense_map.png)
![B / A on the frozen cells](figures/b_over_a.png)
![memory ratios](figures/memory.png)

## B against A on the frozen cells

| Cell | status | B / A [interval] | delta | n | time reading | memory B / A (threshold) |
|---|---|---|---|---|---|---|
| `1024_4096_d010/N512` | closed | 0.995 [0.989-1.010] | 0.0146 | 36 | no loss | 0.9998 (0.0200) within |
| `512_2048_d010/N4` | not_resolved | 0.979 [0.943-0.990] | 0.0388 | 40 | not within the 2 % band | no memory cell |
| `512_2048_d010/N512` | closed | 0.999 [0.994-1.005] | 0.0058 | 12 | no loss | 0.9997 (0.0200) within |
| `512_2048_d075/N64` | closed | 0.997 [0.995-1.000] | 0.0050 | 12 | no loss | 0.9998 (0.0200) within |

## B against dense, every cell measured

41 cells; `B / dense` median 0.612 [0.141-5.273]; statements: gain 14, loss 9, not within the 2 % band 18. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `1024_4096_d010/N1` | 0.145 [0.142-0.149] | 0.0250 | 6 | gain | 1.264e-04 | 8.840e-04 | -0.000 |
| `1024_4096_d010/N8` | 0.153 [0.150-0.158] | 0.0280 | 6 | gain | 2.689e-04 | 1.785e-03 | -0.000 |
| `1024_4096_d010/N64` | 0.236 [0.234-0.243] | 0.0275 | 6 | gain | 1.357e-03 | 5.968e-03 | -0.028 |
| `1024_4096_d010/N512` | 0.464 [0.460-0.471] | 0.0163 | 36 | gain | 1.497e-02 | 3.245e-02 | -0.005 |
| `256_1024_d010/N1` | 0.511 [0.347-0.556] | 0.4718 | 8 | not within the 2 % band | 3.446e-05 | 7.054e-05 | -0.211 |
| `256_1024_d010/N8` | 0.542 [0.521-0.550] | 0.0419 | 6 | gain | 6.569e-05 | 1.175e-04 | -0.002 |
| `256_1024_d010/N64` | 0.243 [0.235-0.253] | 0.0431 | 6 | gain | 8.736e-05 | 3.688e-04 | -0.019 |
| `256_1024_d010/N512` | 0.316 [0.312-0.317] | 0.0115 | 6 | gain | 7.897e-04 | 2.557e-03 | -0.011 |
| `512_2048/N1` | 0.612 [0.509-0.663] | 0.2030 | 8 | not within the 2 % band | 9.163e-05 | 1.534e-04 | 0.005 |
| `512_2048/N8` | 0.661 [0.607-0.683] | 0.0894 | 8 | not within the 2 % band | 1.968e-04 | 2.940e-04 | -0.002 |
| `512_2048/N64` | 0.663 [0.654-0.670] | 0.0151 | 6 | gain | 8.695e-04 | 1.307e-03 | -0.003 |
| `512_2048/N512` | 1.262 [1.241-1.275] | 0.0171 | 6 | loss | 1.082e-02 | 8.604e-03 | -0.006 |
| `512_2048_d005/N1` | 0.414 [0.342-0.489] | 0.2131 | 8 | not within the 2 % band | 7.207e-05 | 1.533e-04 | -0.081 |
| `512_2048_d005/N8` | 0.247 [0.234-0.263] | 0.0663 | 8 | not within the 2 % band | 7.700e-05 | 3.180e-04 | 0.033 |
| `512_2048_d005/N64` | 0.141 [0.138-0.143] | 0.0231 | 6 | gain | 1.793e-04 | 1.302e-03 | -0.011 |
| `512_2048_d005/N512` | 0.202 [0.200-0.206] | 0.0202 | 6 | gain | 1.695e-03 | 8.612e-03 | -0.022 |
| `512_2048_d010/N1` | 0.356 [0.305-0.508] | 0.4276 | 8 | not within the 2 % band | 5.046e-05 | 1.485e-04 | 0.031 |
| `512_2048_d010/N4` | 0.365 [0.347-0.383] | 0.0530 | 40 | not within the 2 % band | 8.594e-05 | 2.487e-04 | 0.064 |
| `512_2048_d010/N8` | 0.283 [0.246-0.312] | 0.1491 | 8 | not within the 2 % band | 8.427e-05 | 2.981e-04 | 0.036 |
| `512_2048_d010/N64` | 0.232 [0.230-0.235] | 0.0148 | 6 | gain | 2.981e-04 | 1.302e-03 | 0.008 |
| `512_2048_d010/N512` | 0.402 [0.389-0.405] | 0.0328 | 12 | gain | 3.340e-03 | 8.634e-03 | -0.001 |
| `512_2048_d020/N1` | 0.453 [0.419-0.492] | 0.0858 | 8 | not within the 2 % band | 6.749e-05 | 1.569e-04 | -0.016 |
| `512_2048_d020/N8` | 0.476 [0.461-0.490] | 0.0331 | 6 | gain | 1.408e-04 | 2.958e-04 | 0.011 |
| `512_2048_d020/N64` | 0.437 [0.429-0.477] | 0.0898 | 8 | not within the 2 % band | 5.718e-04 | 1.304e-03 | -0.004 |
| `512_2048_d020/N512` | 0.815 [0.802-0.833] | 0.0225 | 6 | gain | 6.955e-03 | 8.589e-03 | 0.025 |
| `512_2048_d050/N1` | 0.958 [0.822-1.122] | 0.1712 | 8 | not within the 2 % band | 1.411e-04 | 1.453e-04 | -0.015 |
| `512_2048_d050/N8` | 0.988 [0.853-1.071] | 0.1585 | 8 | not within the 2 % band | 3.170e-04 | 3.209e-04 | -0.004 |
| `512_2048_d050/N64` | 1.082 [1.065-1.095] | 0.0161 | 6 | loss | 1.433e-03 | 1.284e-03 | 0.005 |
| `512_2048_d050/N512` | 2.198 [2.169-2.592] | 0.1792 | 8 | not within the 2 % band | 1.882e-02 | 8.569e-03 | 0.005 |
| `512_2048_d075/N1` | 1.413 [1.198-1.605] | 0.1794 | 8 | not within the 2 % band | 2.137e-04 | 1.455e-04 | -0.017 |
| `512_2048_d075/N8` | 1.496 [1.355-1.583] | 0.1040 | 8 | not within the 2 % band | 4.717e-04 | 3.057e-04 | -0.000 |
| `512_2048_d075/N64` | 1.394 [1.318-1.416] | 0.0581 | 12 | loss | 1.881e-03 | 1.298e-03 | -0.005 |
| `512_2048_d075/N512` | 3.947 [3.875-3.996] | 0.0185 | 6 | loss | 2.870e-02 | 7.133e-03 | -0.002 |
| `512_2048_d090/N1` | 1.610 [1.436-1.955] | 0.2140 | 8 | not within the 2 % band | 2.616e-04 | 1.536e-04 | 0.002 |
| `512_2048_d090/N8` | 1.755 [1.685-1.826] | 0.0413 | 6 | loss | 5.664e-04 | 2.964e-04 | 0.004 |
| `512_2048_d090/N64` | 1.524 [1.516-1.544] | 0.0132 | 6 | loss | 2.059e-03 | 1.292e-03 | 0.001 |
| `512_2048_d090/N512` | 4.765 [4.739-4.783] | 0.0054 | 6 | loss | 3.428e-02 | 7.043e-03 | 0.005 |
| `512_2048_d100/N1` | 1.987 [1.577-2.144] | 0.2601 | 8 | not within the 2 % band | 2.883e-04 | 1.338e-04 | 0.001 |
| `512_2048_d100/N8` | 1.973 [1.838-2.056] | 0.0731 | 8 | not within the 2 % band | 6.262e-04 | 2.977e-04 | 0.004 |
| `512_2048_d100/N64` | 1.614 [1.592-1.629] | 0.0133 | 6 | loss | 2.171e-03 | 1.287e-03 | -0.002 |
| `512_2048_d100/N512` | 5.273 [5.240-5.289] | 0.0064 | 6 | loss | 3.798e-02 | 7.048e-03 | 0.002 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `1024_4096_d010/N512` | 540.9 | 541.1 | 578.3 | 0.9998 | 0.9354 | 0.0200 |
| `256_1024_d010/N512` | 518.3 | - | 528.0 | - | 0.9816 | 0.0200 |
| `512_2048/N512` | 532.2 | - | 542.7 | - | 0.9806 | 0.0200 |
| `512_2048_d005/N512` | 522.6 | - | 540.1 | - | 0.9677 | 0.0200 |
| `512_2048_d010/N512` | 524.5 | 524.7 | 541.8 | 0.9997 | 0.9682 | 0.0200 |
| `512_2048_d020/N512` | 527.4 | - | 541.9 | - | 0.9733 | 0.0200 |
| `512_2048_d050/N512` | 536.7 | - | 549.9 | - | 0.9760 | 0.0200 |
| `512_2048_d075/N64` | 548.3 | 548.4 | 554.8 | 0.9998 | 0.9883 | 0.0200 |
| `512_2048_d090/N512` | 555.2 | - | 563.4 | - | 0.9856 | 0.0200 |
| `512_2048_d100/N512` | 559.7 | - | 564.2 | - | 0.9921 | 0.0200 |

## Coverage

Cells measured: 41 (B / A 4, B / dense 41); memory cells 10; cells of the design not measured: 0; cells without a figure: 0.

## Runs

- `ba` item, 4 cells, read for memory and time: `queue/x86/runs/publication-tower-r4-ba-20261218T1500Z.0.x86-ffn-inference.ba_20261218T150344Z`
- `dense` item, 37 cells, read for memory and time: `queue/x86/runs/publication-tower-r4-dense-20261218T1500Z.0.x86-ffn-inference.dense_20261218T162930Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
- `512_2048_d010/N4` did not close within the 2 % band at its bound: B / A 0.979 [0.943-0.990], delta 0.0388, n 40. It states no gain and no bound; the no-loss reading holds at its measured delta.
- 18 of the 41 B / dense cells are marked *not within the 2 % band*: their figures are reported with their intervals and state no gain and no bound.
<!-- END HAND-WRITTEN: limits -->

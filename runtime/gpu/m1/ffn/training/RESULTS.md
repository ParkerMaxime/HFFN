# Results — M1 GPU FFN training (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

Machine: Apple M1 Mac (base M1, 16 GB, passively cooled). Arms, in the same processes: **B** (this version), **A** (the previous published version, v2), **copy** (an independent copy of B, the control of the noise) and **dense** (the leaf's fixed-support masked dense control). `B / A` below 1 means B is faster (or uses less memory) than A; `B / dense` below 1 means B is faster than the dense control. A statement of gain or loss is made only beyond `delta`, the noise band of that arm and cell (memory: beyond `max(2 %, mu)`).

The B/A time item is the rerun of `m1-gpu-ffn-training.ba` (`candidate_v3_r1`) after the memory accounting of arm A was fixed in the bench (the first run stopped on that defect of the bench, not of the candidate). The memory ratios come from the memory items of `candidate_v3_r3_m1` (below).
<!-- END HAND-WRITTEN: introduction -->

## Figures

![B / dense, every cell, by export](figures/b_over_dense.png)
![B / dense, map of the grid](figures/b_over_dense_map.png)
![B / A on the frozen cells](figures/b_over_a.png)
![memory ratios](figures/memory.png)

## B against A on the frozen cells

| Cell | status | B / A [interval] | delta | n | time reading | memory B / A (threshold) |
|---|---|---|---|---|---|---|
| `1024_4096_d010/N512` | closed | 1.000 [0.998-1.001] | 0.0050 | 8 | no loss | 1.0052 (0.0356) within |
| `512_2048_d010/N1` | closed | 0.998 [0.988-1.009] | 0.0115 | 28 | no loss | no memory cell |
| `512_2048_d010/N512` | closed | 1.000 [0.997-1.004] | 0.0050 | 8 | no loss | 1.0031 (0.0356) within |
| `512_2048_d075/N64` | closed | 1.000 [0.992-1.012] | 0.0125 | 8 | no loss | 0.9930 (0.0356) within |

## B against dense, every cell measured

96 cells; `B / dense` median 0.558 [0.133-3.326]; statements: gain 86, loss 8, within the band 2. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `1024_4096_d010/N1` | 0.133 [0.132-0.134] | 0.0102 | 6 | gain | 2.751e-03 | 1.927e-02 | 0.000 |
| `1024_4096_d010/N4` | 0.166 [0.164-0.169] | 0.0189 | 6 | gain | 3.337e-03 | 1.868e-02 | 0.008 |
| `1024_4096_d010/N8` | 0.144 [0.143-0.145] | 0.0069 | 6 | gain | 2.923e-03 | 1.899e-02 | 0.009 |
| `1024_4096_d010/N32` | 0.151 [0.150-0.153] | 0.0075 | 6 | gain | 3.078e-03 | 1.966e-02 | 0.004 |
| `1024_4096_d010/N64` | 0.232 [0.231-0.233] | 0.0053 | 6 | gain | 4.785e-03 | 1.951e-02 | 0.003 |
| `1024_4096_d010/N512` | 0.496 [0.494-0.501] | 0.0099 | 8 | gain | 1.765e-02 | 3.504e-02 | 0.000 |
| `1024_4096_d050/N1` | 0.554 [0.537-0.562] | 0.0327 | 6 | gain | 1.160e-02 | 1.935e-02 | -0.003 |
| `1024_4096_d050/N4` | 0.729 [0.723-0.739] | 0.0145 | 6 | gain | 1.483e-02 | 1.888e-02 | 0.001 |
| `1024_4096_d050/N8` | 0.606 [0.595-0.618] | 0.0190 | 6 | gain | 1.248e-02 | 1.907e-02 | 0.001 |
| `1024_4096_d050/N32` | 0.645 [0.634-0.650] | 0.0181 | 6 | gain | 1.329e-02 | 1.915e-02 | -0.000 |
| `1024_4096_d050/N64` | 1.018 [1.006-1.039] | 0.0214 | 6 | within the band | 2.167e-02 | 1.940e-02 | -0.000 |
| `1024_4096_d050/N512` | 2.421 [2.332-2.425] | 0.0385 | 6 | loss | 8.493e-02 | 3.421e-02 | 0.002 |
| `256_1024_d010/N1` | 0.274 [0.268-0.283] | 0.0332 | 6 | gain | 1.345e-03 | 3.736e-03 | -0.002 |
| `256_1024_d010/N4` | 0.314 [0.310-0.320] | 0.0191 | 6 | gain | 1.463e-03 | 3.650e-03 | -0.024 |
| `256_1024_d010/N8` | 0.272 [0.264-0.274] | 0.0286 | 6 | gain | 1.296e-03 | 3.831e-03 | 0.005 |
| `256_1024_d010/N32` | 0.291 [0.285-0.298] | 0.0239 | 6 | gain | 1.477e-03 | 3.880e-03 | 0.000 |
| `256_1024_d010/N64` | 0.357 [0.353-0.360] | 0.0130 | 6 | gain | 1.709e-03 | 4.048e-03 | 0.002 |
| `256_1024_d010/N512` | 0.414 [0.395-0.424] | 0.0498 | 6 | gain | 1.798e-03 | 7.456e-03 | -0.018 |
| `256_1024_d050/N1` | 0.639 [0.620-0.647] | 0.0317 | 12 | gain | 1.639e-03 | 3.703e-03 | -0.004 |
| `256_1024_d050/N4` | 0.703 [0.691-0.733] | 0.0422 | 18 | gain | 1.664e-03 | 3.534e-03 | 0.025 |
| `256_1024_d050/N8` | 0.663 [0.644-0.681] | 0.0293 | 10 | gain | 1.671e-03 | 3.692e-03 | 0.007 |
| `256_1024_d050/N32` | 0.681 [0.661-0.704] | 0.0335 | 6 | gain | 1.759e-03 | 3.969e-03 | -0.032 |
| `256_1024_d050/N64` | 0.832 [0.824-0.852] | 0.0246 | 10 | gain | 2.085e-03 | 4.071e-03 | 0.036 |
| `256_1024_d050/N512` | 0.907 [0.872-0.917] | 0.0401 | 6 | gain | 5.123e-03 | 7.061e-03 | 0.021 |
| `256_2048/N1` | 0.566 [0.562-0.575] | 0.0157 | 6 | gain | 1.816e-03 | 4.982e-03 | -0.008 |
| `256_2048/N4` | 0.639 [0.618-0.662] | 0.0363 | 10 | gain | 1.871e-03 | 4.749e-03 | 0.057 |
| `256_2048/N8` | 0.610 [0.592-0.627] | 0.0311 | 6 | gain | 1.887e-03 | 4.917e-03 | 0.004 |
| `256_2048/N32` | 0.602 [0.587-0.627] | 0.0413 | 6 | gain | 1.860e-03 | 5.231e-03 | 0.016 |
| `256_2048/N64` | 0.665 [0.642-0.682] | 0.0370 | 6 | gain | 2.471e-03 | 5.778e-03 | -0.021 |
| `256_2048/N512` | 0.790 [0.786-0.792] | 0.0050 | 6 | gain | 6.183e-03 | 8.446e-03 | -0.000 |
| `256_512/N1` | 0.387 [0.383-0.390] | 0.0096 | 6 | gain | 1.555e-03 | 2.942e-03 | -0.007 |
| `256_512/N4` | 0.423 [0.409-0.433] | 0.0333 | 6 | gain | 1.659e-03 | 2.816e-03 | 0.017 |
| `256_512/N8` | 0.387 [0.380-0.393] | 0.0204 | 6 | gain | 1.559e-03 | 2.920e-03 | -0.009 |
| `256_512/N32` | 0.416 [0.409-0.430] | 0.0345 | 6 | gain | 1.654e-03 | 3.036e-03 | -0.004 |
| `256_512/N64` | 0.536 [0.525-0.542] | 0.0213 | 6 | gain | 1.986e-03 | 3.168e-03 | -0.001 |
| `256_512/N512` | 0.713 [0.705-0.740] | 0.0384 | 6 | gain | 1.929e-03 | 5.196e-03 | -0.018 |
| `512_1024/N1` | 0.478 [0.458-0.482] | 0.0444 | 10 | gain | 1.834e-03 | 4.933e-03 | 0.048 |
| `512_1024/N4` | 0.561 [0.550-0.578] | 0.0290 | 10 | gain | 1.699e-03 | 4.719e-03 | 0.020 |
| `512_1024/N8` | 0.522 [0.502-0.538] | 0.0397 | 6 | gain | 1.779e-03 | 4.889e-03 | -0.008 |
| `512_1024/N32` | 0.522 [0.509-0.538] | 0.0293 | 12 | gain | 1.796e-03 | 5.083e-03 | 0.002 |
| `512_1024/N64` | 0.635 [0.608-0.654] | 0.0441 | 16 | gain | 2.018e-03 | 5.641e-03 | 0.068 |
| `512_1024/N512` | 0.801 [0.788-0.808] | 0.0162 | 6 | gain | 6.057e-03 | 9.283e-03 | -0.002 |
| `512_2048/N1` | 0.481 [0.459-0.491] | 0.0468 | 6 | gain | 2.137e-03 | 7.336e-03 | 0.043 |
| `512_2048/N4` | 0.516 [0.499-0.527] | 0.0347 | 6 | gain | 2.495e-03 | 7.124e-03 | 0.019 |
| `512_2048/N8` | 0.507 [0.484-0.510] | 0.0458 | 6 | gain | 2.347e-03 | 6.946e-03 | -0.015 |
| `512_2048/N32` | 0.485 [0.478-0.505] | 0.0408 | 10 | gain | 2.399e-03 | 7.311e-03 | 0.030 |
| `512_2048/N64` | 0.545 [0.520-0.560] | 0.0478 | 10 | gain | 3.591e-03 | 7.749e-03 | 0.044 |
| `512_2048/N512` | 1.023 [0.983-1.061] | 0.0402 | 6 | within the band | 1.163e-02 | 1.044e-02 | 0.004 |
| `512_2048_d005/N1` | 0.200 [0.200-0.202] | 0.0065 | 6 | gain | 1.679e-03 | 7.482e-03 | 0.002 |
| `512_2048_d005/N4` | 0.235 [0.234-0.236] | 0.0066 | 6 | gain | 1.728e-03 | 7.121e-03 | 0.010 |
| `512_2048_d005/N8` | 0.196 [0.194-0.198] | 0.0093 | 6 | gain | 1.619e-03 | 7.178e-03 | 0.002 |
| `512_2048_d005/N32` | 0.222 [0.220-0.224] | 0.0102 | 6 | gain | 1.717e-03 | 7.651e-03 | 0.003 |
| `512_2048_d005/N64` | 0.256 [0.250-0.269] | 0.0489 | 6 | gain | 2.069e-03 | 8.380e-03 | -0.009 |
| `512_2048_d005/N512` | 0.230 [0.226-0.236] | 0.0266 | 6 | gain | 2.547e-03 | 1.066e-02 | -0.012 |
| `512_2048_d010/N1` | 0.258 [0.256-0.263] | 0.0199 | 28 | gain | 2.336e-03 | 8.127e-03 | 0.010 |
| `512_2048_d010/N4` | 0.342 [0.328-0.345] | 0.0446 | 12 | gain | 1.673e-03 | 6.947e-03 | 0.021 |
| `512_2048_d010/N8` | 0.301 [0.297-0.307] | 0.0196 | 10 | gain | 1.896e-03 | 7.286e-03 | 0.019 |
| `512_2048_d010/N32` | 0.313 [0.308-0.316] | 0.0173 | 10 | gain | 1.960e-03 | 7.369e-03 | 0.022 |
| `512_2048_d010/N64` | 0.389 [0.377-0.398] | 0.0313 | 6 | gain | 1.884e-03 | 8.178e-03 | 0.012 |
| `512_2048_d010/N512` | 0.364 [0.356-0.366] | 0.0212 | 8 | gain | 4.339e-03 | 1.097e-02 | 0.000 |
| `512_2048_d020/N1` | 0.391 [0.384-0.396] | 0.0174 | 10 | gain | 1.791e-03 | 7.249e-03 | 0.008 |
| `512_2048_d020/N4` | 0.461 [0.445-0.473] | 0.0347 | 10 | gain | 1.918e-03 | 6.834e-03 | 0.055 |
| `512_2048_d020/N8` | 0.432 [0.419-0.448] | 0.0393 | 10 | gain | 1.871e-03 | 6.940e-03 | 0.038 |
| `512_2048_d020/N32` | 0.434 [0.418-0.446] | 0.0386 | 10 | gain | 1.874e-03 | 7.215e-03 | -0.014 |
| `512_2048_d020/N64` | 0.474 [0.467-0.497] | 0.0491 | 6 | gain | 2.559e-03 | 7.905e-03 | 0.017 |
| `512_2048_d020/N512` | 0.713 [0.704-0.718] | 0.0123 | 6 | gain | 7.964e-03 | 1.050e-02 | -0.000 |
| `512_2048_d050/N1` | 0.516 [0.510-0.541] | 0.0488 | 6 | gain | 3.204e-03 | 7.093e-03 | 0.008 |
| `512_2048_d050/N4` | 0.601 [0.581-0.629] | 0.0474 | 12 | gain | 3.809e-03 | 6.816e-03 | 0.066 |
| `512_2048_d050/N8` | 0.593 [0.566-0.606] | 0.0465 | 6 | gain | 3.512e-03 | 6.883e-03 | -0.006 |
| `512_2048_d050/N32` | 0.596 [0.568-0.620] | 0.0489 | 6 | gain | 3.640e-03 | 7.174e-03 | 0.047 |
| `512_2048_d050/N64` | 0.717 [0.707-0.724] | 0.0141 | 6 | gain | 5.503e-03 | 7.766e-03 | 0.003 |
| `512_2048_d050/N512` | 1.598 [1.574-1.668] | 0.0441 | 6 | loss | 1.853e-02 | 1.001e-02 | -0.000 |
| `512_2048_d075/N1` | 0.612 [0.603-0.628] | 0.0262 | 6 | gain | 4.612e-03 | 7.130e-03 | 0.011 |
| `512_2048_d075/N4` | 0.749 [0.740-0.762] | 0.0173 | 6 | gain | 5.578e-03 | 6.688e-03 | 0.001 |
| `512_2048_d075/N8` | 0.689 [0.683-0.696] | 0.0104 | 6 | gain | 5.078e-03 | 6.874e-03 | -0.002 |
| `512_2048_d075/N32` | 0.694 [0.686-0.722] | 0.0406 | 6 | gain | 5.230e-03 | 7.081e-03 | -0.003 |
| `512_2048_d075/N64` | 0.909 [0.889-0.935] | 0.0294 | 8 | gain | 8.137e-03 | 7.453e-03 | -0.000 |
| `512_2048_d075/N512` | 2.275 [2.185-2.362] | 0.0413 | 6 | loss | 2.738e-02 | 1.007e-02 | 0.004 |
| `512_2048_d090/N1` | 0.711 [0.705-0.722] | 0.0149 | 6 | gain | 5.398e-03 | 7.089e-03 | -0.006 |
| `512_2048_d090/N4` | 0.878 [0.874-0.889] | 0.0118 | 6 | gain | 6.530e-03 | 6.683e-03 | 0.001 |
| `512_2048_d090/N8` | 0.802 [0.800-0.818] | 0.0188 | 6 | gain | 5.931e-03 | 6.839e-03 | -0.001 |
| `512_2048_d090/N32` | 0.818 [0.806-0.845] | 0.0338 | 6 | gain | 6.071e-03 | 7.123e-03 | 0.004 |
| `512_2048_d090/N64` | 1.210 [1.193-1.226] | 0.0142 | 6 | loss | 9.467e-03 | 7.411e-03 | 0.001 |
| `512_2048_d090/N512` | 2.666 [2.565-2.792] | 0.0472 | 16 | loss | 3.213e-02 | 1.014e-02 | 0.002 |
| `512_2048_d100/N1` | 0.718 [0.713-0.721] | 0.0059 | 6 | gain | 5.464e-03 | 7.096e-03 | 0.004 |
| `512_2048_d100/N4` | 0.871 [0.862-0.894] | 0.0261 | 6 | gain | 6.446e-03 | 6.564e-03 | -0.003 |
| `512_2048_d100/N8` | 0.791 [0.781-0.802] | 0.0147 | 6 | gain | 5.890e-03 | 6.821e-03 | 0.003 |
| `512_2048_d100/N32` | 0.830 [0.805-0.841] | 0.0306 | 6 | gain | 6.261e-03 | 7.089e-03 | -0.000 |
| `512_2048_d100/N64` | 1.212 [1.189-1.222] | 0.0192 | 6 | loss | 9.380e-03 | 7.429e-03 | 0.001 |
| `512_2048_d100/N512` | 3.326 [3.273-3.467] | 0.0423 | 12 | loss | 4.054e-02 | 9.982e-03 | 0.013 |
| `512_4096/N1` | 0.321 [0.315-0.324] | 0.0198 | 6 | gain | 3.807e-03 | 1.064e-02 | 0.001 |
| `512_4096/N4` | 0.399 [0.394-0.402] | 0.0122 | 6 | gain | 4.603e-03 | 1.064e-02 | 0.001 |
| `512_4096/N8` | 0.365 [0.363-0.367] | 0.0057 | 6 | gain | 4.210e-03 | 1.070e-02 | 0.003 |
| `512_4096/N32` | 0.374 [0.373-0.378] | 0.0105 | 6 | gain | 4.375e-03 | 1.083e-02 | -0.000 |
| `512_4096/N64` | 0.561 [0.552-0.567] | 0.0163 | 6 | gain | 6.791e-03 | 1.119e-02 | -0.001 |
| `512_4096/N512` | 1.319 [1.296-1.352] | 0.0251 | 6 | loss | 2.594e-02 | 1.825e-02 | 0.000 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `1024_4096_d010/N512` | 238.5 | 237.3 | 467.7 | 1.0052 | 0.5100 | 0.0356 |
| `1024_4096_d050/N512` | 313.8 | - | 549.2 | - | 0.5714 | 0.0621 |
| `256_1024_d010/N512` | 161.2 | - | 241.0 | - | 0.6686 | 0.0621 |
| `256_1024_d050/N512` | 163.4 | - | 243.7 | - | 0.6708 | 0.0621 |
| `256_2048/N512` | 168.7 | - | 262.5 | - | 0.6428 | 0.0621 |
| `256_512/N512` | 157.1 | - | 234.6 | - | 0.6698 | 0.0621 |
| `512_1024/N512` | 170.0 | - | 259.9 | - | 0.6542 | 0.0621 |
| `512_2048/N512` | 195.6 | - | 289.5 | - | 0.6756 | 0.0621 |
| `512_2048_d005/N512` | 175.0 | - | 282.6 | - | 0.6192 | 0.0621 |
| `512_2048_d010/N512` | 178.1 | 177.6 | 285.4 | 1.0031 | 0.6242 | 0.0356 |
| `512_2048_d020/N512` | 178.6 | - | 291.4 | - | 0.6131 | 0.0621 |
| `512_2048_d050/N512` | 191.9 | - | 301.1 | - | 0.6374 | 0.0621 |
| `512_2048_d075/N64` | 199.2 | 200.6 | 307.9 | 0.9930 | 0.6469 | 0.0356 |
| `512_2048_d090/N512` | 203.1 | - | 316.1 | - | 0.6426 | 0.0621 |
| `512_2048_d100/N512` | 216.3 | - | 317.9 | - | 0.6804 | 0.0621 |
| `512_4096/N512` | 210.1 | - | 357.7 | - | 0.5875 | 0.0621 |

## Coverage

Cells measured: 96 (B / A 4, B / dense 96); memory cells 16; cells of the design not measured: 6; cells without a figure: 0.

| Cell | why it has no figure |
|---|---|
| `128_512/N1` | undeclared by the design of the request (the leaf's loader refuses the export's label hidden_ffn_debug) |
| `128_512/N4` | undeclared by the design of the request (the leaf's loader refuses the export's label hidden_ffn_debug) |
| `128_512/N8` | undeclared by the design of the request (the leaf's loader refuses the export's label hidden_ffn_debug) |
| `128_512/N32` | undeclared by the design of the request (the leaf's loader refuses the export's label hidden_ffn_debug) |
| `128_512/N64` | undeclared by the design of the request (the leaf's loader refuses the export's label hidden_ffn_debug) |
| `128_512/N512` | undeclared by the design of the request (the leaf's loader refuses the export's label hidden_ffn_debug) |

## Runs

- `dense` item, 92 cells, read for memory and time: `queue/m1-gpu/runs/publication-m1-20261216T194810Z.11.m1-gpu-ffn-training.dense_20261217T125136Z`
- `ba` item, 4 cells, read for time: `queue/m1-gpu/runs/publication-m1-r1-20261217T1456Z.0.m1-gpu-ffn-training.ba_20261217T150916Z`
- `ba` item, 3 cells, read for memory: `queue/m1-gpu/runs/publication-m1-r3-20261218T0931Z.2.m1-gpu-ffn-training.ba_20261218T102005Z`
- `dense` item, 13 cells, read for memory: `queue/m1-gpu/runs/publication-m1-r3-20261218T0931Z.3.m1-gpu-ffn-training.dense_20261218T102047Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
<!-- END HAND-WRITTEN: limits -->

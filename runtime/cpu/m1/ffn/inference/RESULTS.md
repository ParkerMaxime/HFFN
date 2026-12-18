# Results — M1 CPU FFN inference (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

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
| `1024_4096_d010/N512` | closed | 1.002 [0.988-1.020] | 0.0175 | 16 | no loss | 1.0084 (0.0289) within |
| `512_2048_d010/N1` | closed | 1.001 [0.999-1.004] | 0.0050 | 8 | no loss | no memory cell |
| `512_2048_d010/N512` | closed | 1.002 [0.993-1.009] | 0.0091 | 12 | no loss | 1.0020 (0.0289) within |
| `512_2048_d075/N64` | closed | 1.000 [0.995-1.018] | 0.0184 | 8 | no loss | 1.0043 (0.0289) within |

## B against dense, every cell measured

96 cells; `B / dense` median 2.384 [0.090-9.678]; statements: gain 19, loss 73, not within the 2 % band 2, within the band 2. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `1024_4096_d010/N1` | 0.262 [0.261-0.266] | 0.0500 | 6 | gain | 2.248e-04 | 7.835e-04 | -0.002 |
| `1024_4096_d010/N4` | 0.126 [0.121-0.132] | 0.0500 | 10 | gain | 5.443e-04 | 3.857e-03 | -0.001 |
| `1024_4096_d010/N8` | 0.090 [0.087-0.093] | 0.0500 | 6 | gain | 4.003e-04 | 3.934e-03 | -0.022 |
| `1024_4096_d010/N32` | 0.208 [0.207-0.216] | 0.0500 | 10 | gain | 9.491e-04 | 3.777e-03 | -0.002 |
| `1024_4096_d010/N64` | 0.390 [0.379-0.399] | 0.0500 | 10 | gain | 2.112e-03 | 4.451e-03 | -0.004 |
| `1024_4096_d010/N512` | 1.321 [1.272-1.340] | 0.0500 | 16 | loss | 1.819e-02 | 1.339e-02 | 0.142 |
| `1024_4096_d050/N1` | 1.056 [1.019-1.100] | 0.0500 | 10 | loss | 9.591e-04 | 7.905e-04 | -0.026 |
| `1024_4096_d050/N4` | 0.500 [0.480-0.520] | 0.0500 | 12 | gain | 2.321e-03 | 3.898e-03 | -0.006 |
| `1024_4096_d050/N8` | 0.421 [0.409-0.440] | 0.0500 | 10 | gain | 1.831e-03 | 3.982e-03 | 0.005 |
| `1024_4096_d050/N32` | 1.495 [1.434-1.538] | 0.0500 | 6 | loss | 6.551e-03 | 3.850e-03 | 0.066 |
| `1024_4096_d050/N64` | 2.385 [2.295-2.450] | 0.0500 | 12 | loss | 1.205e-02 | 4.499e-03 | -0.019 |
| `1024_4096_d050/N512` | 6.144 [6.018-6.259] | 0.0500 | 6 | loss | 9.597e-02 | 1.400e-02 | 0.021 |
| `256_1024_d010/N1` | 2.081 [1.996-2.129] | 0.0500 | 6 | loss | 4.210e-05 | 2.085e-05 | -0.023 |
| `256_1024_d010/N4` | 2.428 [2.386-2.451] | 0.0500 | 20 | loss | 7.637e-05 | 3.033e-05 | 0.039 |
| `256_1024_d010/N8` | 1.701 [1.646-1.709] | 0.0500 | 16 | loss | 6.142e-05 | 3.654e-05 | 0.001 |
| `256_1024_d010/N32` | 1.082 [1.037-1.090] | 0.0500 | 36 | loss | 8.033e-05 | 7.883e-05 | 0.057 |
| `256_1024_d010/N64` | 0.923 [0.914-0.935] | 0.0500 | 12 | gain | 1.324e-04 | 1.330e-04 | -0.007 |
| `256_1024_d010/N512` | 1.362 [1.344-1.384] | 0.0500 | 12 | loss | 1.653e-03 | 1.008e-03 | -0.011 |
| `256_1024_d050/N1` | 3.192 [3.115-3.336] | 0.0500 | 6 | loss | 7.821e-05 | 2.121e-05 | 0.031 |
| `256_1024_d050/N4` | 4.666 [4.645-4.683] | 0.0500 | 6 | loss | 1.740e-04 | 3.046e-05 | 0.029 |
| `256_1024_d050/N8` | 3.041 [2.945-3.148] | 0.0500 | 6 | loss | 1.363e-04 | 3.733e-05 | 0.030 |
| `256_1024_d050/N32` | 2.357 [2.258-2.435] | 0.0500 | 12 | loss | 2.241e-04 | 7.875e-05 | -0.038 |
| `256_1024_d050/N64` | 2.655 [2.572-2.750] | 0.0500 | 12 | loss | 4.293e-04 | 1.334e-04 | -0.045 |
| `256_1024_d050/N512` | 4.848 [4.768-5.044] | 0.0500 | 10 | loss | 6.182e-03 | 1.061e-03 | -0.029 |
| `256_2048/N1` | 2.679 [2.547-3.027] | 0.1300 | 42 | not within the 2 % band | 9.431e-05 | 3.417e-05 | 0.117 |
| `256_2048/N4` | 3.420 [3.335-3.515] | 0.0500 | 6 | loss | 2.227e-04 | 5.244e-05 | 0.023 |
| `256_2048/N8` | 2.140 [2.060-2.215] | 0.0500 | 12 | loss | 1.582e-04 | 6.565e-05 | 0.001 |
| `256_2048/N32` | 1.712 [1.655-1.778] | 0.0500 | 6 | loss | 2.892e-04 | 1.328e-04 | 0.028 |
| `256_2048/N64` | 1.909 [1.824-1.973] | 0.0500 | 20 | loss | 5.339e-04 | 2.320e-04 | -0.034 |
| `256_2048/N512` | 2.799 [2.710-2.901] | 0.0500 | 6 | loss | 7.428e-03 | 2.169e-03 | 0.034 |
| `256_512/N1` | 3.791 [3.687-3.822] | 0.0500 | 18 | loss | 4.917e-05 | 1.319e-05 | 0.036 |
| `256_512/N4` | 4.213 [4.133-4.370] | 0.0500 | 18 | loss | 7.344e-05 | 1.744e-05 | 0.060 |
| `256_512/N8` | 3.474 [3.331-3.493] | 0.0500 | 20 | loss | 7.296e-05 | 2.085e-05 | 0.030 |
| `256_512/N32` | 1.708 [1.648-1.769] | 0.0500 | 12 | loss | 8.737e-05 | 4.756e-05 | -0.001 |
| `256_512/N64` | 1.833 [1.763-1.838] | 0.0500 | 20 | loss | 1.529e-04 | 8.173e-05 | -0.003 |
| `256_512/N512` | 4.363 [4.282-4.505] | 0.0500 | 10 | loss | 2.149e-03 | 4.434e-04 | 0.002 |
| `512_1024/N1` | 2.675 [2.550-2.791] | 0.0500 | 34 | loss | 9.092e-05 | 3.258e-05 | 0.180 |
| `512_1024/N4` | 3.306 [3.197-3.395] | 0.0500 | 10 | loss | 2.052e-04 | 4.931e-05 | -0.007 |
| `512_1024/N8` | 2.383 [2.284-2.457] | 0.0500 | 6 | loss | 1.626e-04 | 5.729e-05 | 0.013 |
| `512_1024/N32` | 2.190 [2.102-2.297] | 0.0500 | 12 | loss | 2.944e-04 | 1.196e-04 | -0.041 |
| `512_1024/N64` | 3.103 [2.973-3.209] | 0.0500 | 10 | loss | 7.341e-04 | 1.981e-04 | 0.005 |
| `512_1024/N512` | 3.748 [3.691-3.882] | 0.0500 | 6 | loss | 7.778e-03 | 1.663e-03 | 0.039 |
| `512_2048/N1` | 1.707 [1.644-1.786] | 0.0500 | 16 | loss | 1.575e-04 | 7.840e-05 | 0.003 |
| `512_2048/N4` | 2.564 [2.499-2.712] | 0.0576 | 42 | not within the 2 % band | 3.544e-04 | 1.169e-04 | -0.050 |
| `512_2048/N8` | 1.798 [1.772-1.868] | 0.0500 | 16 | loss | 2.972e-04 | 1.370e-04 | -0.015 |
| `512_2048/N32` | 1.775 [1.717-1.819] | 0.0500 | 20 | loss | 5.588e-04 | 2.559e-04 | -0.023 |
| `512_2048/N64` | 2.568 [2.461-2.633] | 0.0500 | 10 | loss | 1.434e-03 | 4.519e-04 | 0.015 |
| `512_2048/N512` | 3.405 [3.350-3.497] | 0.0500 | 6 | loss | 1.429e-02 | 3.631e-03 | 0.038 |
| `512_2048_d005/N1` | 0.833 [0.797-0.869] | 0.0500 | 20 | gain | 5.773e-05 | 7.779e-05 | 0.005 |
| `512_2048_d005/N4` | 0.962 [0.931-1.003] | 0.0500 | 36 | within the band | 1.138e-04 | 1.223e-04 | 0.002 |
| `512_2048_d005/N8` | 0.685 [0.671-0.707] | 0.0500 | 40 | gain | 8.642e-05 | 1.340e-04 | 0.000 |
| `512_2048_d005/N32` | 0.533 [0.513-0.556] | 0.0500 | 20 | gain | 1.468e-04 | 2.690e-04 | -0.004 |
| `512_2048_d005/N64` | 0.594 [0.567-0.611] | 0.0500 | 16 | gain | 3.016e-04 | 4.546e-04 | 0.004 |
| `512_2048_d005/N512` | 0.811 [0.790-0.830] | 0.0500 | 10 | gain | 3.313e-03 | 3.564e-03 | -0.038 |
| `512_2048_d010/N1` | 1.207 [0.923-1.348] | 0.3075 | 8 | within the band | 8.758e-05 | 7.404e-05 | 0.002 |
| `512_2048_d010/N4` | 1.317 [1.277-1.374] | 0.0500 | 20 | loss | 1.618e-04 | 1.165e-04 | 0.001 |
| `512_2048_d010/N8` | 0.895 [0.856-0.939] | 0.0500 | 12 | gain | 1.164e-04 | 1.334e-04 | 0.019 |
| `512_2048_d010/N32` | 0.771 [0.756-0.790] | 0.0500 | 10 | gain | 2.284e-04 | 2.505e-04 | -0.017 |
| `512_2048_d010/N64` | 0.927 [0.907-0.946] | 0.0500 | 6 | gain | 5.324e-04 | 4.361e-04 | -0.137 |
| `512_2048_d010/N512` | 1.309 [1.274-1.355] | 0.0500 | 12 | loss | 4.838e-03 | 3.528e-03 | 0.095 |
| `512_2048_d020/N1` | 1.356 [1.314-1.410] | 0.0500 | 12 | loss | 1.163e-04 | 8.004e-05 | 0.014 |
| `512_2048_d020/N4` | 1.860 [1.818-1.920] | 0.0500 | 20 | loss | 2.742e-04 | 1.253e-04 | -0.036 |
| `512_2048_d020/N8` | 1.388 [1.325-1.453] | 0.0500 | 24 | loss | 1.999e-04 | 1.331e-04 | -0.017 |
| `512_2048_d020/N32` | 1.233 [1.214-1.294] | 0.0500 | 20 | loss | 3.886e-04 | 2.564e-04 | -0.031 |
| `512_2048_d020/N64` | 1.729 [1.700-1.791] | 0.0500 | 12 | loss | 9.564e-04 | 4.369e-04 | -0.031 |
| `512_2048_d020/N512` | 2.414 [2.320-2.489] | 0.0500 | 6 | loss | 1.025e-02 | 3.571e-03 | -0.073 |
| `512_2048_d050/N1` | 2.565 [2.476-2.638] | 0.0500 | 42 | loss | 2.346e-04 | 7.846e-05 | -0.040 |
| `512_2048_d050/N4` | 3.868 [3.715-4.052] | 0.0500 | 20 | loss | 6.018e-04 | 1.210e-04 | -0.032 |
| `512_2048_d050/N8` | 2.796 [2.760-2.924] | 0.0500 | 24 | loss | 4.717e-04 | 1.310e-04 | -0.042 |
| `512_2048_d050/N32` | 2.803 [2.682-2.892] | 0.0500 | 20 | loss | 9.229e-04 | 2.577e-04 | -0.021 |
| `512_2048_d050/N64` | 4.803 [4.578-5.032] | 0.0500 | 16 | loss | 2.809e-03 | 4.532e-04 | -0.009 |
| `512_2048_d050/N512` | 5.526 [5.335-5.750] | 0.0500 | 6 | loss | 2.331e-02 | 3.628e-03 | 0.040 |
| `512_2048_d075/N1` | 3.645 [3.513-3.818] | 0.0500 | 24 | loss | 3.571e-04 | 7.742e-05 | -0.057 |
| `512_2048_d075/N4` | 5.423 [5.182-5.620] | 0.0500 | 16 | loss | 8.778e-04 | 1.159e-04 | -0.010 |
| `512_2048_d075/N8` | 3.876 [3.806-4.063] | 0.0500 | 24 | loss | 6.873e-04 | 1.361e-04 | -0.059 |
| `512_2048_d075/N32` | 4.026 [3.838-4.160] | 0.0500 | 24 | loss | 1.415e-03 | 2.634e-04 | -0.020 |
| `512_2048_d075/N64` | 5.191 [4.431-5.799] | 0.1715 | 8 | loss | 3.334e-03 | 4.374e-04 | 0.144 |
| `512_2048_d075/N512` | 8.263 [7.947-8.460] | 0.0500 | 10 | loss | 3.472e-02 | 3.743e-03 | 0.015 |
| `512_2048_d090/N1` | 4.389 [4.222-4.519] | 0.0500 | 18 | loss | 4.282e-04 | 7.604e-05 | -0.031 |
| `512_2048_d090/N4` | 5.877 [5.625-6.114] | 0.0500 | 26 | loss | 1.036e-03 | 1.245e-04 | -0.045 |
| `512_2048_d090/N8` | 4.442 [4.237-4.641] | 0.0500 | 20 | loss | 8.233e-04 | 1.323e-04 | -0.040 |
| `512_2048_d090/N32` | 4.564 [4.379-4.708] | 0.0500 | 24 | loss | 1.719e-03 | 2.693e-04 | -0.027 |
| `512_2048_d090/N64` | 6.269 [5.981-6.377] | 0.0500 | 12 | loss | 4.513e-03 | 4.807e-04 | 0.019 |
| `512_2048_d090/N512` | 9.416 [9.277-9.788] | 0.0500 | 16 | loss | 3.977e-02 | 3.757e-03 | 0.016 |
| `512_2048_d100/N1` | 4.565 [4.396-4.789] | 0.0500 | 34 | loss | 4.703e-04 | 7.981e-05 | -0.073 |
| `512_2048_d100/N4` | 6.007 [5.727-6.297] | 0.0500 | 18 | loss | 1.146e-03 | 1.274e-04 | -0.004 |
| `512_2048_d100/N8` | 4.793 [4.640-4.947] | 0.0500 | 20 | loss | 9.093e-04 | 1.295e-04 | -0.029 |
| `512_2048_d100/N32` | 5.083 [4.854-5.273] | 0.0500 | 28 | loss | 1.956e-03 | 2.695e-04 | -0.018 |
| `512_2048_d100/N64` | 6.768 [6.576-6.848] | 0.0500 | 16 | loss | 4.863e-03 | 4.881e-04 | 0.003 |
| `512_2048_d100/N512` | 9.678 [9.303-9.995] | 0.0500 | 10 | loss | 4.087e-02 | 3.764e-03 | 0.021 |
| `512_4096/N1` | 0.541 [0.531-0.544] | 0.0500 | 6 | gain | 3.018e-04 | 5.006e-04 | -0.013 |
| `512_4096/N4` | 1.128 [1.100-1.150] | 0.0500 | 12 | loss | 7.628e-04 | 5.467e-04 | -0.011 |
| `512_4096/N8` | 0.729 [0.704-0.746] | 0.0500 | 20 | gain | 5.698e-04 | 6.473e-04 | -0.014 |
| `512_4096/N32` | 0.874 [0.842-0.895] | 0.0500 | 20 | gain | 1.098e-03 | 1.040e-03 | -0.012 |
| `512_4096/N64` | 1.427 [1.359-1.479] | 0.0500 | 16 | loss | 2.804e-03 | 1.707e-03 | -0.024 |
| `512_4096/N512` | 2.941 [2.866-3.004] | 0.0500 | 6 | loss | 2.721e-02 | 8.179e-03 | 0.068 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `1024_4096_d010/N512` | 322.0 | 319.4 | 328.2 | 1.0084 | 0.9811 | 0.0289 |
| `1024_4096_d050/N512` | 324.4 | - | 316.7 | - | 1.0242 | 0.0304 |
| `256_1024_d010/N512` | 267.4 | - | 250.6 | - | 1.0669 | 0.0304 |
| `256_1024_d050/N512` | 272.9 | - | 251.1 | - | 1.0866 | 0.0304 |
| `256_2048/N512` | 271.1 | - | 262.6 | - | 1.0326 | 0.0304 |
| `256_512/N512` | 268.4 | - | 247.6 | - | 1.0838 | 0.0304 |
| `512_1024/N512` | 278.9 | - | 259.4 | - | 1.0751 | 0.0304 |
| `512_2048/N512` | 286.5 | - | 270.9 | - | 1.0579 | 0.0304 |
| `512_2048_d005/N512` | 280.9 | - | 266.8 | - | 1.0531 | 0.0304 |
| `512_2048_d010/N512` | 282.1 | 281.5 | 269.0 | 1.0020 | 1.0488 | 0.0289 |
| `512_2048_d020/N512` | 282.9 | - | 269.9 | - | 1.0480 | 0.0304 |
| `512_2048_d050/N512` | 294.2 | - | 272.5 | - | 1.0794 | 0.0304 |
| `512_2048_d075/N64` | 288.0 | 286.8 | 266.4 | 1.0043 | 1.0809 | 0.0289 |
| `512_2048_d090/N512` | 298.2 | - | 275.6 | - | 1.0819 | 0.0304 |
| `512_2048_d100/N512` | 289.4 | - | 279.3 | - | 1.0359 | 0.0304 |
| `512_4096/N512` | 294.8 | - | 303.0 | - | 0.9732 | 0.0304 |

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

- `ba` item, 4 cells, read for memory and time: `queue/m1-cpu/runs/publication-m1-20261216T194810Z.0.m1-cpu-ffn-inference.ba_20261217T081101Z`
- `dense` item, 92 cells, read for memory and time: `queue/m1-cpu/runs/publication-m1-20261216T194810Z.1.m1-cpu-ffn-inference.dense_20261217T081941Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../RESULTS.md`](../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
- 2 of the 96 B / dense cells are marked *not within the 2 % band*: their figures are reported with their intervals and state no gain and no bound.
<!-- END HAND-WRITTEN: limits -->

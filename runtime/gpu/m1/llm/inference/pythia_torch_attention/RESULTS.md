# Results — M1 GPU LLM inference (v3)

<!-- Generated from the records named under Runs by the results generator of the bench; edit only the hand-written blocks, which a new generation keeps. -->

<!-- BEGIN HAND-WRITTEN: introduction -->
Evidence class: **measured** unless a line says otherwise, each figure read in a qualified run (status `passed`, exit code 0, full coverage) named under *Runs*. The protocol, the reading rules, the machines, the runs that were not read and the limits that apply to every leaf are in [`../../../../../RESULTS.md`](../../../../../RESULTS.md). The run folders and the bench that produced them are not distributed: the figures can be read here, not regenerated from this tree. No figure is compared with a figure of another run, of another machine or of the previous published version.

Machine: Apple M1 Mac (base M1, 16 GB, passively cooled). Arms, in the same processes: **B** (this version), **A** (the previous published version, v2), **copy** (an independent copy of B, the control of the noise) and **dense** (the leaf's fixed-support masked dense control). `B / A` below 1 means B is faster (or uses less memory) than A; `B / dense` below 1 means B is faster than the dense control. A statement of gain or loss is made only beyond `delta`, the noise band of that arm and cell (memory: beyond `max(2 %, mu)`).

Times are those of the first campaign; memory ratios come from the memory items of `candidate_v3_r3_m1` (native Metal buffers counted). The parity of this leaf shows an intermittent failure at `N = 512` whose cause is not established (see the limits).

**Memory loss of B against A on one cell, published as a limit.** On `pythia70m_sparse80/decode_b1` the memory of B is 1.0362 times that of A, above the band `1 + max(0.02, mu)` = 1.0233: a memory loss of B against A on a frozen cell, read in the qualified run `queue/m1-gpu/runs/publication-m1-r3-20261218T0931Z.4.m1-gpu-llm-inference.ba_20261218T102236Z` (measured). The replacement rule lets B replace A only within `max(2 %, mu)` of memory unless the user gives a verdict; the user gave it on 2026-12-18 (promote with the loss written as a limit). No memory no-loss is stated on this cell, and none is stated for this leaf as a whole: the three other cells are within the band (0.997-1.007).
<!-- END HAND-WRITTEN: introduction -->

## Figures

![B / dense, every cell, by export](figures/b_over_dense.png)
![B / dense, map of the grid](figures/b_over_dense_map.png)
![B / A on the frozen cells](figures/b_over_a.png)
![memory ratios](figures/memory.png)

## B against A on the frozen cells

| Cell | status | B / A [interval] | delta | n | time reading | memory B / A (threshold) |
|---|---|---|---|---|---|---|
| `pythia70m_sparse10/decode_b1` | closed | 1.003 [0.981-1.016] | 0.0216 | 8 | no loss | 0.9972 (0.0233) within |
| `pythia70m_sparse10/prefill_b1` | closed | 1.000 [0.990-1.001] | 0.0099 | 8 | no loss | 1.0040 (0.0233) within |
| `pythia70m_sparse80/decode_b1` | closed | 1.002 [0.986-1.023] | 0.0206 | 8 | no loss | 1.0362 (0.0233) loss |
| `pythia70m_sparse80/prefill_b1` | closed | 1.000 [0.999-1.002] | 0.0050 | 8 | no loss | 1.0072 (0.0233) within |

## B against dense, every cell measured

16 cells; `B / dense` median 0.709 [0.445-2.210]; statements: gain 14, loss 2. Below 1, B is faster. A statement needs the cell's band (its `delta`, and the machine's heat band where one is declared). Seconds are the median per call over the item's processes, an absolute figure of that item only.

| Cell | B / dense [interval] | band | n | reading | B s/call | dense s/call | drift of the control |
|---|---|---|---|---|---|---|---|
| `pythia410m_sparse10/decode_b1` | 0.478 [0.475-0.482] | 0.0085 | 6 | gain | 2.162e-02 | 4.483e-02 | 0.000 |
| `pythia410m_sparse10/decode_b4` | 0.445 [0.442-0.448] | 0.0076 | 6 | gain | 4.974e-02 | 1.116e-01 | -0.008 |
| `pythia410m_sparse10/prefill_b1` | 0.580 [0.574-0.584] | 0.0101 | 10 | gain | 4.016e-02 | 6.695e-02 | -0.000 |
| `pythia410m_sparse10/prefill_b4` | 0.688 [0.684-0.699] | 0.0159 | 6 | gain | 8.323e-02 | 1.193e-01 | 0.002 |
| `pythia410m_sparse20/decode_b1` | 0.507 [0.503-0.513] | 0.0117 | 10 | gain | 2.326e-02 | 4.450e-02 | 0.003 |
| `pythia410m_sparse20/decode_b4` | 0.506 [0.502-0.510] | 0.0081 | 6 | gain | 5.700e-02 | 1.104e-01 | -0.007 |
| `pythia410m_sparse20/prefill_b1` | 0.679 [0.669-0.687] | 0.0153 | 6 | gain | 4.863e-02 | 6.777e-02 | -0.002 |
| `pythia410m_sparse20/prefill_b4` | 0.911 [0.904-0.921] | 0.0103 | 6 | gain | 1.124e-01 | 1.191e-01 | -0.006 |
| `pythia410m_sparse80/decode_b1` | 0.733 [0.722-0.756] | 0.0305 | 6 | gain | 3.689e-02 | 4.738e-02 | -0.001 |
| `pythia410m_sparse80/decode_b4` | 0.821 [0.809-0.833] | 0.0149 | 10 | gain | 9.224e-02 | 1.111e-01 | -0.002 |
| `pythia410m_sparse80/prefill_b1` | 1.261 [1.254-1.308] | 0.0369 | 10 | loss | 1.029e-01 | 6.960e-02 | -0.002 |
| `pythia410m_sparse80/prefill_b4` | 2.210 [2.192-2.219] | 0.0079 | 6 | loss | 2.709e-01 | 1.184e-01 | 0.000 |
| `pythia70m_sparse10/decode_b1` | 0.702 [0.692-0.708] | 0.0150 | 8 | gain | 5.084e-03 | 1.124e-02 | 0.015 |
| `pythia70m_sparse10/prefill_b1` | 0.716 [0.705-0.718] | 0.0160 | 8 | gain | 9.891e-03 | 1.468e-02 | -0.018 |
| `pythia70m_sparse80/decode_b1` | 0.737 [0.733-0.756] | 0.0255 | 8 | gain | 5.926e-03 | 1.131e-02 | 0.008 |
| `pythia70m_sparse80/prefill_b1` | 0.853 [0.845-0.857] | 0.0088 | 8 | gain | 1.361e-02 | 1.556e-02 | -0.019 |

## Memory, every memory cell

One memory cell per export and mode, at its largest N (user decision, 2026-12-15). Values are the primary reading of the machine, in MiB; a ratio is stated only beyond `max(2 %, mu)`.

| Cell | B (MiB) | A (MiB) | dense (MiB) | B / A | B / dense | threshold |
|---|---|---|---|---|---|---|
| `pythia410m_sparse10/decode_b4` | 1284.4 | - | 1842.2 | - | 0.6972 | 0.0711 |
| `pythia410m_sparse10/prefill_b4` | 1308.4 | - | 1810.7 | - | 0.7226 | 0.0711 |
| `pythia410m_sparse20/decode_b4` | 1547.6 | - | 1842.6 | - | 0.8399 | 0.0711 |
| `pythia410m_sparse20/prefill_b4` | 1568.4 | - | 1809.2 | - | 0.8669 | 0.0711 |
| `pythia410m_sparse80/decode_b4` | 2668.5 | - | 1842.5 | - | 1.4483 | 0.0711 |
| `pythia410m_sparse80/prefill_b4` | 2610.2 | - | 1808.5 | - | 1.4433 | 0.0711 |
| `pythia70m_sparse10/decode_b1` | 490.9 | 492.2 | 530.6 | 0.9972 | 0.9251 | 0.0233 |
| `pythia70m_sparse10/prefill_b1` | 489.6 | 487.6 | 525.4 | 1.0040 | 0.9319 | 0.0233 |
| `pythia70m_sparse80/decode_b1` | 590.3 | 569.7 | 527.6 | 1.0362 | 1.1188 | 0.0233 |
| `pythia70m_sparse80/prefill_b1` | 586.2 | 582.0 | 521.3 | 1.0072 | 1.1245 | 0.0233 |

## Coverage

Cells measured: 16 (B / A 4, B / dense 16); memory cells 10; cells of the design not measured: 20; cells without a figure: 0.

| Cell | why it has no figure |
|---|---|
| `pythia160m_sparse20/decode_b1` | cut by the design of the request (7 x 2 arms x 3.50 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia160m_sparse20/decode_b4` | cut by the design of the request (7 x 2 arms x 3.50 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia160m_sparse20/prefill_b1` | cut by the design of the request (7 x 2 arms x 3.50 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia160m_sparse20/prefill_b4` | cut by the design of the request (7 x 2 arms x 3.50 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse30/decode_b1` | cut by the design of the request (7 x 2 arms x 7.13 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse30/decode_b4` | cut by the design of the request (7 x 2 arms x 7.13 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse30/prefill_b1` | cut by the design of the request (7 x 2 arms x 7.13 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse30/prefill_b4` | cut by the design of the request (7 x 2 arms x 7.13 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse50/decode_b1` | cut by the design of the request (7 x 2 arms x 8.49 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse50/decode_b4` | cut by the design of the request (7 x 2 arms x 8.49 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse50/prefill_b1` | cut by the design of the request (7 x 2 arms x 8.49 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse50/prefill_b4` | cut by the design of the request (7 x 2 arms x 8.49 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse70/decode_b1` | cut by the design of the request (7 x 2 arms x 9.84 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse70/decode_b4` | cut by the design of the request (7 x 2 arms x 9.84 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse70/prefill_b1` | cut by the design of the request (7 x 2 arms x 9.84 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia410m_sparse70/prefill_b4` | cut by the design of the request (7 x 2 arms x 9.84 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia70m_sparse20/decode_b1` | cut by the design of the request (7 x 2 arms x 2.46 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia70m_sparse20/decode_b4` | cut by the design of the request (7 x 2 arms x 2.46 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia70m_sparse20/prefill_b1` | cut by the design of the request (7 x 2 arms x 2.46 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |
| `pythia70m_sparse20/prefill_b4` | cut by the design of the request (7 x 2 arms x 2.46 s (smoke pubsmoke.20261216T172055Z.m1-gpu-llm-inference.1.dens) |

## Runs

- `ba` item, 4 cells, read for memory and time: `queue/m1-gpu/runs/publication-m1-20261216T194810Z.12.m1-gpu-llm-inference.ba_20261217T133633Z`
- `dense` item, 12 cells, read for memory and time: `queue/m1-gpu/runs/publication-m1-20261216T194810Z.13.m1-gpu-llm-inference.dense_20261217T134410Z`
- `ba` item, 4 cells, read for memory: `queue/m1-gpu/runs/publication-m1-r3-20261218T0931Z.4.m1-gpu-llm-inference.ba_20261218T102236Z`
- `dense` item, 6 cells, read for memory: `queue/m1-gpu/runs/publication-m1-r3-20261218T0931Z.5.m1-gpu-llm-inference.dense_20261218T102406Z`

(paths relative to the state folder of the bench)

<!-- BEGIN HAND-WRITTEN: limits -->
## Limits

- The limits that apply to every leaf are in [`../../../../../RESULTS.md`](../../../../../RESULTS.md) (one machine of each kind, cells cut or undeclared, a bridging cost declared per leaf, parity is that of the prerequisites, the bench is not distributed).
<!-- END HAND-WRITTEN: limits -->

# HFFN — CPU runtime on x86_64

CPU inference runtime for fixed-support sparse FFNs in the HFFN (Hidden-FFN) format, on x86_64 (AVX2/FMA). This
folder contains the runtime (a Python loader on top of the C++ kernel of `../../common/kernels`), the parity checks
and the benchmarks. The generator and the fingerprints of the test layers are shared (`../../../../common/ffn`).
The kernel runs on an adjustable number of threads T (1 to 64, at most 8 by default).

Results: [RESULTS.md](RESULTS.md) (this leaf) and [`../../../../RESULTS.md`](../../../../RESULTS.md) (protocol and limits of the whole tree).

## Scope

| | |
|---|---|
| Degree of optimisation | one kernel, vectorised over the token lanes with AVX2/FMA (always compiled with `-mavx2 -mfma`; a scalar build exists only as a labelled control), T threads on a persistent pool, deterministic reductions. A block of `N` tokens is one native call, for every `N`. No AVX-512, AMX, BF16 or INT8 path. Not tuned beyond that: optimisation proposals estimated above 2 % are not done and are not claimed. |
| Hardware | Linux x86_64, glibc, g++ >= 9. Measured on one machine only: a shared OVH cloud VM, AMD EPYC-Milan, 8 vCPU, Linux 6.8, glibc 2.39 (the figures of RESULTS.md). Not validated with clang or on an Intel processor. |
| Models | An isolated FFN layer given in the compact hidden-major layout (`hffn_ffn_layers.synth.CompactLayer`), GELU (exact), float32. Tested on three synthetic layers (d_model 256 and 512, about 10 % density) and measured on isolated FFN cells of the shared exports (RESULTS.md). No real model here: the LLM use of the kernel is the business of the x86 LLM leaves. |
| Results | [RESULTS.md](RESULTS.md); each figure carries its evidence class and the name of its qualified run. |

## What HFFN computes

```
y = W_down · gelu(W_up · x + b_up) + b_down        (exact GELU, float32)
```

The sparse FFN is stored **per hidden neuron**: each neuron `r` owns its active incoming connections
`(up_idx, up_val)`, its bias `b_up[r]` and its active outgoing connections `(down_idx, down_val)`. The result is
that of the original sparse FFN; only the layout and the scheduling change. `W_up`, `W_down` and dense masks are
never materialised. Only `x`, `h`, `y` and the reduction buffers are dense.

## Contents

```
../../common/kernels/hffn_compact_g4_inference.cpp   the kernel, shared by the x86 leaves: AVX2/FMA lanes, T threads
hffn/                   Python loader (ctypes) and tools
  compact.py            CompactKernel: routes, work buffers (one native call per block of N tokens)
  build.py              g++ compilation -> build/ (name = hash of the command and the source)
  checks.py             parity contract (python -m hffn.checks)
  provenance.py         hashes of the kernel and of the files of this folder (python -m hffn.provenance)
reference/              sources.json (origin and hash of the kernel)
../../../../common/ffn/      shared test layers, outside this folder, imported as `hffn_ffn_layers` (`import hffn` puts it on `sys.path`): synth.py (generator of the synthetic layers, PCG64, reproducible), layers.py (the test layers, checked against reference/fingerprints.json), reference.py (float64 oracle), dense.py (dense PyTorch reference, benchmarks and tests only), reference/fingerprints.json (the pinned test layers)
tests/                  pytest: parity (including T = 1, 2, 3, 8), bits, memory, absence of PyTorch; test_coverage.py (unittest,
                        standard library): the planning and guard functions of the check; test_rounding_bound.py (unittest,
                        numpy): the bound against float32 evaluations in four orders, the substituted computation exact
                        in four orders, the float64 products against the compact sums
check_exports.py        every-export check on the real exports, untimed: this leaf's kernel against the float64 oracle under a
                        per-output rounding bound, and on substituted exact values bit for bit; gating positive controls
rounding_bound.py       the check's float64 oracle and the per-output float32 forward error bound (numpy)
exact_structure.py      the substituted integer values and their exact result (float64 products)
coverage.py             the check's coverage and machine guard (standard library only)
RESULTS.md              the figures of this version, with their provenance
```

The folder reaches the kernel through the nearest ancestor that holds `common/kernels/`: it is meant to be used
(and copied) as part of the `runtime/` tree (`runtime/cpu/x86/common/kernels` and `runtime/common/ffn` above this leaf).

## Requirements

- Linux x86_64, `g++` ≥ 9 (C++17), a CPU with AVX2 and FMA (`-mavx2 -mfma` is always passed).
- Runtime: Python ≥ 3.10 and numpy. The kernel depends only on libstdc++, libm/libmvec and libc. PyTorch is
  **not** needed.
- Tests and benchmarks: `torch` (CPU), `scipy`, `pytest`, for the dense references.

```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy                         # runtime only
pip install -r requirements.txt           # tests and benchmarks
# (CPU wheels: pip install torch --index-url https://download.pytorch.org/whl/cpu)
```

## Quick start

```bash
python -m pytest -q                        # < 1 min, compilation included
python -m hffn.checks                      # detailed parity per test layer
```

```python
import numpy as np
from hffn import layers
from hffn.compact import CompactKernel

layer, case = layers.load("irreg_512_2048")         # or your own CompactLayer
kernel = CompactKernel(layer, hidden_owned=False)    # compiles the shared kernel at the first call; threads=8 to fix T
x = np.random.default_rng(0).standard_normal((32, layer.d_model), dtype=np.float32)
y = kernel.forward(x)                                # [N, d_model] float32, recommended route
```

A layer is built with `hffn_ffn_layers.synth.CompactLayer`, in the canonical hidden-major layout: `groups` int32[5]
(partition of the neurons into 4 groups), `up_offsets` / `down_offsets` int32[d_ff + 1], `up_idx` / `down_idx`
int16, `up_val` / `down_val` / `b_up` / `b_down` float32.

## The runtime

T groups of hidden neurons (G4 is T = 4), one thread per group: the calling thread plus T - 1 threads of a
persistent pool. Computations are vectorised over the token lanes (contiguous `N` axis in the transposed
`[feature, N]` layout). Up to 96 tokens, the batch of a row stays in ymm registers; batch tails use AVX2 masks.

- **Number of threads**: `CompactKernel(layer, threads=T)`. By default, T is the number of CPUs of the process's
  affinity mask, capped at 8 (`hffn.compact.default_threads`). The loader computes the partitions for T: hidden
  neurons in T contiguous blocks of equal size (for T = 4, these are the G4 groups of the test layers), output
  features in T blocks with the same number of edges.
- **Bits and T**: `decode` and `dual` give exactly the same outputs for every T (each hidden value and each output
  is computed by a single thread, in slot order). `baseline` reduces T partial outputs: its bits depend on T,
  within the tolerance.
- **Bits and batch** (AVX2 builds on glibc): every GELU goes through the same 8-way `erff` function of libmvec.
  The output of a token on the `dual` route depends neither on N nor on its position in the batch.
- **Model memory**: the recommended routes read only the up arrays and the inverted scheme.
  `CompactKernel(layer, hidden_owned=False)` does not keep the down arrays stored per neuron (a third of the
  model); the `baseline` route is then unavailable. `model_bytes(route)` gives the bytes read by a route.
- **Pool**: a single pool per process, shared by all kernels. Its workers are created at the first call that
  needs them. A call on T groups uses the first T - 1; the others ignore it. The task is published through the
  atomic generation counter and read without a lock. One call at a time per process.

| Route | When | Principle |
|---|---|---|
| `decode` | N = 1 (recommended) | up per group of neurons, then down per output feature on the inverted scheme; no transposition, no private buffer, no reduction |
| `dual` | N ≥ 2 (recommended) | up per neuron, then down per output feature following an inverted scheme (no reduction) that carries, per edge, the hidden neuron and the down weight in output order; from N · d = 12,288, the input and output transpositions are done by the output groups, each for the rows it owns |
| `baseline` | N ≥ 2 | up and down per neuron; each group zeroes its slice of `y_local[T, d, N]`, then the reduction is split by output features; slower than `dual` on the measured cases |

The `baseline` route is HFFN execution in the strict sense: one hidden neuron, one thread, for both projections.
The recommended routes keep the up projection per hidden neuron and distribute the down projection per output
feature, over the same edges. This is the mechanism of the compact inverse reduction routes of the WANDA article.

- `forward(x)` picks the recommended route (`hffn.compact.recommended_route`); `forward(x, route)` forces a route.
- A block of N tokens is one native call, for every N (no split in the loader); the 96-token tile lives inside the kernel.
- Work buffers are shared by role, sized for the largest N seen, and allocated outside the hot path. `y_t` reuses
  `x_t`. They take about 10 kB per token of the largest block. They start on a 64-byte boundary
  (`WORK_ALIGNMENT`): with numpy's 16-byte alignment, the kernel time depended on the address returned by malloc.
- Pool threads wait actively at most 100 µs after each call, then sleep. This duration is set at compile time:
  `HFFN_CXXFLAGS="... -DHFFN_POOL_SPIN_NS=<ns>"`.
- `kernel_ns(n)` gives the phase times measured inside the kernel for the last call at batch `n`.

**Compilation**: `hffn/build.py` runs `g++ -O3 -ffast-math -std=c++17 -fPIC -shared -pthread $HFFN_CXXFLAGS`.
Changing flags recompiles: the library name contains the hash of the command. The same source also has a
compile-time scheduler on an OpenMP team (`-DHFFN_GROUPS_OPENMP -fopenmp`), which is the choice of the x86 LLM
leaf running inside PyTorch's OpenMP team; it is neither built nor measured here.

## Parity contract

On each route and each N, the kernel must stay within **2e-5** absolute error (outputs of magnitude ~6) of the
float64 oracle (`hffn_ffn_layers/reference.py`, in `runtime/common/ffn`); the gaps measured on this tree are in RESULTS.md. With `-ffast-math` and FMA
contraction, the bits depend on the compiler: parity is a tolerance, not a binary equality. Do not relax the
tolerance to make a kernel pass.

The tests also check that the generated test layers and the benchmark inputs have the pinned fingerprints
(`common/ffn/reference/fingerprints.json`): every check and every benchmark runs on the same layers and the same inputs.

## Test layers

| Layer | d_model | d_ff | up/down degree | support | up + down edges |
|---|---|---|---|---|---|
| `homog_256_1024` | 256 | 1024 | 26 | homogeneous | 53,248 |
| `homog_512_2048` | 512 | 2048 | 51 | homogeneous | 208,896 |
| `irreg_512_2048` | 512 | 2048 | 0 to 102 (mean ~51) | irregular, WANDA-like | ~209,000 |

These layers are synthetic (about 10 % density) and nothing is stored: `hffn_ffn_layers/synth.py` generates each one from its
case parameters and seed with numpy's PCG64 generator, and `hffn_ffn_layers.layers.load(name)` refuses a layer or an input
whose fingerprint differs from `common/ffn/reference/fingerprints.json`. `layers.make_input(case, n)` regenerates the
benchmark inputs deterministically. `import hffn` then `hffn_ffn_layers.layers.main()` checks the three layers.

## How it is checked

The every-export check runs on the real exports, on Linux x86_64 with AVX2 and FMA, without timing:

```bash
python -B coverage.py guard                     # refuses a machine or interpreter that cannot serve the check
HFFN_ASSETS=<assets> python -B check_exports.py --out <folder> [--scope full|sampled]
```

`--scope sampled` covers layers 0, `L // 2` and `L - 1` of every export, `full` every layer. Nothing is read outside
`HFFN_ASSETS` (or `--assets`), which holds `pythia/exports/`. The gates are those of the layer level of the accuracy
rules of the check; a failure is a result, reported as such, and nothing in a gate
is calibrated on a result.

The referee of both gates (the oracle, the bound and the exact result) is computed as float64 matrix products over the
layer's values scattered into `W_up` and `W_down` (`rounding_bound.Float64Layer`, `exact_structure.expected`). These
matrices belong to the check alone, like the dense float32 control's; no HFFN path builds or reads them.

- **Gate 1, per-output rounding bound, real values** (`rounding_bound.py`). Every output of every token satisfies
  `|y_kernel - y_oracle| <= bound`, with `y_oracle` the float64 oracle `rounding_bound.Float64Layer.forward`, a second
  implementation of the equation of `hffn_ffn_layers.reference.forward`, held against it by
  `tests/test_rounding_bound.py`. The bound is computed in float64 for any summation order, with or without FMA
  contraction:
  - `gamma_k` on the up and down inner products, bias counted, with `u = 2^-24 + 2^-53`;
  - the up error carried through GELU by its Lipschitz constant 1.13;
  - GELU's own error from the 4-ulp maximum glibc documents for x86_64 libmvec (manual section 19.7);
  - `2^-125` per operation for flush-to-zero.
- **Gate 2, exact structure, substituted values** (`exact_structure.py`). The kernel is built on each layer's own
  support with up weights 1, up biases in {8..15}, down weights +-1, down biases in {-3..3} and inputs in {1, 2}. Every
  `z` is an integer >= 8, so GELU returns it, and every partial sum stays below `2^24`, a condition checked per layer.
  The output must equal the exact result bit for bit. A missing or misplaced down slot moves an output by >= 8, a
  missing up slot by >= 1.
- **Positive controls, gating.** On layers 0, `L // 2` and `L - 1` of every export, at `N = 1` (`decode`) and `N = 8`
  (`baseline`, `dual`), a fault injected into a copy of the layer must be detected: the down slot of largest
  `|w| max|h|` zeroed (gate 1), one down slot and one up slot zeroed, drawn from a seed (gate 2). The gate 1 `up` fault
  is recorded as a diagnostic: the bound sees it for certain on 55 of 108 cases only (estimated before the run).
- **Diagnostics, ungated.** Per row: the relative error, error/bound, the bound (minimum, median, at the largest error),
  the former `2e-5` constant and whether it held, and the float32 dense control's own distance
  (`hffn_ffn_layers.dense.DenseTorch`) with its error/bound.
- **Batch sizes: 1, 7, 8, 97, 128** (the decode route, a lane tail, the first tile, 96 + 1 and 96 + 32 across the tile
  edge, and the largest block).
- **Coverage fixed before the loops.** The layer folders must be `layer0` .. `layer{L-1}`, with L = 6, 12, 24 for
  `pythia70m`, `pythia160m`, `pythia410m`. Rows (2,268 full, 486 sampled) and controls are written into `manifest.json`
  before the first export is read. A shorter run or a different layout fails; a run off the defaults is a `subset`
  coverage and says so.
- **Exit.** `0` requires complete coverage, no failed row, every gating control detected and the final line
  `check_exports: PASSED`.
- **Record.** `<out>/` holds `rows.jsonl`, `controls.jsonl`, `provenance.json` and `manifest.json`.
- **Machine guard.** `coverage.py guard` requires Linux, `x86_64`, `avx2` and `fma` in `/proc/cpuinfo`; with
  `--envs-root` (or `HFFN_ENVS_ROOT`) it also requires the interpreter to live under that folder.

**Outcome** (measured; full check of the files of this version, tower, 2026-12-16, 9.2 min, one process, turbo off):
2,268 of 2,268 rows pass both gates, 0 output off in gate 2, 486 of 486 gating controls detected, error/bound median
2.4e-4 [1.9e-5-9.5e-3] (`decode` 7.1e-5, `baseline` 1.6e-4, `dual` 4.7e-4, medians). Under the former constant `2e-5`
the same exports gave 203 rows over (`dual` 186, `baseline` 17), a summation-order effect on outputs of scale up to
about 85. This publication does not rerun the check: it is a prerequisite of the version, bound by the digest in
`runtime/RESULTS.md`.

## Measurement

This version ships no timing script. The figures of `runtime/RESULTS.md` and of the `RESULTS.md` of this leaf were
produced by a bench that is not distributed: they can be read here, not regenerated from this tree. Whatever is measured
again must follow the protocol stated in `runtime/RESULTS.md` (arms, copy control, stop rule, noise band, memory
reading); a timing of this leaf that does not follow it is not comparable with those figures.

Measurement notes (each corrects an observed bias):

- Compare two kernel variants on the time measured inside the kernel, without the Python/ctypes overhead. Compare HFFN
  with dense in wall time, with the same Python entry point.
- Never interleave, call by call, methods that wait actively (HFFN pool, OpenMP, OpenBLAS): alternate by blocks, with a
  pause between blocks, including after the parity check that precedes the first block.
- Warm each block up for a duration (5 ms at least), not only a number of calls: after a pause, all methods run about
  twice as slowly for 1 to 2 ms.
- Align the work buffers: with numpy's alignment, two instances of the same kernel differed by 0.93 to 1.22 depending on
  the buffer address. An A/A test (two identical copies) must return a ratio close to 1 before any comparison.
- Fix the glibc `mmap` threshold for memory measurements.
- `torch.compile`: the recompilation limit is raised, otherwise PyTorch silently falls back to eager mode after 8 batch
  sizes.
- `-mavx2 -mfma` is the reference configuration. `-march=native` (AVX-512) is not part of it.

## Results

See [RESULTS.md](RESULTS.md): the published run of this leaf, its figures and its limits, and [`../../../../RESULTS.md`](../../../../RESULTS.md) for the protocol, the noise band and the limits that apply to every leaf. The ratios hold for that machine and those cells; they are not general speed-ups.

## Known limits

- **Measurements**: one machine, one boot, isolated FFN cells only. Nothing is validated with clang, on an Intel
  processor, or with AVX-512 with this code; the test layers are synthetic with d <= 512 and about 10 % density.
- **Pool**: after a long idle period, a call pays for waking the threads and for the cores leaving idle (time
  about doubled for 1 to 2 ms).
- **Threads**: partitions are balanced by number of neurons (up) and of edges (output): on these layers, the
  most loaded group exceeds the mean by at most 5 % at T = 8. A real support whose degrees depend on the neuron
  index would need a partition by cost.
- **Model**: the inverted scheme is half of the model read by the recommended routes. It holds, per edge, a 2-byte
  hidden index and the 4-byte down weight in output order (6 bytes). The same weights stored per neuron are only
  used by the `baseline` route; a layer holds the per-neuron order only, and the inverted scheme is built at load
  time.
- **GELU**: glibc returns different bits for scalar `erff` and for vector `erff` (libmvec) on 31 % of float
  values (exhaustive test on glibc 2.39, not repeated by the tests of this folder). AVX2 builds use the 8-way
  version everywhere; their bits therefore differ from those of a scalar-`erf` build, within the tolerance.
  Outside glibc the GELU goes back through scalar `erf` and independence from position is no
  longer guaranteed.
- **`baseline` route**: a reference route, slower than `dual` on the cases it was compared on. Part of the gap is
  attributed to accumulation in memory (one read and one write per edge); the rest is not isolated (hypothesis).
- **Not explored**: hand-written AVX-512 path, AMX, BF16 and INT8 (outside the 2e-5 tolerance), T(N) policy,
  output provided by the caller (`out=`).

## Provenance

`reference/sources.json` gives the origin and the SHA-256 of the kernel and the list of changes since the kernel
it derives from. The runtime was ported to x86_64 from the HFFN compact kernel of the Apple M1 CPU runtime.
`python -B -m hffn.provenance` prints the tree digest, the kernel hash and the number of files; on this version it
prints `tree_sha256=500b3c67c181d7f5ae94b646c0c5af1b95537ba7f8737ec39aabc24020bba779` (35 files).

## License

MIT, like the original kernels. The license is the file `LICENSE` at the root of the `runtime/` folder (`../../../../LICENSE` from this folder); it covers the whole `runtime/` tree: the kernel, this leaf, the shared Pythia level and the x86 LLM inference leaf.

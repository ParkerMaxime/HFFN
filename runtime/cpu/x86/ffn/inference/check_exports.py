"""Every-export parity check of the x86 FFN inference leaf (untimed: no duration, no memory figure).

For every export of the assets folder and for every layer of it (or the layers a scope covers), two
gates of the accuracy rules at the layer level, on every batch size
and route:

- *Rounding bound, real values.* The compact kernel of this leaf against the float64 oracle of the direct
  equation (`rounding_bound.Float64Layer.forward`, the equation of the shared `hffn_ffn_layers.reference`
  evaluated as float64 products): every output of every token within `Float64Layer.bound`, the forward error
  bound of a float32 evaluation of the same equation in any summation order.
- *Exact structure, substituted values.* The kernel built on the export's own support with the integer
  values of `exact_structure` (float32 computation exact in every order): its output equal to the exact
  int64 result on every output.

Both are declared before any run and never calibrated on a result: a failure is a result, reported as
such.

*The gate can fail* (same rule): on the layers of the sampled scope (`coverage.layer_indices("sampled")`)
of every export, at `CONTROL_N` and on every route they reach, faults are injected into a copy of the
layer and must be detected (`CONTROLS`): on the real values, the down slot of largest `|w| max_t |h_t|`
zeroed must exceed the bound on at least one output (`rounding_bound.largest_down_slot`, on that batch's
own input); on the substituted values, one down slot and one up slot (of a hidden neuron with down slots)
drawn from a fixed seed, zeroed, must change at least one output (`exact_structure.fault`). An undetected
gating fault fails the run. The up slot of largest `|u| max_t |x_t|` zeroed on the real values is recorded
as a diagnostic only (`DIAGNOSTIC_CONTROLS`: the bound does not see it for certain on
about half of the sampled layers, estimated). Each control row also records the fraction of the
layer's down slots whose loss the bound detects for certain on that input
(`rounding_bound.detectable_down_fraction`).

Recorded per row, ungated, as diagnostics: the former constant (`hffn.checks.ATOL`, 2e-5) and whether it
held, the relative error (`error / max|float64|`), the largest ratio of the error to the bound, the bound
at the largest error, and the float32 dense control's own distance to float64 and largest ratio to the
bound on the same layer and input (`hffn_ffn_layers.dense.DenseTorch`).

Coverage is fixed before any export is read: the layer folders of an export must be
`layer0` .. `layer{L-1}` (`coverage.check_layout`), the number of rows is
`sum over exports of layers x routes(n)` and the number of controls is
`sum over exports of sampled layers in scope x len(CONTROLS) x routes(n)` over `CONTROL_N`. A run that produces
fewer rows or controls, or a layout that differs, fails. A run whose models, densities, layers or batch
sizes differ from the declared defaults is a `subset` coverage and says so in its final line and in its
manifest; the layer scope (`full` or `sampled`) is stated apart, as the first line of the log.

The float64 oracle, the bound and the exact structure are float64 matrix products over the layer's values scattered
once per layer into the activation space (`rounding_bound.Float64Layer`, `rounding_bound.scatter`): their temporaries
are `N x d_ff` and `N x d_model`, so no token chunking. The
batch sizes are (1, 7, 8, 97, 128): the decode route, a lane tail, the tile edges 96 + 1 and 96 + 32, and
128.

The export reader is the shared one, `hffn_ffn_training.layer`: it reads the
`hffn_training_compact_g4_v2` files and hands back the compact arrays. It is a check utility only: no
training runtime is built or executed, and the forward is this leaf's own kernel
(`hffn.compact.CompactKernel`).

Inputs: a fixed-seed normal draw per batch size (`default_rng(712 + n)`); an export carries no input of
its own, so the seed is stated here rather than inherited.

The kernel leaf is this folder.

Usage::

    python -B check_exports.py --out DIR [--assets DIR] [--scope full|sampled]
                               [--models ...] [--densities ...] [--layers ...] [--n ...]

Writes `<out>/rows.jsonl` (one row per export, layer, batch size and route), `<out>/controls.jsonl` (one
row per positive control, gating or diagnostic), `<out>/provenance.json` (the exports read with the SHA-256 of their
`manifest_compact_g4_v2.json`, the constants of the bound, the interpreter, the versions, the machine and
its thread count) and `<out>/manifest.json` (status, planned, done, controls planned, done and detected,
coverage, layers scope, exit). Prints one line per row and per control and a final
`check_exports: PASSED` or `check_exports: FAILED`. Fails closed: exit 0 only when every planned row ran
and passed and every planned control ran and was detected. `check.sh` writes `EXIT` from that code.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import socket
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LEAF = HERE
sys.path.insert(0, str(LEAF))
sys.path.insert(0, str(HERE))

import coverage  # noqa: E402  (pure planning: no numpy, no torch)

RUNTIME = next((p for p in LEAF.parents if (p / "common/ffn/hffn_ffn_layers").is_dir()), None)
if RUNTIME is None:
    raise SystemExit("the runtime tree (a parent holding common/ffn/hffn_ffn_layers) was not found")
# The shared Pythia modules (`hffn_pythia.compact_format`, which the shared export reader imports),
# the shared export reader (a check utility, not a runtime path) and the shared test layers.
PYTHIA = next((p / "common/pythia" for p in LEAF.parents if (p / "common/pythia/hffn_pythia").is_dir()), None)
if PYTHIA is None:
    raise SystemExit("the shared Pythia level (common/pythia/hffn_pythia) was not found")
sys.path.insert(0, str(PYTHIA))
sys.path.insert(0, str(RUNTIME / "cpu/common/ffn/training"))

from hffn import checks  # noqa: E402  (puts the shared layers and bounds on sys.path)
from hffn.compact import CompactKernel  # noqa: E402
from hffn_ffn_layers import dense  # noqa: E402
from hffn_ffn_layers.synth import CompactLayer  # noqa: E402
from hffn_ffn_training.layer import export_layers, load  # noqa: E402

import exact_structure  # noqa: E402
import rounding_bound  # noqa: E402

FORMER_ATOL = checks.ATOL  # diagnostic only since 2026-12-14
SEED = 712
CONTROL_N = (1, 8)  # the decode route, then the baseline and dual routes
# Positive controls that gate: (gate, fault). ("bound", "up") is recorded as a diagnostic only (the bound does not see it for certain).
CONTROLS = (("bound", "down"), ("structure", "down"), ("structure", "up"))
DIAGNOSTIC_CONTROLS = (("bound", "up"),)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compact(layer) -> CompactLayer:
    """The leaf's numpy layer from the shared reader's torch tensors (same arrays, same dtypes)."""
    a = lambda t: np.ascontiguousarray(t.detach().cpu().numpy())  # noqa: E731
    return CompactLayer(
        d_model=int(layer.d_model), d_ff=int(layer.d_ff), groups=a(layer.groups).astype(np.int32),
        up_offsets=a(layer.up_offsets).astype(np.int32), up_idx=a(layer.up_idx).astype(np.int16),
        up_val=a(layer.up_val).astype(np.float32), b_up=a(layer.b_up).astype(np.float32),
        down_offsets=a(layer.down_offsets).astype(np.int32), down_idx=a(layer.down_idx).astype(np.int16),
        down_val=a(layer.down_val).astype(np.float32), b_down=a(layer.b_down).astype(np.float32))


def faulty(layer: CompactLayer, fault: str, x: np.ndarray, referee) -> tuple[CompactLayer, int]:
    """A copy of the layer with one slot zeroed by the rule of the fault (module docstring)."""
    if fault == "down":
        slot = rounding_bound.largest_down_slot(layer, x, referee)
        values = layer.down_val.copy()
        values[slot] = 0.0
        return dataclasses.replace(layer, down_val=values), slot
    slot = rounding_bound.largest_up_slot(layer, x)
    values = layer.up_val.copy()
    values[slot] = 0.0
    return dataclasses.replace(layer, up_val=values), slot


def judge(y: np.ndarray, expected: np.ndarray, limit: np.ndarray) -> dict:
    error = np.abs(y.astype(np.float64) - expected)
    finite = bool(np.isfinite(y).all())
    ratio = error / limit
    at = np.unravel_index(int(np.argmax(error)), error.shape)
    return {"finite": finite, "max_abs_error": float(error.max()), "ratio_max": float(ratio.max()),
            "bound_at_max_error": float(limit[at]), "over": int((error > limit).sum()),
            "within": finite and bool((error <= limit).all())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, default=Path(os.environ["HFFN_ASSETS"]) if "HFFN_ASSETS" in os.environ else None, required="HFFN_ASSETS" not in os.environ)
    parser.add_argument("--models", nargs="*", default=list(coverage.MODELS))
    parser.add_argument("--densities", type=int, nargs="*", default=list(coverage.DENSITIES))
    parser.add_argument("--layers", type=int, nargs="*", help="layer indices (default: the scope's layers)")
    parser.add_argument("--scope", choices=coverage.SCOPES, default="full")
    parser.add_argument("--n", type=int, nargs="*", default=list(coverage.N_VALUES))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    coverage_scope = coverage.scope_of(args.models, args.densities, args.layers, args.n)
    exports_root = args.assets / "pythia/exports"
    rows_path = args.out / "rows.jsonl"
    controls_path = args.out / "controls.jsonl"
    manifest_path = args.out / "manifest.json"

    # Coverage first: the layout, the number of rows and of controls, before any export is read.
    plan = []
    for model in args.models:
        for density in args.densities:
            export = f"{model}_sparse{density}_ffn_only"
            paths = export_layers(exports_root / export / "export")
            count = coverage.check_layout([p.parent.name for p in paths], model)
            indices = (sorted({i % count for i in args.layers}) if args.layers is not None
                       else coverage.layer_indices(args.scope, count))
            controlled = sorted(set(indices) & set(coverage.layer_indices("sampled", count)))
            plan.append((export, paths, indices, controlled))
    planned = sum(len(indices) * len(coverage.routes(n)) for _, _, indices, _ in plan for n in args.n)
    controls_planned = sum(len(controlled) * len(CONTROLS) * len(coverage.routes(n))
                           for _, _, _, controlled in plan for n in CONTROL_N)
    if planned == 0 or controls_planned == 0:
        raise SystemExit("no row or no control planned: nothing to check")

    constants = {name: getattr(rounding_bound, name)
                 for name in ("UNIT", "TINY", "GELU_LIPSCHITZ", "ERF_ULPS", "GELU_FACTOR")}
    provenance = {
        "exports": {export: sha256(exports_root / export / "export/manifest_compact_g4_v2.json")
                    for export, _, _, _ in plan},
        "assets": str(args.assets), "leaf": str(LEAF), "python": sys.executable, "prefix": sys.prefix,
        "numpy": np.__version__, "torch": __import__("torch").__version__,
        "host": socket.gethostname(), "machine": platform.machine(), "system": platform.system(),
        "threads": os.cpu_count(), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "coverage": coverage_scope, "layers_scope": args.scope, "n": list(args.n),
        "gate": "per-output rounding bound on the real values and exact structure on substituted values "
                "(accuracy rules, layer level)",
        "bound_constants": constants, "former_atol_diagnostic": FORMER_ATOL,
        "controls": {"n": list(CONTROL_N), "gating": [list(c) for c in CONTROLS],
                     "diagnostic": [list(c) for c in DIAGNOSTIC_CONTROLS], "layers": "sampled scope"},
        "structure_seeds": "values SEED * 1000 + layer, inputs SEED + 2000 + n, faults SEED + 3000 + n",
        "seed": SEED, "oracle": "rounding_bound.Float64Layer.forward (the direct equation, float64 products)",
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    manifest = {"status": "running", "planned": planned, "done": 0, "controls_planned": controls_planned,
                "controls_done": 0, "controls_detected": 0, "coverage": coverage_scope,
                "layers_scope": args.scope, "complete": False, "exit": None}
    manifest_path.write_text(json.dumps(manifest) + "\n")

    done = failed = controls_done = detected = 0
    with rows_path.open("w") as rows, controls_path.open("w") as controls:

        def control_row(record: dict, gating: bool) -> None:
            nonlocal controls_done, detected
            record["gating"] = gating
            controls.write(json.dumps(record) + "\n")
            controls.flush()
            if gating:
                controls_done += 1
                detected += record["detected"]
            print(f"control {record['export']}/layer{record['layer']} N{record['n']} {record['route']} "
                  f"{record['gate']} {record['fault']} slot {record['slot']}: {record['outputs_off']} outputs off "
                  f"-> {'DETECTED' if record['detected'] else 'MISSED'}{'' if gating else ' (diagnostic)'}",
                  flush=True)

        for export, paths, indices, controlled in plan:
            for index in indices:
                layer = compact(load(paths[index]))
                kernel = CompactKernel(layer)
                control = dense.DenseTorch(layer)
                referee = rounding_bound.Float64Layer(layer)
                integer = exact_structure.substitute(layer, SEED * 1000 + index)
                integer_kernel = CompactKernel(integer)
                cases = {}
                for n in sorted(set(args.n) | (set(CONTROL_N) if index in controlled else set())):
                    x = np.random.default_rng(SEED + n).standard_normal((n, layer.d_model), dtype=np.float32)
                    expected = referee.forward(x)
                    limit = referee.bound(x)
                    xi = exact_structure.inputs(n, layer.d_model, SEED + 2000 + n)
                    exact = exact_structure.expected(integer, xi)
                    cases[n] = (x, expected, limit, xi, exact)
                    if n not in args.n:
                        continue
                    scale = float(np.abs(expected).max()) or 1.0
                    dense32 = judge(control.forward(x), expected, limit)
                    for route in coverage.routes(n):
                        result = judge(kernel.forward(x, route), expected, limit)
                        y_exact = integer_kernel.forward(xi, route)
                        structure_off = int((y_exact != exact).sum())
                        structure_pass = bool(np.isfinite(y_exact).all()) and structure_off == 0
                        row = {"export": export, "layer": index, "n": n, "route": route,
                               "max_abs_error": result["max_abs_error"],
                               "relative": result["max_abs_error"] / scale,
                               "ratio_max": result["ratio_max"],
                               "bound_at_max_error": result["bound_at_max_error"],
                               "bound_min": float(limit.min()), "bound_median": float(np.median(limit)),
                               "outputs_over_bound": result["over"], "finite": result["finite"],
                               "pass_bound": result["within"],
                               "structure_outputs_off": structure_off, "pass_structure": structure_pass,
                               "former_atol": FORMER_ATOL,
                               "former_atol_held": result["max_abs_error"] <= FORMER_ATOL,
                               "dense32_error": dense32["max_abs_error"],
                               "dense32_ratio_max": dense32["ratio_max"],
                               "pass": result["within"] and structure_pass}
                        rows.write(json.dumps(row) + "\n")
                        rows.flush()
                        done += 1
                        failed += not row["pass"]
                        print(f"{export}/layer{index} N{n} {route}: max|y-float64| "
                              f"{result['max_abs_error']:.3e} (relative {row['relative']:.2e}), "
                              f"max error/bound {result['ratio_max']:.3e}, dense32 error/bound "
                              f"{dense32['ratio_max']:.3e}, structure {structure_off} outputs off -> "
                              f"{'PASSED' if row['pass'] else 'FAILED'}", flush=True)
                    manifest["done"] = done
                    manifest_path.write_text(json.dumps(manifest) + "\n")
                for n in CONTROL_N if index in controlled else ():
                    x, expected, limit, xi, exact = cases[n]
                    fraction = rounding_bound.detectable_down_fraction(layer, x, limit, referee)
                    for gate, kind in CONTROLS + DIAGNOSTIC_CONTROLS:
                        if gate == "bound":
                            broken, slot = faulty(layer, kind, x, referee)
                        else:
                            broken, slot = exact_structure.fault(integer, kind, SEED + 3000 + n)
                        broken_kernel = CompactKernel(broken)
                        for route in coverage.routes(n):
                            y = broken_kernel.forward(x if gate == "bound" else xi, route)
                            if gate == "bound":
                                result = judge(y, expected, limit)
                                off, seen, ratio = result["over"], not result["within"], result["ratio_max"]
                            else:
                                off = int((y != exact).sum())
                                seen, ratio = off > 0, None
                            control_row({"export": export, "layer": index, "n": n, "route": route,
                                         "gate": gate, "fault": kind, "slot": slot, "outputs_off": off,
                                         "ratio_max": ratio, "detected": seen,
                                         "down_slots_detectable_fraction": fraction},
                                        (gate, kind) in CONTROLS)
                        del broken_kernel
                    manifest.update(controls_done=controls_done, controls_detected=detected)
                    manifest_path.write_text(json.dumps(manifest) + "\n")
                del kernel, integer_kernel, referee

    complete = done == planned and controls_done == controls_planned
    code = 0 if (complete and failed == 0 and detected == controls_planned) else 1
    manifest.update(status="passed" if code == 0 else "failed", done=done, exit=code, complete=complete,
                    rows_failed=failed, controls_done=controls_done, controls_detected=detected)
    manifest_path.write_text(json.dumps(manifest) + "\n")
    print(f"check_exports: {'PASSED' if code == 0 else 'FAILED'} "
          f"({done}/{planned} rows, {failed} failed; controls {detected}/{controls_planned} detected, "
          f"{controls_done} run; coverage {'complete' if complete else 'INCOMPLETE'}, layers scope "
          f"{args.scope}, coverage scope {coverage_scope})", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())

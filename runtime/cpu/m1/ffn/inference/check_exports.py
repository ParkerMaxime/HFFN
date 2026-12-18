"""Every-export parity check of the M1 CPU FFN inference leaf: the ``{y, z, h}`` entry of the compact G4 kernel on the 19
homogeneous exports, against a float64 reference, at ``N`` in {1, 4, 8, 128, 130}, with ``gap_rel <= BOUND`` (1e-4).

The entry under test is ``hffn_inference_runtime.dual_entry.InferenceKernel.forward_dual_slots_nt``: DUAL at every N but
``STORES_N = 8``, where the route of the leaf sends ``{y, z, h}`` to the stores entry. The leaf's ``y``-only routes
(decode, fused) are not reached here: they are checked through the consumer leaf ``../../llm/inference/compact``.

``gap_rel`` is the largest absolute gap of the kernel's ``y`` to the float64 evaluation of the same equation (exact GELU,
the weights scattered from the compact arrays), over the largest absolute value of that reference. Recorded and not
bounded: the relative L2 gap, the distance of the dense float32 control (the masked dense of ``sparse_dense.pt``) to the
same reference, the bit-for-bit equality of two calls, and the number of hidden neurons with no incoming or no outgoing
connection. Before any row, the compact arrays must reconstruct the masked dense weights of the export, and the kernel's
own counters must show that the call took the route the leaf names for that ``N``.

*The check can fail* (``--control``, on in ``check.sh``): at the first ``N`` the up values of one hidden neuron are scaled
by 1.5, the neuron being the one of largest contribution ``sum_t |h[t, r]| * max_f |W_down[f, r]|`` among the non-empty
ones; the gap of that perturbed call must exceed ``BOUND``, or the run stops. Input: a standard normal float32 draw of
shape ``[N, d_model]``, seeded ``17 + 1000 N + index`` (index of the export in ``EXPORTS``).

Untimed: no time and no memory figure is read. One process per export (``export`` mode), so that two builds can never be
one module in one interpreter; ``run`` and ``smoke`` spawn those processes and aggregate their rows. The extension is built
by the ``build`` mode (``check.sh`` runs it first); the other modes load the library of the pinned tag folder, require it to
exist, check by three witnesses and the dynamic loader that it is the one loaded, and compile nothing.

Usage (the exports are read from ``$HFFN_ASSETS/homogeneous/models``)::

    python -B check_exports.py build
    python -B check_exports.py run --control --out DIR      # the 19 exports
    python -B check_exports.py smoke --out DIR              # three exports, N in {1, 4, 8, 130}, with the control

Writes in ``DIR``: ``provenance.json`` (the sha256 of this file, of ``check.sh`` and of every source executed, and their
tree digest; the pinned library), ``raw.jsonl``, ``exports/<name>.json``, ``manifest.json`` (status, coverage findings) and
``EXIT``. Fails closed: exit 0 only when every export ran, every row is within the bound, every control was detected and
the planned rows and controls are all there.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

BOUND = 1e-4  # relative gap of the entry to the float64 reference, the bound of the per-layer parity of the M1 CPU consumer leaves
NS = (1, 4, 8, 128, 130)  # 8 is the stores route's one N; 130 adds the tail a 128-token tile does not have
G4_GROUPS = 4  # hffn_pythia.compact_format.G4_GROUPS: the four fixed groups of the kernel
STORES_N = 8  # hffn_inference_runtime.forward_route.STORES_N
SEED_BASE, SEED_STEP = 17, 1000  # seed = SEED_BASE + SEED_STEP * n + index
DISTRIBUTION = "standard normal, float32, [N, d_model], torch.Generator seeded per (export, N)"
CONTROL_SCALE = 1.5
EXPORTS = (
    "1024_4096", "1024_4096_d010", "1024_4096_d050", "128_512", "256_1024", "256_1024_d010", "256_1024_d050",
    "256_2048", "256_512", "512_1024", "512_2048", "512_2048_d005", "512_2048_d010", "512_2048_d020",
    "512_2048_d050", "512_2048_d075", "512_2048_d090", "512_2048_d100", "512_4096",
)
EXCLUDED = ("_shared", "triphasic")  # a shared-array cache and an activation variant, not exports of a leaf
LIBRARY_NAME = "hffn_compact_g4_inference_cpu_v1"
LEAF = "runtime/cpu/m1/ffn/inference"  # this leaf, relative to the folder that holds `runtime/`
ASSETS_SUBDIR = "homogeneous/models"  # under HFFN_ASSETS
CHECK = "check_exports"
PER_EXPORT_SECONDS = 60
ITEM_SECONDS = 1800


# ------------------------------------------------------------------------------------------------------------- pure parts

def export_names(assets: Path) -> list[str]:
    """The exports of the assets folder: a directory holding ``export/hidden_ffn_format.pt``, minus the excluded names."""
    names = sorted(entry.name for entry in Path(assets).iterdir()
                   if entry.is_dir() and entry.name not in EXCLUDED
                   and (entry / "export" / "hidden_ffn_format.pt").is_file())
    if tuple(names) != EXPORTS:
        raise SystemExit(f"the assets folder holds {names}, not the 19 exports of the leaf")
    return names


def seed_for(n: int, index: int) -> int:
    """The seed of one (export, N) input: the seed rule below, so a rerun draws the same ``x``."""
    return SEED_BASE + SEED_STEP * int(n) + int(index)


def tag_of(command: list[str], texts: list[str]) -> str:
    """The tag folder of the shared build recipe: sha256 of the command and the sources' text, first 12 hex digits
    (``runtime/cpu/common/recipe/compact_extension.py``, ``load_extension``)."""
    return hashlib.sha256((" ".join(command) + "".join(texts)).encode()).hexdigest()[:12]


def gap_rel(max_abs: float, ref_max_abs: float) -> float:
    """The bounded quantity: the max-abs gap over the reference's own max-abs."""
    if not ref_max_abs > 0.0:
        raise ValueError("the reference is zero: gap_rel is undefined")
    return float(max_abs) / float(ref_max_abs)


def rel_l2(diff_l2: float, ref_l2: float) -> float:
    """The L2 ratio, recorded and unbounded."""
    if not ref_l2 > 0.0:
        raise ValueError("the reference has no L2 norm")
    return float(diff_l2) / float(ref_l2)


def choose_control_neuron(contributions: list[float], incoming: list[int], outgoing: list[int]) -> int | None:
    """The neuron the control perturbs: the largest contribution among the non-empty ones ."""
    best, best_value = None, None
    for neuron, value in enumerate(contributions):
        if incoming[neuron] <= 0 or outgoing[neuron] <= 0:
            continue
        if best_value is None or value > best_value:
            best, best_value = neuron, value
    return best


def row_passes(row: dict, bound: float = BOUND) -> bool:
    """One parity row passes on ``gap_rel`` alone; the other figures are recorded, not bounded."""
    return bool(row["gap_rel"] <= bound)


def empty_counts(up_offsets: list[int], down_offsets: list[int]) -> dict:
    """Hidden neurons with no incoming and with no outgoing connection: counted per export, never asserted absent."""
    incoming = [up_offsets[i + 1] - up_offsets[i] for i in range(len(up_offsets) - 1)]
    outgoing = [down_offsets[i + 1] - down_offsets[i] for i in range(len(down_offsets) - 1)]
    return {"no_incoming": sum(1 for value in incoming if value == 0),
            "no_outgoing": sum(1 for value in outgoing if value == 0),
            "hidden": len(incoming)}


def counts_snapshot(kernel) -> dict:
    """A snapshot of the kernel's own per-route, per-N counters (``InferenceKernel.route_counts`` of ``dual_entry.py``)."""
    return {name: dict(kernel.route_counts[name]) for name in ("stores", "dual")}


def route_taken(before: dict, after: dict, n: int) -> list:
    """The routes whose own counter for ``n`` moved between two snapshots, with the number of calls each took."""
    moved = []
    for name in ("stores", "dual"):
        delta = after[name].get(n, 0) - before[name].get(n, 0)
        if delta:
            moved.append((name, delta))
    return moved


def coverage_findings(manifest: dict, planned_exports: int, n_count: int, control: bool) -> list[str]:
    """What ``run`` planned is what it did, or the run fails.

    A per-export timeout is a harness finding, and a harness finding, a missing export, a missing row or a missing
    control used to leave ``EXIT`` 0 with ``status`` ``passed``: the coverage criterion could not fail. Each of them
    is a finding here, and any finding fails the run.
    """
    findings = []
    if manifest["harness"]:
        findings.append(f"{len(manifest['harness'])} harness finding(s): the export(s) they name were not gated")
    if manifest["done"] != planned_exports:
        findings.append(f"done {manifest['done']} of {planned_exports} exports")
    expected_rows = planned_exports * n_count
    if manifest["rows"] != expected_rows:
        findings.append(f"rows {manifest['rows']} of {expected_rows} ({n_count} N per export)")
    if control and manifest["controls"] != planned_exports:
        findings.append(f"controls {manifest['controls']} of {planned_exports}")
    if not control and manifest["controls"]:
        findings.append(f"controls {manifest['controls']} without --control")
    return findings


# ------------------------------------------------------------------------------------------------------- repository

def tree_root(start: Path) -> Path:
    """The folder that holds ``runtime/``: the first parent of this file with ``runtime/common/pythia/hffn_pythia``."""
    for parent in [Path(start).resolve(), *Path(start).resolve().parents]:
        if (parent / "runtime" / "common" / "pythia" / "hffn_pythia").is_dir():
            return parent
    raise SystemExit(f"no runtime/common/pythia/hffn_pythia above {start}: copy this leaf inside the runtime/ tree")


def assets_folder(argument) -> Path:
    """The folder of the homogeneous exports: ``<HFFN_ASSETS>/homogeneous/models`` (``HFFN_ASSETS`` is required)."""
    value = argument or os.environ.get("HFFN_ASSETS")
    if not value:
        raise SystemExit("HFFN_ASSETS is not set: point it at the folder that holds homogeneous/models (or give --assets)")
    return Path(value) / ASSETS_SUBDIR


def _torch():
    import torch  # imported here, so that the pure parts of this file need no torch
    return torch


def leaf_dirs(root: Path) -> dict:
    leaf = root / LEAF
    return {"leaf": leaf, "runtime": leaf / "hffn_inference_runtime", "build": leaf / "build",
            "recipe": root / "runtime/cpu/common/recipe/compact_extension.py"}


def load_recipe(root: Path):
    """The shared recipe by path, as the leaf's façade loads it (``compact_torch_extension.py``)."""
    key = "hffn_cpu_compact_extension"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, leaf_dirs(root)["recipe"])
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def pin(root: Path) -> dict:
    """The library the gate trusts: the tag folder of the shared recipe, required to exist — the gate compiles nothing.

    ``load_extension`` opens ``build/load.lock`` and compiles when the library is missing, which a gate must never
    trigger: the library is built beforehand by the ``build`` mode (``check.sh`` runs it first).
    """
    dirs = leaf_dirs(root)
    sys.path.insert(0, str(dirs["leaf"]))
    from hffn_inference_runtime.build_entry import COMPILER, FLAGS, LINK_ARGUMENTS, NAME
    recipe = load_recipe(root)
    sources = [dirs["leaf"] / "torch_extension" / "hffn_compact_inference_torch_binding.cpp",
               dirs["leaf"] / "native" / "hffn_compact_g4_inference.cpp"]
    for source in sources:
        if not source.is_file():
            raise SystemExit(f"missing source of the extension: {source}")
    command = recipe.compile_command(NAME, COMPILER, FLAGS, LINK_ARGUMENTS, sources)
    tag = tag_of(command, [source.read_text() for source in sources])
    library = dirs["build"] / tag / f"{NAME}.so"
    if not library.is_file():
        raise SystemExit(f"the pin's tag folder is absent: {library} — the gate compiles nothing (run the build mode first)")
    return {"name": NAME, "tag": tag, "path": str(library.resolve()),
            "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "sources": [str(source) for source in sources], "command": command,
            "build_dir": str(dirs["build"]), "compiled": False}


class _OriginRecorder:
    """Records the origin the loader's ``spec_from_file_location`` hook sees, for the extension library only."""

    def __init__(self, name: str):
        self.name = name
        self.origins: list[str] = []
        self._original = importlib.util.spec_from_file_location

    def install(self) -> "_OriginRecorder":
        original, recorder = self._original, self

        def spec_from_file_location(module_name, location, *args, **kwargs):
            spec = original(module_name, location, *args, **kwargs)
            origin = getattr(spec, "origin", None) or str(location)
            if Path(origin).name.startswith(recorder.name):
                recorder.origins.append(str(Path(origin).resolve()))
            return spec

        importlib.util.spec_from_file_location = spec_from_file_location
        return self

    def remove(self) -> None:
        importlib.util.spec_from_file_location = self._original


def dyld_images(name: str) -> list[str]:
    """The images dyld has loaded whose file name is ``<name>.so`` (macOS, through ``ctypes``)."""
    import ctypes
    libc = ctypes.CDLL(None)
    libc._dyld_image_count.restype = ctypes.c_uint32
    libc._dyld_get_image_name.restype = ctypes.c_char_p
    libc._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    images = []
    for index in range(libc._dyld_image_count()):
        raw = libc._dyld_get_image_name(index)
        if not raw:
            continue
        path = raw.decode()
        if Path(path).name == f"{name}.so":
            images.append(str(Path(path).resolve()))
    return images


def assert_loaded_library(root: Path, pinned: dict, recorder: _OriginRecorder, kernel) -> dict:
    """Criterion (4): the three witnesses and the dyld images agree with the pin, or the process fails closed."""
    pin_path = Path(pinned["path"]).resolve()
    witnesses = {"hook_origins": list(recorder.origins),
                 "kernel_path": str(Path(kernel.path).resolve()),
                 "kernel_lib_name": str(Path(kernel._lib._name).resolve())}
    if not witnesses["hook_origins"]:
        raise SystemExit("the loader's hook recorded no origin for the extension library: unobserved is not observed")
    for origin in witnesses["hook_origins"]:
        if Path(origin).resolve() != pin_path:
            raise SystemExit(f"the hook recorded {origin}, not the pin {pin_path}")
    if Path(witnesses["kernel_path"]) != pin_path:
        raise SystemExit(f"the kernel's path is {witnesses['kernel_path']}, not the pin {pin_path}")
    if Path(witnesses["kernel_lib_name"]) != pin_path:
        raise SystemExit(f"the kernel's library is {witnesses['kernel_lib_name']}, not the pin {pin_path}")
    images = dyld_images(pinned["name"])
    if len(images) != 1:
        raise SystemExit(f"dyld holds {len(images)} images named {pinned['name']}.so, not exactly one: {images}")
    if Path(images[0]) != pin_path:
        raise SystemExit(f"the loaded image is {images[0]}, not the pin {pin_path}")
    sha = hashlib.sha256(Path(images[0]).read_bytes()).hexdigest()
    if sha != pinned["sha256"]:
        raise SystemExit(f"the loaded image's digest {sha[:12]} is not the pin's {pinned['sha256'][:12]}")
    witnesses["dyld_images"] = images
    witnesses["sha256"] = sha
    return witnesses


# ----------------------------------------------------------------------------------------------------------- the export

def read_export(export_dir: Path) -> dict:
    """The compact layer of one export, with checked conversions and its activation read."""
    torch = _torch()
    payload_path = export_dir / "export" / "hidden_ffn_format.pt"
    payload = torch.load(payload_path, map_location="cpu", weights_only=True)
    required = ("format", "up_ptr", "up_idx", "up_val", "down_ptr", "down_idx", "down_val", "b_up", "b_down", "metadata")
    missing = [key for key in required if key not in payload]
    if missing:
        raise SystemExit(f"{export_dir.name}: the payload lacks {missing}")
    meta = payload["metadata"]
    d_model, d_ff = int(meta["d_model"]), int(meta["d_ff"])
    activation = meta.get("activation")
    if activation is None:
        stats_path = export_dir / "export" / "format_stats.json"
        stats = json.loads(stats_path.read_text()) if stats_path.is_file() else {}
        activation = (stats.get("compact_metadata") or {}).get("activation")
    if activation != "gelu":
        raise SystemExit(f"{export_dir.name}: activation {activation!r} is not gelu — the float64 oracle would be wrong")

    def offsets(key: str, size: int) -> "torch.Tensor":
        values = payload[key].to(torch.int64)
        if values.numel() != size + 1:
            raise SystemExit(f"{export_dir.name}: {key} has {values.numel()} entries, not {size + 1}")
        if int(values[0]) != 0:
            raise SystemExit(f"{export_dir.name}: {key}[0] is not 0")
        if bool((values.diff() < 0).any()):
            raise SystemExit(f"{export_dir.name}: {key} is not non-decreasing")
        if int(values[-1]) > 2 ** 31 - 1:
            raise SystemExit(f"{export_dir.name}: {key} exceeds int32")
        return values.to(torch.int32)

    def indices(key: str, size: int) -> "torch.Tensor":
        values = payload[key].to(torch.int64)
        if values.numel() and (int(values.min()) < 0 or int(values.max()) >= size):
            raise SystemExit(f"{export_dir.name}: {key} outside [0, {size})")
        if values.numel() and int(values.max()) >= 2 ** 15:
            raise SystemExit(f"{export_dir.name}: {key} exceeds int16")
        return values.to(torch.int16)

    up_offsets, down_offsets = offsets("up_ptr", d_ff), offsets("down_ptr", d_ff)
    up_idx, down_idx = indices("up_idx", d_model), indices("down_idx", d_model)
    up_val = payload["up_val"].float().contiguous()
    down_val = payload["down_val"].float().contiguous()
    b_up, b_down = payload["b_up"].float().contiguous(), payload["b_down"].float().contiguous()
    if int(up_offsets[-1]) != up_val.numel() or int(down_offsets[-1]) != down_val.numel():
        raise SystemExit(f"{export_dir.name}: the offsets do not delimit the values")
    if up_idx.numel() != up_val.numel() or down_idx.numel() != down_val.numel():
        raise SystemExit(f"{export_dir.name}: indices and values differ in length")
    return {"format": payload["format"], "d_model": d_model, "d_ff": d_ff, "activation": activation,
            "up_row_offsets": up_offsets, "up_idx": up_idx, "up_val": up_val, "b_up": b_up,
            "down_row_offsets": down_offsets, "down_idx": down_idx, "down_val": down_val, "b_down": b_down}


def build_layer(raw: dict):
    """The leaf's layer, with the leaf's own partition rule and its own dual tables."""
    torch = _torch()
    from hffn_pythia.compact_format import HFFNCompactG4Layer, balanced_group_offsets

    cost = ((raw["up_row_offsets"][1:] - raw["up_row_offsets"][:-1]).to(torch.int64)
            + (raw["down_row_offsets"][1:] - raw["down_row_offsets"][:-1]).to(torch.int64))
    layer = HFFNCompactG4Layer(d_model=raw["d_model"], d_ff=raw["d_ff"],
                               group_hidden_offsets=balanced_group_offsets(cost, groups=G4_GROUPS),
                               up_row_offsets=raw["up_row_offsets"], up_idx=raw["up_idx"], up_val=raw["up_val"],
                               b_up=raw["b_up"], down_row_offsets=raw["down_row_offsets"], down_idx=raw["down_idx"],
                               down_val=raw["down_val"], b_down=raw["b_down"])
    layer.validate()
    return layer


def oracle(layer, x):
    """The float64 reference of the same equation, over the compact arrays."""
    torch = _torch()
    owner = lambda off: torch.repeat_interleave(torch.arange(off.numel() - 1), off.diff().long())
    up_hidden, up_feature = owner(layer.up_row_offsets), layer.up_idx.long()
    down_hidden, down_feature = owner(layer.down_row_offsets), layer.down_idx.long()
    w_up = torch.zeros(layer.d_ff, layer.d_model, dtype=torch.float64).index_put((up_hidden, up_feature),
                                                                                layer.up_val.double())
    w_down = torch.zeros(layer.d_model, layer.d_ff, dtype=torch.float64).index_put((down_feature, down_hidden),
                                                                                  layer.down_val.double())
    z = x.double() @ w_up.T + layer.b_up.double()
    h = 0.5 * z * (1.0 + torch.erf(z * 0.7071067811865476))
    return (h @ w_down.T + layer.b_down.double()), h, w_up, w_down


def forward(kernel, layer, route_tables, x, n):
    """One call of the entry under test, on freshly allocated dense buffers (never in a hot path: the gate is one call)."""
    torch = _torch()
    d_model, d_ff = layer.d_model, layer.d_ff
    x_t, y_nt, y_t = torch.empty(d_model, n), torch.empty(n, d_model), torch.empty(d_model, n)
    z, act = torch.empty(d_ff, n), torch.empty(d_ff, n)
    timing = torch.empty(4, dtype=torch.int64)
    # The binding is ctypes with ``_P`` argtypes: every tensor goes as its data pointer, in the order of the
    # production callers of the entry, the three ints being n, d_model, d_ff.
    kernel.forward_dual_slots_nt(0, x.data_ptr(), layer.group_hidden_offsets.data_ptr(), layer.b_up.data_ptr(),
                                 layer.up_row_offsets.data_ptr(), layer.up_idx.data_ptr(), layer.up_val.data_ptr(),
                                 layer.b_down.data_ptr(), route_tables.down_by_output_offsets.data_ptr(),
                                 route_tables.down_slot_hidden.data_ptr(), layer.down_val.data_ptr(),
                                 route_tables.down_slot_indices.data_ptr(), route_tables.output_group_offsets.data_ptr(),
                                 n, d_model, d_ff, x_t.data_ptr(), y_nt.data_ptr(), y_t.data_ptr(), z.data_ptr(),
                                 act.data_ptr(), timing.data_ptr())
    return y_nt, z, act


def run_export(name: str, root: Path, assets: Path, out: Path, ns, control: bool) -> dict:
    """One export, in its own process: the library witnesses, the parity rows, the control and the empty counts."""
    torch = _torch()
    dirs = leaf_dirs(root)
    sys.path.insert(0, str(dirs["leaf"]))
    from hffn_inference_runtime.dual_entry import InferenceKernel
    from hffn_inference_runtime.forward_route import OUTPUTS_YZH, route as owner_route
    from hffn_pythia.compact_format import build_dual_route
    import dense_control

    pinned = pin(root)
    recipe = load_recipe(root)
    recorder = _OriginRecorder(pinned["name"]).install()
    try:
        library = recipe._import(pinned["name"], Path(pinned["path"]))
    finally:
        recorder.remove()
    if str(Path(library.__file__).resolve()) != pinned["path"]:
        raise SystemExit(f"the imported module's file is {library.__file__}, not the pin")

    export_dir = assets / name
    raw = read_export(export_dir)
    layer = build_layer(raw)
    tables = build_dual_route(layer)
    kernel = InferenceKernel(Path(pinned["path"]), layers=(layer,))
    witnesses = assert_loaded_library(root, pinned, recorder, kernel)

    index = EXPORTS.index(name)
    payload = dense_control.load_sparse_dense_payload(export_dir / "export" / "sparse_dense.pt")
    # The payload stores the dense FFN in the layout dense_control reads (``x @ W_up_dense``, ``h @ W_down_dense``):
    # ``W_up_dense`` is (d_model, d_ff) and ``W_down_dense`` is (d_ff, d_model), the transpose of the oracle's
    # ``w_up`` (d_ff, d_model) and ``w_down`` (d_model, d_ff).
    rebuilt_up = torch.zeros_like(payload["W_up_dense"]).index_put(
        (layer.up_idx.long(), torch.repeat_interleave(torch.arange(layer.d_ff), layer.up_row_offsets.diff().long())),
        layer.up_val)
    rebuilt_down = torch.zeros_like(payload["W_down_dense"]).index_put(
        (torch.repeat_interleave(torch.arange(layer.d_ff), layer.down_row_offsets.diff().long()), layer.down_idx.long()),
        layer.down_val)
    if not (torch.equal(rebuilt_up, payload["W_up_dense"]) and torch.equal(rebuilt_down, payload["W_down_dense"])):
        raise SystemExit(f"{name}: the compact arrays do not reconstruct sparse_dense.pt — the oracle would not be this FFN")

    empty = empty_counts(layer.up_row_offsets.tolist(), layer.down_row_offsets.tolist())
    rows, references = [], {}
    for n in ns:
        seed = seed_for(n, index)
        generator = torch.Generator().manual_seed(seed)
        x = torch.randn(n, layer.d_model, generator=generator, dtype=torch.float32)
        expected = owner_route(n, OUTPUTS_YZH)
        before = counts_snapshot(kernel)
        y_first, z_first, h_first = forward(kernel, layer, tables, x, n)
        witness = route_taken(before, counts_snapshot(kernel), n)
        if witness != [(expected, 1)]:
            raise SystemExit(f"{name} N={n}: the kernel's own counters read {witness}, "
                             f"not one call of the {expected} entry")
        before = counts_snapshot(kernel)
        y_second, _, _ = forward(kernel, layer, tables, x, n)
        witness_second = route_taken(before, counts_snapshot(kernel), n)
        if witness_second != [(expected, 1)]:
            raise SystemExit(f"{name} N={n}: the second call's counters read {witness_second}, "
                             f"not one call of the {expected} entry")
        if not (torch.isfinite(y_first).all() and torch.isfinite(y_second).all()):
            raise SystemExit(f"{name} N={n}: a non-finite output")
        reference, h64, w_up, w_down = oracle(layer, x)
        if not torch.isfinite(reference).all():
            raise SystemExit(f"{name} N={n}: a non-finite reference")
        ref_max = float(reference.abs().max())
        if not ref_max > 0.0:
            raise SystemExit(f"{name} N={n}: the reference is zero, gap_rel is undefined")
        diff = (y_first.double() - reference)
        dense = dense_control.sparse_dense_torch_forward(x, payload).double()
        row = {"kind": "row", "export": name, "n": int(n), "seed": seed, "distribution": DISTRIBUTION,
               "route": expected,
               "route_witness": {"route": expected, "counters": witness, "second_call": witness_second},
               "max_abs": float(diff.abs().max()), "ref_max_abs": ref_max,
               "gap_rel": gap_rel(float(diff.abs().max()), ref_max),
               "rel_l2": rel_l2(float(diff.pow(2).sum().sqrt()), float(reference.pow(2).sum().sqrt())),
               "dense_max_abs": float((dense - reference).abs().max()),
               "dense_gap_rel": gap_rel(float((dense - reference).abs().max()), ref_max),
               "determinism": {"equal": bool(torch.equal(y_first, y_second)),
                               "sha_first": hashlib.sha256(y_first.numpy().tobytes()).hexdigest(),
                               "sha_second": hashlib.sha256(y_second.numpy().tobytes()).hexdigest()},
               "empty_hidden": empty, "bound": BOUND}
        if not row["determinism"]["equal"]:
            raise SystemExit(f"{name} N={n}: the two forwards of the same inputs differ byte for byte")
        row["passed"] = row_passes(row)
        rows.append(row)
        references[n] = (x, reference, h64, w_down)

    control_row = None
    if control:
        n = int(ns[0])
        x, reference, h64, w_down = references[n]
        contributions = (h64.abs().sum(dim=0) * w_down.abs().max(dim=0).values).tolist()
        incoming = [int(v) for v in (layer.up_row_offsets[1:] - layer.up_row_offsets[:-1]).tolist()]
        outgoing = [int(v) for v in (layer.down_row_offsets[1:] - layer.down_row_offsets[:-1]).tolist()]
        neuron = choose_control_neuron(contributions, incoming, outgoing)
        if neuron is None:
            raise SystemExit(f"{name}: no non-empty hidden neuron, the control cannot be chosen")
        scaled = layer.up_val.clone()
        start, stop = int(layer.up_row_offsets[neuron]), int(layer.up_row_offsets[neuron + 1])
        scaled[start:stop] = scaled[start:stop] * CONTROL_SCALE
        from dataclasses import replace
        perturbed = replace(layer, up_val=scaled)
        perturbed.validate()
        expected = owner_route(n, OUTPUTS_YZH)
        before = counts_snapshot(kernel)
        y_control, _, _ = forward(kernel, perturbed, tables, x, n)
        witness = route_taken(before, counts_snapshot(kernel), n)
        if witness != [(expected, 1)]:
            raise SystemExit(f"{name}: the control's counters read {witness}, not one call of the {expected} entry")
        observed = gap_rel(float((y_control.double() - reference).abs().max()), float(reference.abs().max()))
        control_row = {"kind": "control", "export": name, "n": n, "neuron": int(neuron),
                       "rule": "argmax_r sum_t |h64[t, r]| * max_f |W_down[f, r]| over the non-empty neurons",
                       "quantity": "gap_rel", "scale": CONTROL_SCALE, "gap_rel": observed, "bound": BOUND,
                       "route": expected, "route_witness": witness,
                       "margin": observed / BOUND, "detected": bool(observed > BOUND)}
        if not control_row["detected"]:
            raise SystemExit(f"{name}: the positive control on neuron {neuron} was not detected "
                             f"(gap_rel {observed:.2e} <= {BOUND:.0e}) — a gate that cannot fail is not a criterion")

    library_row = {"kind": "library", "export": name, "pin": {"path": pinned["path"], "sha256": pinned["sha256"],
                                                              "tag": pinned["tag"], "compiled": False},
                   "witnesses": witnesses, "passed": True}
    summary = {"export": name, "rows": rows, "control": control_row, "library": library_row,
               "d_model": layer.d_model, "d_ff": layer.d_ff, "activation": raw["activation"],
               "format": str(raw["format"]), "empty_hidden": empty,
               "passed": all(row["passed"] for row in rows) and (control_row is None or control_row["detected"])}
    out.mkdir(parents=True, exist_ok=True)
    (out / "exports").mkdir(exist_ok=True)
    with open(out / "raw.jsonl", "a") as handle:
        for line in [library_row, *rows] + ([control_row] if control_row else []):
            handle.write(json.dumps(line) + "\n")
    (out / "exports" / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    for row in rows:
        print(f"  {name:<18} N={row['n']:<4} route={row['route']:<6} gap_rel={row['gap_rel']:.2e} "
              f"dense={row['dense_gap_rel']:.2e} {'passed' if row['passed'] else 'FAILED'}", flush=True)
    if control_row:
        print(f"  {name:<18} control neuron {control_row['neuron']} N={control_row['n']} "
              f"gap_rel={control_row['gap_rel']:.2e} margin={control_row['margin']:.1f}x detected", flush=True)
    return summary


# --------------------------------------------------------------------------------------------------------- the modes

def _write_manifest(out: Path, manifest: dict) -> None:
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


LEAF_SOURCES = ("native", "torch_extension", "hffn_inference_runtime", "dense_control.py")
SHARED_SOURCES = ("runtime/common/pythia/hffn_pythia", "runtime/cpu/common/recipe")


def _files(folder: Path):
    return sorted(path for path in folder.rglob("*") if path.is_file() and "__pycache__" not in path.parts
                  and "build" not in path.relative_to(folder).parts[:1] and path.suffix != ".pyc")


def sources_digests(root: Path) -> dict:
    """The sha256 of this file, of ``check.sh`` and of every source the check executes: the leaf's, and the shared
    Pythia package and build recipe it imports. Paths are relative to the folder that holds ``runtime/``."""
    here = Path(__file__).resolve()
    leaf = root / LEAF
    paths = [here, leaf / "check.sh"]
    for name in LEAF_SOURCES:
        target = leaf / name
        paths += _files(target) if target.is_dir() else [target]
    for name in SHARED_SOURCES:
        paths += _files(root / name)
    files = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths if path.is_file()}
    missing = [str(path.relative_to(root)) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit(f"provenance: absent: {missing}")
    tree = hashlib.sha256("".join(f"{name}  {sha}\n" for name, sha in sorted(files.items())).encode()).hexdigest()
    return {"files": files, "tree_sha256": tree}


def write_provenance(root: Path, out: Path, label: str, assets: Path) -> dict:
    """The shas of what this run executes, written once at the start of the run, before any export process."""
    pinned = pin(root)
    torch = _torch()
    record = {"check": CHECK, "leaf": LEAF, "mode": label, "sources": sources_digests(root),
              "pin": {"tag": pinned["tag"], "sha256": pinned["sha256"]},
              "interpreter": sys.executable, "python": platform.python_version(), "torch": torch.__version__,
              "machine": platform.platform(), "assets": str(assets),
              "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "provenance.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def mode_run(root: Path, assets: Path, out: Path, names, ns, control: bool, label: str) -> int:
    """Spawn one process per export, aggregate, and write ``provenance.json``, ``manifest.json`` and ``EXIT``."""
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = {"check": CHECK, "mode": label, "bound": BOUND, "ns": list(ns), "exports": list(names),
                "planned": len(names), "done": 0, "failed": [], "harness": [], "rows": 0, "controls": 0,
                "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))}
    _write_manifest(out, manifest)
    provenance = write_provenance(root, out, label, assets)
    print(f"  provenance: {Path(__file__).name} {provenance['sources']['files'][str(Path(__file__).resolve().relative_to(root))][:12]}, "
          f"sources {provenance['sources']['tree_sha256'][:12]}, "
          f"pin {provenance['pin']['tag']} {provenance['pin']['sha256'][:12]}", flush=True)
    code = 0
    for name in names:
        if time.time() - started > ITEM_SECONDS:
            code = 124
            manifest["harness"].append({"export": name, "cause": f"the {ITEM_SECONDS} s bound of the item was reached"})
            break
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "export", "--name", name,
                   "--assets", str(assets.parent.parent), "--out", str(out), "--ns", ",".join(str(n) for n in ns)]
        if control:
            command.append("--control")
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=PER_EXPORT_SECONDS)
        except subprocess.TimeoutExpired:
            manifest["harness"].append({"export": name, "cause": f"above the {PER_EXPORT_SECONDS} s per-export bound"})
            print(f"  {name}: above the {PER_EXPORT_SECONDS} s bound (harness finding)", flush=True)
            continue
        sys.stdout.write(done.stdout)
        if done.returncode != 0:
            sys.stdout.write(done.stderr[-4000:])
            manifest["failed"].append({"export": name, "exit": done.returncode,
                                       "cause": (done.stderr or "").strip().splitlines()[-1] if done.stderr else ""})
            print(f"  {name}: FAILED (exit {done.returncode})", flush=True)
            continue
        summary = json.loads((out / "exports" / f"{name}.json").read_text())
        manifest["done"] += 1
        manifest["rows"] += len(summary["rows"])
        manifest["controls"] += 1 if summary["control"] else 0
        if not summary["passed"]:
            manifest["failed"].append({"export": name, "exit": 0, "cause": "a row or the control did not pass"})
        _write_manifest(out, manifest)
    if manifest["failed"]:
        code = code or 1
    coverage = coverage_findings(manifest, len(names), len(ns), control)
    manifest["coverage"] = coverage
    if coverage:
        code = code or 1
        print("  coverage: " + "; ".join(coverage), flush=True)
    manifest["status"] = "passed" if code == 0 else ("not resolved at this bound" if code == 124 else "failed")
    manifest["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["wall_seconds"] = round(time.time() - started, 1)
    _write_manifest(out, manifest)
    (out / "EXIT").write_text(f"{code}\n")
    print(f"\n{label}: {manifest['done']}/{manifest['planned']} exports, {manifest['rows']} rows, "
          f"{manifest['controls']} controls, failed {len(manifest['failed'])}, harness {len(manifest['harness'])}, "
          f"coverage {len(coverage)} finding(s), {manifest['wall_seconds']:.0f} s")
    print(f"EXIT={code}  {out}")
    return code


def mode_build(root: Path) -> int:
    """Build the extension of the leaf, the one step of this file that compiles: the shared recipe's command, once per
    command and sources, into the leaf's ``build/``. The gate itself then pins that library and compiles nothing."""
    dirs = leaf_dirs(root)
    sys.path.insert(0, str(dirs["leaf"]))
    from hffn_inference_runtime.build_entry import COMPILER, FLAGS, LINK_ARGUMENTS, NAME
    recipe = load_recipe(root)
    sources = [dirs["leaf"] / "torch_extension" / "hffn_compact_inference_torch_binding.cpp",
               dirs["leaf"] / "native" / "hffn_compact_g4_inference.cpp"]
    library = recipe.load_extension(dirs["build"], NAME, COMPILER, FLAGS, LINK_ARGUMENTS, None, sources, [])
    print(f"built: {library.__file__}", flush=True)
    return 0


def mode_plan(root: Path, assets: Path) -> int:
    """The pinned facts, read from this file and from the leaf."""
    pinned = pin(root)
    print(f"check   : {CHECK} (untimed; no time and no memory criterion)")
    print(f"leaf    : {LEAF}")
    print(f"entry   : hffn_inference_runtime.dual_entry.InferenceKernel.forward_dual_slots_nt: DUAL at "
          f"every N, STORES at N = {STORES_N} where forward_route.route sends {{y, z, h}} to the stores entry")
    print(f"assets  : {assets} ({len(EXPORTS)} exports; excluded {', '.join(EXCLUDED)})")
    print(f"ns      : {list(NS)}  -> {len(EXPORTS) * len(NS)} rows")
    print(f"bound   : gap_rel <= {BOUND}")
    print(f"library : {pinned['name']} tag {pinned['tag']} sha256 {pinned['sha256'][:12]} (the tag folder of the shared "
          f"recipe, required to exist, never compiled by the gate)")
    print(f"modes   : build, export, run, smoke, plan")
    print(f"bounds  : {ITEM_SECONDS // 60} min for the item, {PER_EXPORT_SECONDS} s per export")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="check_exports.py", description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("build", "export", "run", "smoke", "plan"))
    parser.add_argument("--name", help="the export of `export`")
    parser.add_argument("--assets", help="the assets folder (default: $HFFN_ASSETS)")
    parser.add_argument("--out", help="the run folder")
    parser.add_argument("--ns", default=",".join(str(n) for n in NS))
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--label", default="run")
    args = parser.parse_args(argv)
    root = tree_root(Path(__file__).parent)
    ns = tuple(int(item) for item in args.ns.split(",") if item)
    if args.mode == "build":
        return mode_build(root)
    assets = assets_folder(args.assets)
    if args.mode == "plan":
        return mode_plan(root, assets)
    if not args.out:
        raise SystemExit("--out is required")
    out = Path(args.out)
    if args.mode == "export":
        if not args.name:
            raise SystemExit("--name is required")
        summary = run_export(args.name, root, assets, out, ns, args.control)
        return 0 if summary["passed"] else 1
    names = export_names(assets)
    if args.mode == "smoke":
        chosen = [name for name in ("128_512", "1024_4096", "512_2048_d010") if name in names]
        return mode_run(root, assets, out, chosen, (1, 4, 8, 130), control=True, label="smoke")
    return mode_run(root, assets, out, names, ns, control=args.control, label=args.label)


if __name__ == "__main__":
    sys.exit(main())

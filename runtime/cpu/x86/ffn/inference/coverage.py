"""Pure planning and guard functions of the every-export check of the x86 FFN inference leaf.

Standard library only, so that the leaf's own `tests/test_coverage.py` imports it without numpy or
torch, and `check_exports.py` can fix the whole coverage before it reads a single export.

The gate itself is not here: it is the leaf's declared absolute bound `hffn.checks.ATOL` (2e-5),
unchanged, and it is read from the leaf's own module by `check_exports.py`.
"""
from __future__ import annotations

MODELS = ("pythia70m", "pythia160m", "pythia410m")
DENSITIES = (10, 20, 30, 50, 70, 80)
# 1 the decode route; 7 a lane tail; 8, 97 and 128 the tile edges of the kernel (96 + 1, 96 + 32) and
# the largest block.
N_VALUES = (1, 7, 8, 97, 128)
LAYERS = {"pythia70m": 6, "pythia160m": 12, "pythia410m": 24}
SCOPES = ("full", "sampled")


def routes(n: int) -> tuple[str, ...]:
    """The kernel routes a batch size reaches: the one-token entry, else the baseline and dual ones."""
    return ("decode",) if n == 1 else ("baseline", "dual")


def layer_indices(scope: str, count: int) -> list[int]:
    """The layers a scope covers: every one, or the first, the middle and the last."""
    if scope == "full":
        return list(range(count))
    if scope == "sampled":
        return sorted({0, count // 2, count - 1})
    raise ValueError(f"unknown scope {scope!r} (one of {SCOPES})")


def check_layout(names, model: str) -> int:
    """The export's layer folders must be `layer0` .. `layer{L-1}` in order, `L` the model's count.

    Returns `L`; raises `ValueError` on any other layout, so that a missing or extra layer fails the
    run instead of silently shrinking the coverage.
    """
    if model not in LAYERS:
        raise ValueError(f"unknown model {model!r} (one of {MODELS})")
    expected = LAYERS[model]
    want = [f"layer{i}" for i in range(expected)]
    if list(names) != want:
        raise ValueError(f"{model}: layer folders {list(names)} are not {want}")
    return expected


def plan_rows(models, densities, scope: str, n_values) -> int:
    """The number of rows the run must produce, fixed before any export is read."""
    return sum(len(layer_indices(scope, LAYERS[m])) * len(routes(n))
               for m in models for _ in densities for n in n_values)


def scope_of(models, densities, layers, n_values) -> str:
    """`full` only for the declared defaults; any narrowing is a `subset` scope and says so."""
    if (tuple(models) == MODELS and tuple(densities) == DENSITIES and layers is None
            and tuple(n_values) == N_VALUES):
        return "full"
    return "subset"


def guard_problems(system: str, machine: str, cpuinfo: str, prefix: str, envs_root: str | None = None) -> list[str]:
    """Every reason this machine or interpreter cannot serve the check (empty list: it can).

    The leaf is an AVX2/FMA kernel of Linux x86_64: the Mac (arm64, clang++ refuses -mavx2) is
    refused before any folder is created. When `envs_root` is given, the interpreter must live under it; its
    `sys.prefix` is printed into the record.
    """
    problems = []
    if system != "Linux":
        problems.append(f"the check runs on Linux only (uname -s = {system!r})")
    if machine not in ("x86_64", "amd64"):
        problems.append(f"the check needs x86_64 (uname -m = {machine!r})")
    flags = set(cpuinfo.split())
    for flag in ("avx2", "fma"):
        if flag not in flags:
            problems.append(f"/proc/cpuinfo reports no {flag}")
    if envs_root:
        root = envs_root.rstrip("/") + "/"
        if not prefix.startswith(root):
            problems.append(f"the interpreter ({prefix or 'unknown'}) is not under {envs_root}")
    return problems


def main(argv=None) -> int:
    """`guard` (the machine check `check.sh` runs before it creates anything) and `plan` (the row count).

    Standard library only, so that the guard refuses on the Mac without importing numpy or torch and
    without creating a folder or a lock.
    """
    import argparse
    import os
    import platform
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(prog="coverage.py", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    guard = commands.add_parser("guard", help="print every reason this machine cannot serve the check")
    guard.add_argument("--envs-root", default=os.environ.get("HFFN_ENVS_ROOT"),
                       help="folder the interpreter must live under (default: $HFFN_ENVS_ROOT; unset: not checked)")
    guard.add_argument("--cpuinfo", default="/proc/cpuinfo")
    plan = commands.add_parser("plan", help="print the number of rows of a scope")
    plan.add_argument("--scope", choices=SCOPES, default="full")
    args = parser.parse_args(argv)

    if args.command == "guard":
        try:
            cpuinfo = Path(args.cpuinfo).read_text()
        except OSError:
            cpuinfo = ""
        problems = guard_problems(platform.system(), platform.machine(), cpuinfo, sys.prefix,
                                  args.envs_root)
        for problem in problems:
            print(problem, file=sys.stderr)
        print(f"guard: {'ok' if not problems else 'refused'} (interpreter {sys.prefix})")
        return 0 if not problems else 3

    print(plan_rows(MODELS, DENSITIES, args.scope, N_VALUES))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())

#!/usr/bin/env bash
# Every-export check of the M1 CPU FFN inference leaf, without timing: the {y, z, h} entry of the compact G4 kernel on the
# 19 homogeneous exports against a float64 reference (N in 1, 4, 8, 128, 130; gap_rel <= 1e-4; a positive control per export).
# Builds the extension of the leaf first, then runs check_exports.py (one process per export). Needs HFFN_ASSETS (the
# folder that holds homogeneous/models) and a Mac free of any other job.
# Usage: ./check.sh [check|smoke]     smoke: 3 exports at N in 1, 4, 8, 130, with the control
# HFFN_PYTHON=<interpreter> when `python` of the PATH is not the environment of the project.
set -uo pipefail
leaf=$(cd "$(dirname "$0")" && pwd)
mode=${1:-check}
case "$mode" in check) gate=run;; smoke) gate=smoke;; *) echo "usage: check.sh [check|smoke]"; exit 2;; esac
[ $# -le 1 ] || exit 2
py=${HFFN_PYTHON:-python}
[ -n "${HFFN_ASSETS:-}" ] || { echo "HFFN_ASSETS must name the assets folder"; exit 2; }
[ -z "${PYTORCH_ENABLE_MPS_FALLBACK:-}" ] || { echo 'MPS fallback is forbidden'; exit 2; }
out=$leaf/runs/${mode}_$(date -u +%Y%m%dT%H%M%SZ)_$$
[ ! -e "$out" ] || exit 2
mkdir -p "$out"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
"$py" -B "$leaf/check_exports.py" build 2>&1 | tee "$out/build.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "check: build FAILED"; exit 1; }
flags=""; [ "$gate" = run ] && flags="--control"
"$py" -B "$leaf/check_exports.py" "$gate" $flags --out "$out" 2>&1 | tee "$out/check.log"
code=1; [ ! -f "$out/EXIT" ] || code=$(cat "$out/EXIT")
if [ "$code" -eq 0 ]; then echo "check: PASSED ($mode)"; else echo "check: FAILED ($mode)"; fi
printf 'EXIT=%s %s\n' "$code" "$out"
exit "$code"

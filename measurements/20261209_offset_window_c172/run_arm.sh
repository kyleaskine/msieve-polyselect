#!/bin/sh
# One arm of the C172 offset-window A/B. Both arms march the identical
# coefficient sequence from a_d = 2520 to the default C172 hit target
# (800000, whole coefficients) over the same per-coefficient q window; only
# --offset-alpha differs. The GPU is gated in the same command as the run
# (CLAUDE.md). Full pipeline: stage1 -> sopt -> ropt -> scoring -> best.poly.
#
# Usage: sh run_arm.sh <0.50|0.25> <run-dir>
set -e
cd "$(dirname "$0")/../.."           # repo root
ALPHA="$1"
RUNDIR="$2"
N="$(tr -d '\n' < measurements/20261209_offset_window_c172/n.txt)"
[ -n "$ALPHA" ] && [ -n "$RUNDIR" ] || { echo "usage: run_arm.sh <0.50|0.25> <run-dir>" >&2; exit 2; }

echo "=== arm alpha=$ALPHA  run-dir=$RUNDIR  start $(date -u +%FT%TZ) ==="
sh tests/gpu_free.sh && /usr/bin/time -v \
  build/polyselect "$N" --aprog 1 --offset-alpha "$ALPHA" --run-dir "$RUNDIR"
echo "=== arm alpha=$ALPHA  done  $(date -u +%FT%TZ) ==="

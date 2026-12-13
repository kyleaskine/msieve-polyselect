#!/bin/sh
# The c172 window, then AS1734's whole 2520 coefficient (q to its own bound), back to
# back on the 5070, with CPU load and GPU samples. Both runs are gated by gpu_free.sh.
set -u
cd "$(dirname "$0")/../../.." || exit 1 # the project root
W=build/whole2520
rm -rf "$W"
mkdir -p "$W" || exit 1
N=$(sed -n 's/^n_c172=//p' tools/bench_box.sh)
[ "${#N}" = 172 ] || { echo "whole2520: bad N (${#N} digits)"; exit 1; }

sampler() { while :; do echo "$(date +%s) $(cut -d' ' -f1 /proc/loadavg)"; sleep 10; done; }
sampler > "$W/load.txt" &
lp=$!
sp=
trap 'kill $lp $sp 2> /dev/null' EXIT

echo "=== window $(date)"
WORK=$W/window sh tools/bench_box.sh c172 || exit 1

echo 2520 > "$W/coeffs"
tries=0
until sh tests/gpu_free.sh > /dev/null; do
    tries=$((tries + 1))
    [ "$tries" -lt 24 ] || { sh tests/gpu_free.sh; exit 1; }
    sleep 5
done
echo "=== whole 2520 $(date)"
nvidia-smi -i 0 --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu \
    --format=csv,noheader,nounits -lms 2000 > "$W/whole.smi" 2> /dev/null &
sp=$!
build/polyselect stage1 --run-dir "$W/whole" --n "$N" --coeff-list "$W/coeffs" > "$W/whole.out" 2>&1
st=$?
echo "stage1 exit $st at $(date)"
grep -E "specialq|polys in" "$W/whole/logs/stage1.log" | cut -c1-260

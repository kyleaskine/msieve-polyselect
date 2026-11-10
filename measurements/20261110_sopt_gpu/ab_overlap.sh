#!/bin/sh
# Wall-clock A/B of `polyselect sopt` on the GPU: BEFORE (stats and printing after each
# batch, in series with the GPU) against AFTER (on a printer thread, overlapping the
# next batch). PAIRS interleaved pairs, the order alternating (ABBA), over the first ROWS
# polys of C188's effort-0 input; each run checks the GPU is idle first and its output
# must equal the other build's. Timing is wall clock (date), as CLAUDE.md asks.
#
#   sh measurements/20261110_sopt_gpu/ab_overlap.sh BEFORE AFTER [ROWS] [PAIRS]
#
# Prints one line per run: build, pair, seconds, then the run's phase summary.
cd "$(dirname "$0")/../.." || exit 1
before=$1 after=$2 rows=${3:-50000} pairs=${4:-5}
work=build/ab_overlap
mkdir -p "$work"
awk -v n="$rows" 'BEGIN { RS = ""; ORS = "\n\n" } NR <= n' \
    fixtures/large/c188/preprocess/msieve.dat.deduped.ms > "$work/input" || exit 1
run() { # name binary pair
    sh tests/gpu_idle.sh > /dev/null || { echo "ab: GPU busy before $1 pair $3"; exit 1; }
    t0=$(date +%s.%N)
    nice -n 19 "$2" sopt -sopteffort 0 -t 4 "$work/input" > "$work/$1.txt" 2> "$work/$1.err" ||
        { echo "ab: $1 failed"; cat "$work/$1.err"; exit 1; }
    t1=$(date +%s.%N)
    echo "$1 $3 $(echo "$t1 - $t0" | bc) $(grep '# polyselect sopt: phases' "$work/$1.err" | cut -d: -f3)"
}
i=1
while [ $i -le "$pairs" ]; do
    if [ $((i % 2)) -eq 1 ]; then
        run before "$before" $i
        run after "$after" $i
    else
        run after "$after" $i
        run before "$before" $i
    fi
    cmp -s "$work/before.txt" "$work/after.txt" || { echo "ab: outputs differ"; exit 1; }
    i=$((i + 1))
done

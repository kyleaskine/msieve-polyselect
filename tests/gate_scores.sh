#!/bin/sh
# M1 gate: polyselect score reproduces every scores/<step>.tsv of the C188 and C194
# runs from its scores/<step>.poly, byte for byte, with the arguments the reference
# pipeline ran cado_murphy with (fixtures/gates/scores.tsv). Needs fixtures/large.
#
#   sh tests/gate_scores.sh [ROWS] [STEP...]
#
# ROWS > 0 checks only the first ROWS polynomials of each step (rows are independent);
# STEP limits the steps (e.g. final depth). Runs at nice 19 on GATE_THREADS threads
# (default 4), because the user's sievers and stage 1 usually share the CPU.
# BIN selects the binary (the Makefile passes its own $(BUILD)/polyselect).
cd "$(dirname "$0")/.." || exit 1
rows=${1:-0}
[ $# -gt 0 ] && shift
steps="$*"
threads=${GATE_THREADS:-4}
bin=${BIN:-build/polyselect}
work=$(dirname "$bin")/gate_scores
mkdir -p "$work"
# a marker left by an interrupted run must not fail this one
rm -f "$work/failed"
[ -x "$bin" ] || { echo "gate_scores: build $bin first"; exit 1; }
grep -v '^#' fixtures/gates/scores.tsv | while IFS="$(printf '\t')" read -r run step args; do
    if [ -n "$steps" ] && ! echo " $steps " | grep -q " $step "; then continue; fi
    dir=fixtures/large/$run/scores
    poly=$work/$run.$step.poly want=$work/$run.$step.want got=$work/$run.$step.got
    if [ "$rows" -gt 0 ]; then
        awk -v n="$rows" 'BEGIN { RS = ""; ORS = "\n\n" } NR <= n' "$dir/$step.poly" > "$poly"
        head -n "$rows" "$dir/$step.tsv" > "$want"
    else
        cp "$dir/$step.poly" "$poly"
        cp "$dir/$step.tsv" "$want"
    fi
    start=$(date +%s)
    # shellcheck disable=SC2086
    nice -n 19 "$bin" score -t "$threads" $args "$poly" > "$got" 2> "$got.err"
    rc=$?
    secs=$(( $(date +%s) - start ))
    n=$(wc -l < "$want" | tr -d ' ')
    if [ $rc -eq 0 ] && cmp -s "$want" "$got"; then
        echo "gate_scores: $run $step: $n rows identical (${secs} s)"
    else
        echo "gate_scores: $run $step: DIFFERS (exit $rc, ${secs} s); first differences:"
        diff "$want" "$got" | head -n 6
        cat "$got.err"
        echo fail > "$work/failed"
    fi
done
# the loop runs in a pipeline's subshell, so failures are passed back through a file
if [ -e "$work/failed" ]; then rm -f "$work/failed"; exit 1; fi
exit 0

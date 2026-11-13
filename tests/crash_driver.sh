#!/bin/sh
# M4 crash tests for the driver (STANDALONE_PLAN.md, M4 gate): a small import and ropt
# run on the CPU, killed with SIGKILL at every commit point of every step
# (POLYSELECT_CRASH_AT=<step>:<point>, src/driver/rundir.h) and at a few fixed times,
# then resumed. Every resumed run must leave the same files as an uninterrupted one:
# results, every step's outputs, and the checkpoints' signatures and digests (their
# timings aside), with no temporary files left over.
#
#   sh tests/crash_driver.sh            all steps and points, then the timed kills
#   STEPS="raw seeds score_final" sh tests/crash_driver.sh     only those steps
#
# The input is the raw half of the first 200 pairs of the committed C188 e0 sample
# (fixtures/numeric/c188_e0_sample.txt), 10 of them repeated, so the run needs no large
# fixtures and no GPU; its settings are cut down so a whole run takes seconds. Root
# optimization runs in 2 worker threads, so a kill can catch one job mid-commit while
# another runs. BIN selects the build; WORK (default build/crash_driver) holds the runs.
cd "$(dirname "$0")/.." || exit 1
bin=${BIN:-build/polyselect}
work=${WORK:-build/crash_driver}
rm -rf "$work"
mkdir -p "$work"
run=$work/run
log=$work/log
awk '/^### Input raw/ { inb = 1; nb++; if (nb > 200) exit; next }
     /^### Size-optimized/ { inb = 0; print ""; next }
     inb && /^# / { sub(/^# /, ""); print }' fixtures/numeric/c188_e0_sample.txt > "$work/raw.poly"
awk 'BEGIN { RS = ""; ORS = "\n\n" } NR <= 10' "$work/raw.poly" > "$work/repeat.poly"
cat "$work/repeat.poly" >> "$work/raw.poly"

import_args="--input $work/raw.poly --cpu --sopt-threads 4"
ropt_args="--cpu --workers 2 --sopt-threads 4 --score-threads 4 --params job:32,33,15,50000000
 --lattice 15,16384 --qband 50000000,230000000,7 --extract 6 --resopt-effort 5 --seeds 2 --budget 0.5
 --maxlines 100 --maxcells 1e7 --depth-maxcells 3e7 --depth-seeds 2 --murphy-seeds 1 --rerank 4 --keep 4
 --score-top 3 --finalists 3"

# import, then ropt; the first failure's status
pipeline() {
    # shellcheck disable=SC2086
    "$bin" import --run-dir "$run" $import_args >> "$log" 2>&1 || return $?
    # shellcheck disable=SC2086
    "$bin" ropt --run-dir "$run" $ropt_args >> "$log" 2>&1
}

# what must not depend on crashes: every file but logs, status and the lock, and each
# checkpoint without its "seconds" line
snapshot() {
    (cd "$run" && find . -type f ! -path './logs/*' ! -path './checkpoints/*' ! -name status.json ! -name .lock |
        LC_ALL=C sort | xargs sha256sum)
    for f in $(cd "$run" && find checkpoints -type f | LC_ALL=C sort); do
        printf '%s ' "$f"
        grep -v '"seconds"' "$run/$f" | sha256sum
    done
}

: > "$log"
start=$(date +%s)
if ! pipeline; then
    echo "crash_driver: the uninterrupted run failed; see $log"
    exit 1
fi
snapshot > "$work/want"
echo "crash_driver: uninterrupted run in $(($(date +%s) - start)) s, $(grep -c checkpoints/ "$work/want") steps"
steps=${STEPS:-$(cd "$run/checkpoints" && find . -name '*.json' | sed 's|^\./||; s|\.json$||' | LC_ALL=C sort)}

fail=0 trials=0 killed=0
# resume and compare; $1 names the trial
resume_and_compare() {
    if ! pipeline; then
        echo "crash_driver: $1: the resumed run failed; see $log"
        fail=$((fail + 1))
        return
    fi
    snapshot > "$work/have"
    left=$(find "$run" \( -name '*.partial' -o -name '*.tmp' \) | head -n 3)
    if ! cmp -s "$work/want" "$work/have"; then
        echo "crash_driver: $1: the resumed run differs:"
        diff "$work/want" "$work/have" | head -n 10
        fail=$((fail + 1))
    elif [ -n "$left" ]; then
        echo "crash_driver: $1: temporary files left: $left"
        fail=$((fail + 1))
    fi
}

for step in $steps; do
    outputs=$(awk '/^  "outputs": \{/ { on = 1; next } on && /^  \}/ { exit } on { n++ } END { print n + 0 }' \
        "$run/checkpoints/$step.json")
    for point in before-rename mid-rename before-checkpoint after-checkpoint; do
        [ "$point" = mid-rename ] && [ "$outputs" -lt 2 ] && continue
        rm -rf "$run"
        : > "$log"
        trials=$((trials + 1))
        POLYSELECT_CRASH_AT="$step:$point" pipeline
        status=$?
        if [ "$status" -ne 137 ] || ! grep -q "crash injected at $step:$point" "$log"; then
            echo "crash_driver: $step:$point: no crash there (status $status); see $log"
            fail=$((fail + 1))
            continue
        fi
        resume_and_compare "$step:$point"
    done
done
echo "crash_driver: $trials commit-point crashes, $fail failed"

# kills at fixed times into the run (seconds; the run takes about 4 s)
if [ -z "${STEPS:-}" ]; then
    for t in 0.2 0.6 1.0 1.5 2.1 2.7 3.4; do
        rm -rf "$run"
        : > "$log"
        trials=$((trials + 1))
        pipeline &
        sh_pid=$!
        sleep "$t"
        target=$(pgrep -P "$sh_pid" -x polyselect)
        if [ -n "$target" ] && kill -9 "$target" 2> /dev/null; then
            killed=$((killed + 1))
        fi
        wait "$sh_pid"
        resume_and_compare "kill at ${t} s"
    done
fi
[ -z "${STEPS:-}" ] && echo "crash_driver: $killed of 7 timed kills hit a running polyselect"
echo "crash_driver: $trials trials, $fail failed ($(($(date +%s) - start)) s)"
[ "$fail" -eq 0 ]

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
# best.poly opens with its msieve-style comment, and polyselect annotate, which writes
# that comment into runs exported before it, gives the export's bytes; a best.poly that
# isn't the winner's is refused
# The realizable-skew note's trailing newline is added by export_results, not by
# realizable_skew_note itself, so nothing in the C++ guarantees the line is terminated; it
# was caught once by reading a report by hand. This run sets --lattice and --qband, so its
# report carries the note: assert it occupies whole lines of its own and that the line after
# it is "Final validation:". Dropping the "\n" in export_results runs the two together and
# every other check here still passes.
report=$run/results/report.txt
if ! grep -q '^Realizable skew at qmin ' "$report"; then
    echo "crash_driver: report.txt carries no realizable-skew note, though --lattice is set"
    exit 1
fi
if ! awk '/^Realizable skew at qmin /{ if ($0 ~ /Final validation:/) bad = 1;
                                       getline nxt;
                                       if (nxt !~ /^Final validation:/) bad = 1 }
          END { exit bad ? 1 : 0 }' "$report"; then
    echo "crash_driver: the realizable-skew note is not a whole line before Final validation:"
    grep -A1 '^Realizable skew at qmin ' "$report"
    exit 1
fi

best=$run/results/best.poly
cp "$best" "$work/best.export"
if ! head -n 2 "$best" | grep -Eq '^# C[0-9]+ window [0-9.e+]+ MurphyE ' ||
    ! head -n 2 "$best" | grep -Eq '^# norm [0-9.e+-]+ alpha -?[0-9.]+ e [0-9.e+-]+ rroots [0-9]+ \(msieve SVN 839'; then
    echo "crash_driver: best.poly doesn't open with its comment:"
    head -n 2 "$best"
    exit 1
fi
if ! "$bin" annotate --run-dir "$run" > "$work/annotate.out" 2>&1 || ! cmp -s "$best" "$work/best.export"; then
    echo "crash_driver: polyselect annotate didn't rewrite best.poly as the export wrote it"
    exit 1
fi
sed 's/^c0: /c0: 1/' "$work/best.export" > "$best"
"$bin" annotate --run-dir "$run" > "$work/annotate.out" 2>&1
status=$?
cp "$work/best.export" "$best"
if [ "$status" -ne 1 ] || ! grep -q "isn't summary.json's winner" "$work/annotate.out"; then
    echo "crash_driver: polyselect annotate accepted another polynomial (status $status)"
    exit 1
fi

# A pre-marker import must be rebuilt before ropt can use it. Both sopt stages
# must replace their unmarked checkpoint even if the output bytes happen to agree.
legacy=$work/legacy-sopt
cp -r "$run" "$legacy"
sed -i 's/"build": "[^"]*"/"build": "legacy-sopt"/' "$legacy/config.json"
for step in sopt_e0 resopt; do
    sed -zi 's/,\n    "stock_sopt": false//' "$legacy/checkpoints/$step.json"
done
legacy_log=$work/legacy-sopt.log
"$bin" ropt --run-dir "$legacy" --cpu --allow-other-build > "$legacy_log" 2>&1
status=$?
if [ "$status" -ne 1 ] || ! grep -q "import's sopt mode is unknown" "$legacy_log" ||
    ! "$bin" import --run-dir "$legacy" --cpu --allow-other-build >> "$legacy_log" 2>&1 ||
    ! "$bin" ropt --run-dir "$legacy" --cpu --allow-other-build >> "$legacy_log" 2>&1 ||
    ! grep -q '^rebuilding sopt_e0' "$legacy_log" || ! grep -q '^rebuilding resopt' "$legacy_log" ||
    ! grep -q '"stock_sopt": false' "$legacy/checkpoints/sopt_e0.json" ||
    ! grep -q '"stock_sopt": false' "$legacy/checkpoints/resopt.json"; then
    echo "crash_driver: sopt checkpoint migration failed; see $legacy_log"
    exit 1
fi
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

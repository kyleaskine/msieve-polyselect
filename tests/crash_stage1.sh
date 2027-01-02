#!/bin/sh
# M5 crash tests for stage 1 (STANDALONE_PLAN.md, M5 gate and "Run directory and crash
# recovery"): a small stage 1 run on the CPU reference, killed with SIGKILL at each of
# hits.log's commit points (POLYSELECT_CRASH_AT=stage1:<point> at unit
# POLYSELECT_CRASH_UNIT, src/stage1/hitlog.h), at the target count's stop, with units
# completed in reverse order, by Ctrl-C (once: finish the unit; twice: stop now), and at
# fixed times. Every resumed run must give the same stage1/hits.ms and summary.json as
# an uninterrupted one, and, when units ran in order, the same hits.log byte for byte.
#
#   sh tests/crash_stage1.sh
#
# n is the first 125 digits of the stage 1 golden's C157 (ending in 1); a_d from 60 to
# 400 (6 units), special-q up to 5000 and one offset per progression keep a whole run to
# a few seconds with 15 polynomials. BIN selects the build; WORK (default
# build/crash_stage1) holds the runs. OLD_BIN optionally checks that an older
# executable refuses to resume the quarter-window run.
cd "$(dirname "$0")/.." || exit 1
bin=${BIN:-build/polyselect}
work=${WORK:-build/crash_stage1}
rm -rf "$work"
mkdir -p "$work"
run=$work/run
log=$work/log
n=16440616842746901242867675833505614423682491708885387545220837373012272209339827706733883150529230550296043682723939304928241
args="--n $n --min-coeff 60 --max-coeff 400 --qmax 5000 --aprog 1 --cpu-reference"

stage1() {
    # shellcheck disable=SC2086
    "$bin" stage1 --run-dir "$run" $args "$@" >> "$log" 2>&1
}
snapshot() {
    sha256sum "$run/stage1/hits.ms" "$run/stage1/summary.json" | sed "s|$run/||"
    [ "${1:-}" = log ] && sha256sum "$run/stage1/hits.log" | sed "s|$run/||"
}

: > "$log"
start=$(date +%s)
t0=$(date +%s.%N)
if ! stage1; then
    echo "crash_stage1: the uninterrupted run failed; see $log"
    exit 1
fi
run_seconds=$(echo "$t0 $(date +%s.%N)" | awk '{ printf "%.2f", $2 - $1 }')
snapshot log > "$work/want"
# kept for two checks below that $run can no longer serve: the --q-slices comparison
# (canonical, records sorted whole) and the quarter window's "distinct hits" test (raw)
canonical() { # a hit file's records sorted bytewise, as gate_stage1.sh does it
    awk 'BEGIN { RS = ""; ORS = "\n" } { gsub(/\n/, "\001"); print }' "$1" | LC_ALL=C sort | tr '\001' '\n'
}
canonical "$run/stage1/hits.ms" > "$work/plain.ms"
cp "$run/stage1/hits.ms" "$work/plain_raw.ms"
units=$(grep -c "found .* polys" "$log")
polys=$(grep -o '"polynomials": [0-9]*' "$run/stage1/summary.json" | cut -d' ' -f2)
echo "crash_stage1: uninterrupted run in $run_seconds s, $units units, $polys polynomials"
# the target count: reached at the third unit (1 + 4 + 3 polynomials)
rm -rf "$run"
if ! stage1 --num-polys 8; then
    echo "crash_stage1: the --num-polys run failed; see $log"
    exit 1
fi
snapshot log > "$work/want8"
grep -q '"stopped_at": "180"' "$run/stage1/summary.json" || {
    echo "crash_stage1: --num-polys 8 didn't stop at a_d 180"
    exit 1
}

fail=0 trials=0
# $1 trial name, $2 the snapshot to match, $3 "log" to compare hits.log too. The resume
# names only the run directory: the settings come from stage1/settings.json.
resume_and_compare() {
    name=$1 want=$2 what=$3
    if ! "$bin" stage1 --run-dir "$run" --cpu-reference >> "$log" 2>&1; then
        echo "crash_stage1: $name: the resumed run failed; see $log"
        fail=$((fail + 1))
        return
    fi
    snapshot "$what" > "$work/have"
    if [ "$what" = log ]; then
        cmp -s "$want" "$work/have"
    else
        head -n 2 "$want" | cmp -s - "$work/have"
    fi || {
        echo "crash_stage1: $name: the resumed run differs:"
        diff "$want" "$work/have" | head -n 6
        fail=$((fail + 1))
    }
}
# $1 point, $2 unit, $3 the snapshot, extra args after: crash, then resume
crash_trial() {
    point=$1 unit=$2 want=$3 what=$4
    shift 4
    rm -rf "$run"
    : > "$log"
    trials=$((trials + 1))
    POLYSELECT_CRASH_AT="stage1:$point" POLYSELECT_CRASH_UNIT=$unit stage1 "$@"
    status=$?
    if [ "$status" -ne 137 ] || ! grep -q "crash injected at stage1:$point" "$log"; then
        echo "crash_stage1: $point at unit $unit: no crash there (status $status); see $log"
        fail=$((fail + 1))
        return
    fi
    resume_and_compare "$point at unit $unit${*:+ ($*)}" "$want" "$what"
}

for point in torn before-done before-fsync after-done; do
    for unit in 1 3 6; do
        crash_trial "$point" "$unit" "$work/want" log
    done
done
# the stop: crash after it, and on the unit that reaches the target
crash_trial after-stop 1 "$work/want8" log --num-polys 8
crash_trial after-done 3 "$work/want8" log --num-polys 8
# units completed last first: the same published prefix, the same stop
crash_trial after-done 2 "$work/want" ms --test-reverse 6
crash_trial before-done 4 "$work/want8" ms --num-polys 8 --test-reverse 6
crash_trial after-done 5 "$work/want8" ms --num-polys 8 --test-reverse 6
echo "crash_stage1: $trials commit-point crashes, $fail failed"

# Ctrl-C after the first unit: once finishes the unit in progress and exits 3; twice
# stops at once
for sigs in 1 2; do
    rm -rf "$run"
    : > "$log"
    trials=$((trials + 1))
    stage1 &
    sh_pid=$!
    for _ in $(seq 1500); do
        grep -q "found .* polys" "$log" && break
        sleep 0.02
    done
    target=$(pgrep -P "$sh_pid" -x polyselect)
    for _ in $(seq "$sigs"); do
        [ -n "$target" ] && kill -INT "$target" 2> /dev/null
        sleep 0.01
    done
    wait "$sh_pid"
    status=$?
    if [ -z "$target" ] || [ "$status" -ne 3 ]; then
        echo "crash_stage1: Ctrl-C x$sigs: exit status $status, not 3; see $log"
        fail=$((fail + 1))
    fi
    resume_and_compare "Ctrl-C x$sigs" "$work/want" log
done

# kills at fixed fractions of the uninterrupted run's time
killed=0
for f in 0.08 0.2 0.33 0.47 0.6 0.75 0.9; do
    t=$(echo "$run_seconds $f" | awk '{ printf "%.2f", $1 * $2 }')
    rm -rf "$run"
    : > "$log"
    trials=$((trials + 1))
    stage1 &
    sh_pid=$!
    sleep "$t"
    target=$(pgrep -P "$sh_pid" -x polyselect)
    if [ -n "$target" ] && kill -9 "$target" 2> /dev/null; then
        killed=$((killed + 1))
    fi
    wait "$sh_pid"
    resume_and_compare "kill at ${t} s" "$work/want" log
done
echo "crash_stage1: $killed of 7 timed kills hit a running polyselect"

# a resume with other settings is refused (the same ones are accepted); a damaged log
# stops the run
trials=$((trials + 1))
if ! stage1; then
    echo "crash_stage1: a resume with the run's own settings was refused"
    fail=$((fail + 1))
fi
trials=$((trials + 1))
if "$bin" stage1 --run-dir "$run" --n "$n" --min-coeff 60 --max-coeff 400 --qmax 4000 --aprog 1 \
    --cpu-reference >> "$log" 2>&1; then
    echo "crash_stage1: a resume with another --qmax was accepted"
    fail=$((fail + 1))
fi
trials=$((trials + 1))
printf '#' | dd of="$run/stage1/hits.log" bs=1 seek=12 conv=notrunc 2> /dev/null
"$bin" stage1 --run-dir "$run" --cpu-reference >> "$log" 2>&1
status=$?
if [ "$status" -ne 1 ] || ! grep -q "corrupt at byte" "$log"; then
    echo "crash_stage1: a damaged hits.log wasn't refused (status $status)"
    fail=$((fail + 1))
fi
# bad coefficient settings are refused at the start (status 1), before any unit runs
printf '60\n0\n120\n' > "$work/zero.txt"
printf '60\n-120\n' > "$work/negative.txt"
for bad in "--min-coeff 500 --max-coeff 400" "--min-coeff 61 --max-coeff 119" \
           "--coeff-list $work/zero.txt" "--coeff-list $work/negative.txt"; do
    trials=$((trials + 1))
    rm -rf "$work/bad"
    # shellcheck disable=SC2086
    "$bin" stage1 --run-dir "$work/bad" --n "$n" $bad --qmax 5000 --aprog 1 --cpu-reference >> "$log" 2>&1
    status=$?
    if [ "$status" -ne 1 ] || [ -s "$work/bad/stage1/hits.log" ]; then
        echo "crash_stage1: '$bad' wasn't refused at the start (status $status)"
        fail=$((fail + 1))
    fi
done
# a bad special-q window is refused before its settings are written: an empty one
# (status 1, and with --qmin above msieve's default --qmax, the hint that it needs
# --qmax; otherwise every unit would commit with no hits), one above every unit's
# special-q range (status 1: here the size formula stops below 4e8), and values out of
# range (the usage error, status 2)
for bad in "--qmin 4294967296" "--qmin 6000 --qmax 5000" "--qmin 4294967296 --qmax 8589934592" "--qmin 0" \
    "--qmax 4611686018427387905"; do
    trials=$((trials + 1))
    rm -rf "$work/bad"
    # shellcheck disable=SC2086
    "$bin" stage1 --run-dir "$work/bad" --n "$n" --min-coeff 60 --max-coeff 120 $bad --aprog 1 --cpu-reference \
        > "$work/bad.out" 2>&1
    status=$?
    cat "$work/bad.out" >> "$log"
    want=1
    case $bad in "--qmin 0" | *4611686018427387905) want=2 ;; esac
    if [ "$status" -ne "$want" ] || [ -e "$work/bad/stage1/settings.json" ]; then
        echo "crash_stage1: '$bad' wasn't refused before its settings were written (status $status, want $want)"
        fail=$((fail + 1))
    elif [ "$bad" = "--qmin 4294967296" ] && ! grep -q "a window above it needs --qmax" "$work/bad.out"; then
        echo "crash_stage1: '$bad' was refused without the --qmax hint"
        fail=$((fail + 1))
    elif [ "$bad" = "--qmin 4294967296 --qmax 8589934592" ] &&
        ! grep -q "misses every unit's special-q range" "$work/bad.out"; then
        echo "crash_stage1: '$bad' was refused, but not as a window missing every unit"
        fail=$((fail + 1))
    fi
done
# --q-slices (sub-coefficient units, STANDALONE_PLAN.md M8 Piece 1): above 1 without a
# pinned --aprog it is refused before its settings are written, because with the automatic
# offset planes a sliced search does not find the same hits as an unsliced one
# (measurements/20270101_slice_parity/); values outside 1..1024 are the usage error.
for bad in "--q-slices 4" "--q-slices 1025 --aprog 1" "--q-slices 99999 --aprog 1"; do
    trials=$((trials + 1))
    rm -rf "$work/bad"
    # shellcheck disable=SC2086
    "$bin" stage1 --run-dir "$work/bad" --n "$n" --min-coeff 60 --max-coeff 120 --qmax 5000 $bad \
        --cpu-reference > "$work/bad.out" 2>&1
    status=$?
    cat "$work/bad.out" >> "$log"
    want=1
    case $bad in *1025* | *99999*) want=2 ;; esac
    if [ "$status" -ne "$want" ] || [ -e "$work/bad/stage1/settings.json" ]; then
        echo "crash_stage1: '$bad' wasn't refused before its settings were written (status $status, want $want)"
        fail=$((fail + 1))
    elif [ "$bad" = "--q-slices 4" ] && ! grep -q "needs an explicit --aprog" "$work/bad.out"; then
        echo "crash_stage1: '$bad' was refused without the --aprog reason"
        fail=$((fail + 1))
    fi
done
# slicing each coefficient's q window into 4 finds the same polynomials as not slicing it,
# in 4x the units. This is the CPU half of `make gate-stage1 STEPS=slices`, which checks
# the same on the GPU. --aprog 1 is already in $args, as the slicing guard requires.
trials=$((trials + 1))
rm -rf "$run"
if ! stage1 --q-slices 4; then
    echo "crash_stage1: the --q-slices 4 run failed; see $log"
    fail=$((fail + 1))
else
    canonical "$run/stage1/hits.ms" > "$work/sliced.ms"
    if ! cmp -s "$work/sliced.ms" "$work/plain.ms"; then
        echo "crash_stage1: --q-slices 4 changed the polynomials found"
        fail=$((fail + 1))
    elif ! grep -q '"q_slices": 4' "$run/stage1/settings.json"; then
        echo "crash_stage1: --q-slices 4 wasn't recorded in the run's settings"
        fail=$((fail + 1))
    elif [ "$(grep -c 'coeff .* \[./4\]' "$run/logs/stage1.log")" -lt 4 ]; then
        echo "crash_stage1: --q-slices 4 didn't name the slices in logs/stage1.log"
        fail=$((fail + 1))
    fi
fi
# a sliced run that reaches its target records which slice it stopped at, not just the a_d:
# with 4 slices the bare a_d names four units, and at C217's 128 it would name a day's work
trials=$((trials + 1))
rm -rf "$run"
if ! stage1 --q-slices 4 --num-polys 8; then
    echo "crash_stage1: the --q-slices 4 --num-polys 8 run failed; see $log"
    fail=$((fail + 1))
elif ! grep -q '"stopped_at_slice": [0-9]' "$run/stage1/summary.json"; then
    echo "crash_stage1: a sliced run that stopped didn't record stopped_at_slice"
    fail=$((fail + 1))
fi
# and an unsliced run does not write the key at all, so its summary.json keeps the shape
# every existing run has
trials=$((trials + 1))
rm -rf "$run"
if ! stage1 --num-polys 8; then
    echo "crash_stage1: the --num-polys 8 rerun failed; see $log"
    fail=$((fail + 1))
elif grep -q 'stopped_at_slice' "$run/stage1/summary.json"; then
    echo "crash_stage1: an unsliced run wrote stopped_at_slice"
    fail=$((fail + 1))
fi
# a coefficient whose special-q range the window misses entirely is still counted and named
# once, not reported as a narrow slice S times: q from 3e8 misses a_d 60 (its size formula
# stops at 268,565,014) and reaches the rest, so 1 unit is skipped unsliced and 4 sliced
for sl in "" "--q-slices 4"; do
    trials=$((trials + 1))
    rm -rf "$work/missed"
    # shellcheck disable=SC2086
    "$bin" stage1 --run-dir "$work/missed" --n "$n" --min-coeff 60 --max-coeff 400 \
        --qmin 300000000 --qmax 300050000 --aprog 1 $sl --cpu-reference > "$work/missed.out" 2>&1
    status=$?
    cat "$work/missed.out" >> "$log"
    want=1
    [ -n "$sl" ] && want=4
    if [ "$status" -ne 0 ]; then
        echo "crash_stage1: the missed-coefficient run '$sl' failed (status $status)"
        fail=$((fail + 1))
    elif ! grep -q "^$want units\? skipped: the q window misses" "$work/missed.out"; then
        echo "crash_stage1: '$sl' didn't report $want skipped unit(s)"
        fail=$((fail + 1))
    elif [ "$(grep -c 'coeff 60: skipped:' "$work/missed.out")" -ne 1 ]; then
        echo "crash_stage1: '$sl' named the missed coefficient $(grep -c 'coeff 60: skipped:' "$work/missed.out") times, want once"
        fail=$((fail + 1))
    elif grep -q 'no special-q in this slice' "$work/missed.out"; then
        echo "crash_stage1: '$sl' reported a missed coefficient as a narrow slice"
        fail=$((fail + 1))
    fi
done
# a window with fewer special-q than slices: the slices that get none commit with no hits
# rather than running a search with qmax below qmin, and the run still finishes
trials=$((trials + 1))
rm -rf "$work/narrow"
"$bin" stage1 --run-dir "$work/narrow" --n "$n" --min-coeff 60 --max-coeff 120 --qmin 1 --qmax 2 \
    --q-slices 4 --aprog 1 --cpu-reference > "$work/narrow.out" 2>&1
status=$?
cat "$work/narrow.out" >> "$log"
if [ "$status" -ne 0 ] || ! grep -q "no special-q in this slice" "$work/narrow.out"; then
    echo "crash_stage1: --qmin 1 --qmax 2 --q-slices 4 didn't commit its empty slices (status $status)"
    fail=$((fail + 1))
fi
# --no-q-bound: without an explicit --qmax it is refused before its settings are written;
# with one, a window past every unit's size formula (which stops below 4e8 here) is
# searched and recorded (its top as "qmax_absolute", which builds from before the flag
# can't read), a resume naming only the run directory accepts it, and one with the same
# arguments but not the flag, or with the flag but not --qmax, is refused as a mismatch
trials=$((trials + 1))
rm -rf "$work/bad"
"$bin" stage1 --run-dir "$work/bad" --n "$n" --min-coeff 60 --max-coeff 120 --no-q-bound --aprog 1 --cpu-reference \
    > "$work/bad.out" 2>&1
status=$?
cat "$work/bad.out" >> "$log"
if [ "$status" -ne 1 ] || [ -e "$work/bad/stage1/settings.json" ] || ! grep -q "needs an explicit --qmax" "$work/bad.out"; then
    echo "crash_stage1: --no-q-bound without --qmax wasn't refused before its settings were written (status $status)"
    fail=$((fail + 1))
fi
nb=$work/nobound
nbargs="--n $n --min-coeff 60 --max-coeff 120 --qmin 400000000 --qmax 400005000 --aprog 1 --cpu-reference"
rm -rf "$nb"
trials=$((trials + 1))
# shellcheck disable=SC2086
"$bin" stage1 --run-dir "$nb" $nbargs --no-q-bound >> "$log" 2>&1
status=$?
if [ "$status" -ne 0 ] || ! grep -q '"qmax_absolute": 400005000' "$nb/stage1/settings.json" ||
    grep -q '"qmax"' "$nb/stage1/settings.json" ||
    [ "$(grep -c 'specialq 400000000 - 400005000' "$nb/logs/stage1.log")" -ne 2 ]; then
    echo "crash_stage1: a --no-q-bound run past the size formula's bound didn't search its window on both units (status $status)"
    fail=$((fail + 1))
fi
trials=$((trials + 1))
# --cpu-reference: if the first run left a unit undone, the resume stays off the GPU
if ! "$bin" stage1 --run-dir "$nb" --cpu-reference >> "$log" 2>&1; then
    echo "crash_stage1: a resume of the --no-q-bound run naming only its directory was refused"
    fail=$((fail + 1))
fi
for resume in "$nbargs" "--no-q-bound --cpu-reference"; do
    trials=$((trials + 1))
    # shellcheck disable=SC2086
    "$bin" stage1 --run-dir "$nb" $resume > "$work/nb.out" 2>&1
    status=$?
    cat "$work/nb.out" >> "$log"
    if [ "$status" -ne 1 ] || ! grep -q "differ from the arguments" "$work/nb.out"; then
        echo "crash_stage1: a resume of the --no-q-bound run with '$resume' wasn't refused as a settings mismatch (status $status)"
        fail=$((fail + 1))
    fi
done

# Crash after the first committed quarter-window unit. An older binary must
# refuse the settings before writing any centered hits, even with an override.
quarter=$work/quarter
interrupted=$work/quarter-interrupted
trials=$((trials + 1))
if ! "$bin" stage1 --run-dir "$quarter" $args --offset-alpha 0.25 >> "$log" 2>&1 ||
    ! grep -q '"aprog_quarter": 1' "$quarter/stage1/settings.json" ||
    grep -q '"aprog":' "$quarter/stage1/settings.json" ||
    cmp -s "$quarter/stage1/hits.ms" "$work/plain_raw.ms"; then
    echo "crash_stage1: the quarter window did not record distinct hits and settings"
    fail=$((fail + 1))
fi
trials=$((trials + 1))
POLYSELECT_CRASH_AT=stage1:after-done POLYSELECT_CRASH_UNIT=1 \
    "$bin" stage1 --run-dir "$interrupted" $args --offset-alpha 0.25 >> "$log" 2>&1
status=$?
if [ "$status" -ne 137 ]; then
    echo "crash_stage1: the quarter-window run did not stop after its first unit"
    fail=$((fail + 1))
fi
if [ -n "${OLD_BIN:-}" ]; then
    trials=$((trials + 1))
    cp "$interrupted/stage1/hits.log" "$work/quarter-before.log"
    "$OLD_BIN" stage1 --run-dir "$interrupted" --cpu-reference --allow-other-build > "$work/older.out" 2>&1
    status=$?
    cat "$work/older.out" >> "$log"
    if [ "$status" -eq 0 ] || ! grep -Fq "JSON: no key 'aprog'" "$work/older.out" ||
        [ -e "$interrupted/stage1/hits.ms" ] ||
        ! cmp -s "$work/quarter-before.log" "$interrupted/stage1/hits.log"; then
        echo "crash_stage1: the old build did not reject the quarter window before writing (status $status)"
        fail=$((fail + 1))
    fi
fi
trials=$((trials + 1))
if ! "$bin" stage1 --run-dir "$interrupted" --cpu-reference >> "$log" 2>&1 ||
    ! cmp -s "$quarter/stage1/hits.ms" "$interrupted/stage1/hits.ms" ||
    ! cmp -s "$quarter/stage1/hits.log" "$interrupted/stage1/hits.log"; then
    echo "crash_stage1: the quarter window did not resume with byte-identical hits"
    fail=$((fail + 1))
fi

# --p-scale and --p-max-mult: bad values refused, default 64/2.4 omits "progression",
# non-default 48/6.0 records "progression" and changes hits, resumes by dir alone, and
# refuses mismatched flags on resume.
for bad in "--p-scale 1" "--p-scale 0.5" "--p-scale 1001" "--p-scale abc" "--p-max-mult 0" "--p-max-mult 1025"; do
    trials=$((trials + 1))
    rm -rf "$work/bad"
    # shellcheck disable=SC2086
    "$bin" stage1 --run-dir "$work/bad" --n "$n" --min-coeff 60 --max-coeff 120 --qmax 5000 --aprog 1 $bad --cpu-reference \
        >> "$log" 2>&1
    status=$?
    if [ "$status" -ne 2 ] || [ -e "$work/bad/stage1/settings.json" ]; then
        echo "crash_stage1: '$bad' wasn't refused before writing settings (status $status)"
        fail=$((fail + 1))
    fi
done
prog=$work/prog48
trials=$((trials + 1))
rm -rf "$prog"
# shellcheck disable=SC2086
if ! "$bin" stage1 --run-dir "$prog" $args --p-max-mult 48 --p-scale 6 >> "$log" 2>&1 ||
    ! grep -q '"p_max_mult": 48' "$prog/stage1/settings.json" ||
    ! grep -q '"p_scale": 6\.0' "$prog/stage1/settings.json" ||
    grep -q '"progression"' "$run/stage1/settings.json" ||
    cmp -s "$prog/stage1/hits.ms" "$run/stage1/hits.ms"; then
    echo "crash_stage1: --p-max-mult 48 --p-scale 6 did not record progression settings and distinct hits"
    fail=$((fail + 1))
fi
trials=$((trials + 1))
if ! "$bin" stage1 --run-dir "$prog" --cpu-reference >> "$log" 2>&1; then
    echo "crash_stage1: resume of --p-max-mult 48 --p-scale 6 run by directory alone was refused"
    fail=$((fail + 1))
fi
for mismatch in "$args" "$args --p-max-mult 48 --p-scale 4"; do
    trials=$((trials + 1))
    # shellcheck disable=SC2086
    "$bin" stage1 --run-dir "$prog" $mismatch > "$work/prog.out" 2>&1
    status=$?
    cat "$work/prog.out" >> "$log"
    if [ "$status" -ne 1 ] || ! grep -q "differ from the arguments" "$work/prog.out"; then
        echo "crash_stage1: resume of 48/6 run with '$mismatch' wasn't refused (status $status)"
        fail=$((fail + 1))
    fi
done

echo "crash_stage1: $trials trials, $fail failed ($(($(date +%s) - start)) s)"
[ "$fail" -eq 0 ]

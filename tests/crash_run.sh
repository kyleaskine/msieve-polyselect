#!/bin/sh
# M6 crash tests for polyselect run (STANDALONE_PLAN.md, M6 work plan), on the CPU:
#
#   - the streamed run against the batch path in another directory (polyselect stage1,
#     import --policy canonical-v1, ropt): the same pipeline/top_input.ms, resopt output,
#     best.poly, finalists.poly and summary.json (its run_dir aside), and the import's
#     e0.txt equal to stream/e0.log's E blocks joined
#   - the default run (the e0 after stage 1) leaves the same files as the streamed run
#   - kills (SIGKILL) at stage 1's and the e0 stream's commit points, at the rank step's
#     and at some of the pipeline's, with units completed in reverse order, at the target
#     count's stop, by Ctrl-C (once and twice) and at fixed times; each run resumed with
#     only --run-dir and --stream must leave the same files as an uninterrupted one:
#     results, hits.log, e0.log, every step's outputs and the checkpoints (their timings
#     aside). Two of them switch between streamed and not at the resume.
#   - mid-coefficient checkpoints, torn checkpoint writes and a crash after the full
#     coefficient commits, then resumes with the same hits, e0 stream and winner
#   - a resume with other settings, or with a damaged e0.log, is refused; a first run
#     refused for its stage 1 settings saves no settings; a finished run's rerun keeps
#     stage1/hits.ms; Ctrl-C (POLYSELECT_INTERRUPT_AT) in the e0 after stage 1 exits 3
#
#   sh tests/crash_run.sh
#
# n is crash_stage1.sh's C125 (a_d 60 to 400, 6 units, 15 polynomials); the search
# settings are cut down so a whole run takes a few seconds. BIN selects the build; WORK
# (default build/crash_run) holds the runs.
cd "$(dirname "$0")/.." || exit 1
bin=${BIN:-build/polyselect}
work=${WORK:-build/crash_run}
rm -rf "$work"
mkdir -p "$work"
run=$work/run
log=$work/log
run_stdout=$log
n=16440616842746901242867675833505614423682491708885387545220837373012272209339827706733883150529230550296043682723939304928241
stage1_args="--n $n --min-coeff 60 --max-coeff 400 --qmax 5000 --aprog 1"
ropt_args="--workers 2 --sopt-threads 4 --score-threads 4 --params job:27,27,12,1000000 --extract 6 --resopt-effort 5
 --seeds 2 --budget 0.5 --maxlines 100 --maxcells 1e7 --depth-maxcells 3e7 --depth-seeds 2 --murphy-seeds 1 --rerank 4
 --keep 4 --score-top 3 --finalists 3"

# polyselect run in $run, streamed, with the full arguments, then any given
prun() {
    # shellcheck disable=SC2086
    "$bin" run --run-dir "$run" --cpu --stream $stage1_args $ropt_args "$@" >> "$run_stdout" 2>> "$log"
}
# what must not depend on crashes, in directory $1: every file but logs, status and the
# lock, and each checkpoint without its "seconds" line; $2 "no-hits-log" leaves out
# stage1/hits.log (its frames follow the order units finished)
snapshot() {
    (cd "$1" && find . -type f ! -path './logs/*' ! -path './checkpoints/*' ! -name status.json ! -name .lock |
        LC_ALL=C sort | if [ "${2:-}" = no-hits-log ]; then grep -v '^./stage1/hits.log$'; else cat; fi |
        xargs sha256sum)
    for f in $(cd "$1" && find checkpoints -type f | LC_ALL=C sort); do
        printf '%s ' "$f"
        grep -v '"seconds"' "$1/$f" | sha256sum
    done
}
# the E blocks' pairs of an e0.log, joined (each payload without its first line)
e0_pairs() {
    size=$(wc -c < "$1")
    off=0
    while [ "$off" -lt "$size" ]; do
        type=$(dd if="$1" bs=1 skip=$((off + 4)) count=1 2> /dev/null)
        len=$(od -An -tu4 -j $((off + 5)) -N4 "$1" | tr -d ' ')
        [ "$type" = E ] && tail -c +$((off + 10)) "$1" | head -c "$len" | sed 1d
        off=$((off + 9 + len + 4))
    done
}

: > "$log"
start=$(date +%s)
t0=$(date +%s.%N)
run_stdout=$work/first.stdout
if ! prun; then
    echo "crash_run: the uninterrupted run failed; see $log"
    exit 1
fi
run_stdout=$log
if ! grep -Eq 'Stage 1: a_d=[0-9]+ 100\.0%, ETA 0 s' "$log" ||
    ! grep -q 'Stage 2 effort 0: 15/15 hits, 15 unique optimized' "$log" ||
    ! grep -q 'Stage 2 size optimization: effort 5, 6/6 inputs' "$log" ||
    ! grep -Eq 'Stage 3 breadth: [0-9]+/[0-9]+ searches' "$log" ||
    ! grep -Eq 'Stage 3 depth: [0-9]+/[0-9]+ families, best screen MurphyE [0-9]' "$log" ||
    ! grep -Eq 'Stage 3 final scoring \(validation\): [0-9]+/[0-9]+ rows, best MurphyE [0-9]' "$log" ||
    ! grep -Eq '^breadth/s[0-9]+ done \([0-9]+/[0-9]+, [0-9]+\.[0-9]+ s\)$' "$work/first.stdout" ||
    grep -Eq 'Stage [123] ' "$work/first.stdout"; then
    echo "crash_run: missing stage progress or progress on stdout; see $log"
    exit 1
fi
run_seconds=$(echo "$t0 $(date +%s.%N)" | awk '{ printf "%.2f", $2 - $1 }')
snapshot "$run" > "$work/want"
snapshot "$run" no-hits-log > "$work/want_nohits"
cp -r "$run" "$work/stream"
units=$(grep -c '^unit ' "$run/logs/stream.log")
echo "crash_run: uninterrupted run in $run_seconds s, $units e0 units, $(grep -o '"count": [0-9]*' "$run/stream/e0.json")"

fail=0 trials=0
same() { # $1 what, $2 $3 files
    if ! cmp -s "$2" "$3"; then
        echo "crash_run: $1 differs"
        fail=$((fail + 1))
    fi
}

# the batch path under canonical-v1, in its own directory
trials=$((trials + 1))
batch=$work/batch
# shellcheck disable=SC2086
if "$bin" stage1 --run-dir "$batch" --policy canonical-v1 $stage1_args --cpu-reference >> "$log" 2>&1 &&
    "$bin" import --run-dir "$batch" --input "$batch/stage1/hits.ms" --cpu --sopt-threads 4 >> "$log" 2>&1 &&
    "$bin" ropt --run-dir "$batch" --cpu $ropt_args >> "$log" 2>&1; then
    for f in stage1/hits.ms pipeline/top_input.ms pipeline/resopt_output.txt results/best.poly \
             results/finalists.poly; do
        same "the batch path's $f" "$work/stream/$f" "$batch/$f"
    done
    grep -v '"run_dir"' "$work/stream/results/summary.json" > "$work/summary.stream"
    grep -v '"run_dir"' "$batch/results/summary.json" > "$work/summary.batch"
    same "the batch path's summary.json" "$work/summary.stream" "$work/summary.batch"
    e0_pairs "$work/stream/stream/e0.log" > "$work/e0_joined.txt"
    same "import/e0.txt against e0.log's blocks" "$work/e0_joined.txt" "$batch/import/e0.txt"
    grep -q '^Policy: canonical-v1$' "$batch/results/report.txt" || {
        echo "crash_run: the batch path's report doesn't name canonical-v1"
        fail=$((fail + 1))
    }
else
    echo "crash_run: the batch path failed; see $log"
    fail=$((fail + 1))
fi

# Standalone stage 1 can select stock mode at import. ropt inherits it, and
# a refused integrated run from a different build must leave the config alone.
trials=$((trials + 1))
stock=$work/stock
# shellcheck disable=SC2086
if "$bin" stage1 --run-dir "$stock" --policy canonical-v1 $stage1_args --cpu-reference >> "$log" 2>&1 &&
    "$bin" import --run-dir "$stock" --input "$stock/stage1/hits.ms" --cpu --stock-sopt >> "$log" 2>&1 &&
    "$bin" ropt --run-dir "$stock" --cpu $ropt_args >> "$log" 2>&1 &&
    grep -q '"stock_sopt": true' "$stock/checkpoints/sopt_e0.json" &&
    grep -q '"stock_sopt": true' "$stock/checkpoints/resopt.json"; then
    sed -i 's/"build": "[^"]*"/"build": "stock-sopt"/' "$stock/config.json"
    cp "$stock/config.json" "$work/stock.config"
    "$bin" run --run-dir "$stock" --cpu --allow-other-build > "$work/stock.refused" 2>&1
    status=$?
    if [ "$status" -ne 1 ] || ! grep -q 'uses stock sopt' "$work/stock.refused"; then
        echo "crash_run: stock directory wasn't refused (status $status)"
        fail=$((fail + 1))
    fi
    same "stock config after refusal" "$work/stock.config" "$stock/config.json"
else
    echo "crash_run: stage1 through stock import and ropt failed; see $log"
    fail=$((fail + 1))
fi

# the default, the e0 after stage 1: the same files
trials=$((trials + 1))
rm -rf "$run"
# shellcheck disable=SC2086
if "$bin" run --run-dir "$run" --cpu $stage1_args $ropt_args >> "$log" 2>&1; then
    snapshot "$run" > "$work/have"
    same "the default run" "$work/want" "$work/have"
    grep -q '^run: .*(after stage 1, sopt on the CPU)' "$log" || {
        echo "crash_run: the default run didn't run the e0 after stage 1"
        fail=$((fail + 1))
    }
else
    echo "crash_run: the default run failed; see $log"
    fail=$((fail + 1))
fi

# a first run refused for its stage 1 settings saves nothing: the corrected run may
# change a search setting
trials=$((trials + 1))
rm -rf "$run"
# shellcheck disable=SC2086
"$bin" run --run-dir "$run" --cpu $ropt_args --extract 5 >> "$log" 2>&1
status=$?
if [ "$status" -ne 1 ] || [ -e "$run/settings.json" ] || [ -e "$run/stage1/settings.json" ]; then
    echo "crash_run: a run without --n wasn't refused before saving its settings (status $status)"
    fail=$((fail + 1))
elif prun; then
    snapshot "$run" > "$work/have"
    same "the run corrected after a refusal" "$work/want" "$work/have"
else
    echo "crash_run: the run corrected after a refusal failed; see $log"
    fail=$((fail + 1))
fi

# a finished run rerun: stage 1's export is kept, not rewritten
trials=$((trials + 1))
rm -rf "$run"
cp -r "$work/stream" "$run"
ino=$(stat -c %i "$run/stage1/hits.ms")
if "$bin" run --run-dir "$run" --cpu >> "$log" 2>&1 && [ "$(stat -c %i "$run/stage1/hits.ms")" = "$ino" ]; then
    snapshot "$run" > "$work/have"
    same "the rerun of a finished run" "$work/want" "$work/have"
else
    echo "crash_run: the rerun of a finished run failed or rewrote hits.ms; see $log"
    fail=$((fail + 1))
fi

# rounds of several units, and units split from the rest of a round at the take limit
for take in 1 3 7; do
    trials=$((trials + 1))
    rm -rf "$run"
    if prun --no-stream --stream-take "$take"; then
        snapshot "$run" > "$work/have"
        same "--no-stream --stream-take $take's run" "$work/want" "$work/have"
    else
        echo "crash_run: the --stream-take $take run failed; see $log"
        fail=$((fail + 1))
    fi
done

# $1 trial name, $2 the snapshot to match, $3 "no-hits-log" if hits.log may differ. The
# resume names only the run directory (and --cpu, and $RESUME_MODE, default --stream):
# the settings come from the run.
# RESUME_FULL=1 reruns the whole command instead, for a kill before the first run has
# saved both its stage 1 and its search settings.
resume_and_compare() {
    name=$1 want=$2 what=${3:-}
    if [ "${RESUME_FULL:-}" = 1 ]; then
        prun
    else
        "$bin" run --run-dir "$run" --cpu "${RESUME_MODE:---stream}" >> "$log" 2>&1
    fi
    if [ $? -ne 0 ]; then
        echo "crash_run: $name: the resumed run failed; see $log"
        fail=$((fail + 1))
        return
    fi
    snapshot "$run" "$what" > "$work/have"
    cmp -s "$want" "$work/have" || {
        echo "crash_run: $name: the resumed run differs:"
        diff "$want" "$work/have" | head -n 6
        fail=$((fail + 1))
    }
}
# $1 step:point, $2 unit (for stage1 and e0), $3 the snapshot, $4 its kind, extra args after
crash_trial() {
    at=$1 unit=$2 want=$3 what=$4
    shift 4
    rm -rf "$run"
    : > "$log"
    trials=$((trials + 1))
    POLYSELECT_CRASH_AT=$at POLYSELECT_CRASH_UNIT=$unit prun "$@"
    status=$?
    if [ "$status" -ne 137 ] || ! grep -q "crash injected at $at" "$log"; then
        echo "crash_run: $at at unit $unit: no crash there (status $status); see $log"
        fail=$((fail + 1))
        return
    fi
    resume_and_compare "$at at unit $unit${*:+ ($*)}" "$want" "$what"
}

# Ctrl-C (injected) during the e0 after stage 1, with a round per unit, and during the
# round that has them all (seen after the rank step): exit 3, then the same files
for take in 1 200000; do
    trials=$((trials + 1))
    rm -rf "$run"
    : > "$log"
    POLYSELECT_INTERRUPT_AT=e0:after-done POLYSELECT_CRASH_UNIT=2 prun --no-stream --stream-take "$take"
    status=$?
    if [ "$take" = 1 ]; then want_line='^interrupted after 2 e0 units'; else want_line='^interrupted after the rank step'; fi
    if [ "$status" -ne 3 ] || ! grep -q "$want_line" "$log"; then
        echo "crash_run: Ctrl-C in the e0 (--stream-take $take): status $status, not 3 with '$want_line'; see $log"
        fail=$((fail + 1))
        continue
    fi
    resume_and_compare "Ctrl-C in the e0 (--stream-take $take)" "$work/want"
done

for point in torn before-done before-fsync after-done; do
    for unit in 1 4; do
        crash_trial "stage1:$point" "$unit" "$work/want" ""
    done
    for unit in 1 3 6; do
        crash_trial "e0:$point" "$unit" "$work/want" ""
    done
done
for point in before-rename mid-rename before-checkpoint after-checkpoint; do
    crash_trial "rank:$point" 1 "$work/want" ""
done
# the search settings are saved before stage 1's: a kill between needs the whole command
RESUME_FULL=1 crash_trial pipeline_settings:before-checkpoint 1 "$work/want" ""
for at in resopt:before-checkpoint seeds:mid-rename breadth/s0001:before-checkpoint score_final:after-checkpoint \
          export:mid-rename; do
    crash_trial "$at" 1 "$work/want" ""
done
# streamed, then resumed with the e0 after stage 1; and the other way
RESUME_MODE=--no-stream crash_trial stage1:after-done 3 "$work/want" ""
RESUME_MODE=--no-stream crash_trial e0:before-fsync 3 "$work/want" ""
RESUME_MODE=--stream crash_trial e0:before-done 2 "$work/want" "" --no-stream
# units completed last first: the stream still takes them in sequence order
crash_trial stage1:after-done 3 "$work/want_nohits" no-hits-log --test-reverse 6
crash_trial e0:before-done 2 "$work/want_nohits" no-hits-log --test-reverse 6
# the target count: the stream takes only the units up to the stop
rm -rf "$run"
: > "$log"
if prun --num-polys 8 && grep -q '"units": 3' "$run/stream/e0.json"; then
    snapshot "$run" > "$work/want8"
    crash_trial stage1:after-stop 1 "$work/want8" "" --num-polys 8
    crash_trial e0:after-done 2 "$work/want8" "" --num-polys 8
else
    echo "crash_run: the --num-polys 8 run failed or didn't stop after 3 units; see $log"
    fail=$((fail + 1))
fi
echo "crash_run: $trials trials so far (the batch path, the default run and commit points), $fail failed"

# Ctrl-C after the first unit: once finishes the unit (and the e0 round) in progress,
# twice stops at once; both exit 3
for sigs in 1 2; do
    rm -rf "$run"
    : > "$log"
    trials=$((trials + 1))
    prun &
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
        echo "crash_run: Ctrl-C x$sigs: exit status $status, not 3; see $log"
        fail=$((fail + 1))
    fi
    resume_and_compare "Ctrl-C x$sigs" "$work/want"
done

# kills at fixed fractions of the uninterrupted run's time
killed=0
for f in 0.08 0.2 0.33 0.47 0.6 0.75 0.9; do
    t=$(echo "$run_seconds $f" | awk '{ printf "%.2f", $1 * $2 }')
    rm -rf "$run"
    : > "$log"
    trials=$((trials + 1))
    prun &
    sh_pid=$!
    sleep "$t"
    target=$(pgrep -P "$sh_pid" -x polyselect)
    if [ -n "$target" ] && kill -9 "$target" 2> /dev/null; then
        killed=$((killed + 1))
    fi
    wait "$sh_pid"
    resume_and_compare "kill at ${t} s" "$work/want"
done
echo "crash_run: $killed of 7 timed kills hit a running polyselect"

# refusals: other settings, a damaged e0.log
rm -rf "$run"
cp -r "$work/stream" "$run"
for other in "--extract 5" "--qmax 4000" "--seeds 3"; do
    trials=$((trials + 1))
    # shellcheck disable=SC2086
    "$bin" run --run-dir "$run" --cpu $other >> "$log" 2>&1
    status=$?
    if [ "$status" -ne 1 ]; then
        echo "crash_run: a resume with $other wasn't refused (status $status)"
        fail=$((fail + 1))
    fi
done
trials=$((trials + 1))
printf '#' | dd of="$run/stream/e0.log" bs=1 seek=12 conv=notrunc 2> /dev/null
rm -f "$run/checkpoints/rank.json"
"$bin" run --run-dir "$run" --cpu >> "$log" 2>&1
status=$?
if [ "$status" -ne 1 ] || ! grep -q "e0.log: corrupt at byte" "$log"; then
    echo "crash_run: a damaged e0.log wasn't refused (status $status)"
    fail=$((fail + 1))
fi

# Keep the normal stage 1 fixture but partition the special-q roots into many
# small batches, so the checkpoint tests can hit a particular boundary quickly.
run=$work/partial
partial_settings=$work/partial-settings.json
sed 's/"entries32": [0-9]*/"entries32": 200000/; s/"entries64": [0-9]*/"entries64": 200000/' \
    "$work/stream/stage1/settings.json" > "$partial_settings"
prepare_partial() {
    rm -rf "$run"
    mkdir -p "$run/stage1"
    cp "$partial_settings" "$run/stage1/settings.json"
    : > "$log"
}
partial_run() {
    # shellcheck disable=SC2086
    "$bin" run --run-dir "$run" --cpu --stream $ropt_args "$@" >> "$log" 2>&1
}
prepare_partial
if partial_run --checkpoint-batches 0; then
    snapshot "$run" > "$work/partial.want"
else
    echo "crash_run: the uninterrupted checkpoint fixture failed; see $log"
    exit 1
fi

for point in stage1-checkpoint:after-done stage1-checkpoint:torn stage1-checkpoint:before-done \
             stage1-checkpoint:before-fsync stage1:after-done; do
    trials=$((trials + 1))
    prepare_partial
    case $point in
        stage1-checkpoint:after-done) unit=8 ;;
        stage1-checkpoint:torn) unit=2 ;;
        stage1-checkpoint:*) unit=9 ;;
        stage1:after-done) unit=1 ;;
    esac
    # Unit 0's first hit is in batch 8. Check both empty and nonempty prefixes.
    (
        export POLYSELECT_CRASH_AT="$point" POLYSELECT_CRASH_UNIT="$unit"
        partial_run --checkpoint-batches 1
    )
    status=$?
    if [ "$status" -ne 137 ] || ! grep -q "crash injected at $point" "$log" ||
        [ ! -s "$run/stage1/in-progress.log" ]; then
        echo "crash_run: checkpoint crash at $point was not reached (status $status); see $log"
        fail=$((fail + 1))
        continue
    fi
    if [ "$point" != stage1:after-done ] && [ -s "$run/stage1/hits.log" ]; then
        echo "crash_run: a checkpoint exposed an unfinished coefficient in hits.log"
        fail=$((fail + 1))
    fi
    if grep -q 'checkpointed batch' "$log" || ! grep -q 'checkpointed batch' "$run/logs/stage1.log"; then
        echo "crash_run: periodic checkpoints should be written only to stage1.log"
        fail=$((fail + 1))
    fi
    : > "$log"
    if ! partial_run --checkpoint-batches 0; then
        echo "crash_run: checkpoint resume after $point failed; see $log"
        fail=$((fail + 1))
        continue
    fi
    case $point in
        stage1-checkpoint:after-done) grep -q 'resumed at batch 8, .* 1 polynomial saved' "$log" ;;
        stage1-checkpoint:torn) grep -q 'stage 1 checkpoint: dropped a torn tail' "$log" &&
                                grep -q 'stage 1 checkpoint: dropped a torn tail' "$run/logs/stage1.log" &&
                                grep -q 'resumed at batch 1, .* 0 polynomials saved' "$log" ;;
        stage1-checkpoint:before-done) grep -q 'stage 1 checkpoint: dropped a torn tail' "$log" &&
                                       grep -q 'resumed at batch 8, .* 1 polynomial saved' "$log" ;;
        stage1-checkpoint:before-fsync) grep -q 'resumed at batch 9, .* 1 polynomial saved' "$log" ;;
        stage1:after-done) ! grep -q 'resumed at batch' "$log" ;;
    esac
    if [ "$?" -ne 0 ] || [ -e "$run/stage1/in-progress.log" ]; then
        echo "crash_run: wrong checkpoint resumed or journal still present after $point; see $log"
        fail=$((fail + 1))
    fi
    if [ "$point" != stage1:after-done ] && ! grep -q 'saved replays' "$run/logs/stage1.log"; then
        echo "crash_run: replay counts from the saved prefix were missing after $point"
        fail=$((fail + 1))
    fi
    snapshot "$run" > "$work/partial.have"
    same "checkpoint resume after $point" "$work/partial.want" "$work/partial.have"
done

echo "crash_run: $trials trials, $fail failed ($(($(date +%s) - start)) s)"
[ "$fail" -eq 0 ]

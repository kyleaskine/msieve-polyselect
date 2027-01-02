#!/bin/sh
# M6 gate on the GPU (STANDALONE_PLAN.md, M6): polyselect run on a bounded C194 search,
# stage 1 and the e0 stream sharing the GPU.
#
#   stream     polyselect run --stream: best.poly; the reference snapshot for the rest
#   batch      the same search as stage1, import --policy canonical-v1 and ropt in another
#              directory: the same top_input.ms, resopt output, results and summary.json
#              (run_dir aside), and an e0.txt equal to e0.log's E blocks joined
#   nostream   polyselect run (the default: the e0 after stage 1): the same files as
#              the streamed run
#   kills      SIGKILL during stage 1's second a_d (streamed, resumed with only --run-dir,
#              so with the e0 after stage 1), at the e0 stream's commit of its second unit
#              (before fsync; resumed with --stream), and during breadth (the default
#              run); each resume must leave the streamed run's files.
#              Both kill points moved when --q-slices 4 was added, and neither needed a
#              new value: the stage 1 kill waits on "a_d": "120120" in the status rather
#              than on a unit index, so it now lands in one of that coefficient's four
#              slices (units 4-7 of 12) instead of the whole of unit 1, and the e0 kill's
#              POLYSELECT_CRASH_UNIT=2 is now a_d 60060's third slice rather than the
#              third coefficient, so it commits a shorter prefix of the pool.
#
#   sh tests/gate_run.sh [STEP...]       default: stream batch nostream kills
#
# The search: the C194 of fixtures/stage1/c194_60060_q1e8.json at a_d 60060, 120120 and
# 138600 (the first three of its production list), special-q 1e8 to 1.1e8 (msieve-s's
# audit window, as that golden); the C194 run's job parameters, lattice and q band, with
# --extract 200 --seeds 20 --depth-seeds 4 --depth-maxcells 1e12 --murphy-seeds 2, and
# --aprog 1 --q-slices 4, so the streamed path runs on sub-coefficient units. Each
# run takes a few minutes. Every GPU run first waits for tests/gpu_free.sh (never
# alongside CUDA linear algebra). BIN selects the build; WORK (default build/gate_run)
# holds the runs.
cd "$(dirname "$0")/.." || exit 1
bin=${BIN:-build/polyselect}
work=${WORK:-build/gate_run}
steps=${*:-stream batch nostream kills}
mkdir -p "$work"
fail=0
n=$(sed -n 's/^  "n": "\([0-9]*\)",$/\1/p' fixtures/stage1/c194_60060_q1e8.json)
printf '60060\n120120\n138600\n' > "$work/coeffs.txt"
# --aprog 1 --q-slices 4 are explicit, and shared by both arms, for two reasons. The batch
# arm runs `polyselect stage1`, which does not read polyselect-defaults.json, against a
# `polyselect run` that does -- so without them the run arm would take the C200 tier's
# q_slices 32 / aprog 1 and the two arms' hits.ms could never match. And pinning them here
# keeps this gate's meaning fixed if those tier values later move. 4 slices rather than the
# tier's 32 because the point is to exercise the streamed path on sub-coefficient units
# (the e0 stream coalesces them, stream_e0.cpp:355), not to re-test slicing itself, which
# `make gate-stage1 STEPS=slices` covers; 32 would add ~8 min of per-slice setup.
stage1_args="--n $n --coeff-list $work/coeffs.txt --qmin 100000000 --qmax 110000000 --aprog 1 --q-slices 4"
ropt_args="--params job:32,33,16.5,80000000 --lattice 17,32768 --qband 80000000,450000000,7 --extract 200
 --seeds 20 --depth-seeds 4 --depth-maxcells 1e12 --murphy-seeds 2"

# the GPU check, retried for up to ten minutes; never skips the linear algebra check
gpu_wait() {
    tries=0
    until sh tests/gpu_free.sh > /dev/null; do
        tries=$((tries + 1))
        [ "$tries" -lt 60 ] || { sh tests/gpu_free.sh; return 1; }
        sleep 10
    done
}
# polyselect run in $1 with the full arguments, then any given; output to $1.out
prun() {
    dir=$1
    shift
    gpu_wait || return 1
    # shellcheck disable=SC2086
    "$bin" run --run-dir "$dir" $stage1_args $ropt_args "$@" >> "$dir.out" 2>&1
}
resume() { # $1 the run directory, then any arguments
    dir=$1
    shift
    gpu_wait || return 1
    "$bin" run --run-dir "$dir" "$@" >> "$dir.out" 2>&1
}
# crash_run.sh's snapshot, for runs in different directories: every file but logs,
# status and the lock, each checkpoint without its "seconds" line, and the results
# without the lines that name the run directory (summary.json's run_dir, the report's
# paths; so the export record, which has their digests, is left out)
snapshot() {
    (cd "$1" && find . -type f ! -path './logs/*' ! -path './checkpoints/*' ! -name status.json ! -name .lock \
        ! -path ./results/report.txt ! -path ./results/summary.json | LC_ALL=C sort | xargs sha256sum)
    printf 'results/summary.json '
    grep -v '"run_dir"' "$1/results/summary.json" | sha256sum
    printf 'results/report.txt '
    grep -v -E '^(Run|Polynomial|Finalists): ' "$1/results/report.txt" | sha256sum
    for f in $(cd "$1" && find checkpoints -type f ! -name export.json | LC_ALL=C sort); do
        printf '%s ' "$f"
        grep -v '"seconds"' "$1/$f" | sha256sum
    done
}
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
same() { # $1 what, $2 $3 files
    if cmp -s "$2" "$3"; then
        return 0
    fi
    echo "gate_run: $1 differs"
    fail=$((fail + 1))
    return 1
}
match_stream() { # $1 name, $2 directory
    snapshot "$2" > "$work/$1.snap"
    if same "$1's files against the streamed run's" "$work/stream.snap" "$work/$1.snap"; then
        echo "gate_run: $1: the same files as the streamed run"
    else
        diff "$work/stream.snap" "$work/$1.snap" | head -n 8
    fi
}
# true if $1/status.json has a line matching each of the patterns after it
status_is() {
    f=$1/status.json
    shift
    [ -f "$f" ] || return 1
    for p in "$@"; do
        grep -q -- "$p" "$f" || return 1
    done
}
# waits (up to an hour) until $2/status.json matches the patterns after it, then kills
# the run (its polyselect, the child of shell $1) with SIGKILL; false if it never got there
# batch, nostream and kills all compare against the stream step: batch against its run
# directory, the other two against stream.snap. That step must therefore have run, in this
# invocation or an earlier one that left $work behind. Checked up front, because otherwise
# each arm reports a difference against a file that does not exist and a missing
# prerequisite reads as three real failures. The mirror of gate_stage1.sh's caps lesson,
# where a missing partner made the comparison pass silently instead.
needs_stream() {
    [ -f "$work/stream.snap" ] && [ -d "$work/stream" ] && return 0
    echo "gate_run: $1 compares against the stream step, which has not run in $work."
    echo "gate_run: use 'make gate-run STEPS=\"stream $1\"', or keep an earlier run's $work."
    fail=$((fail + 1))
    return 1
}
kill_at_stage() {
    sh_pid=$1
    shift
    for _ in $(seq 18000); do
        status_is "$@" && break
        kill -0 "$sh_pid" 2> /dev/null || return 1
        sleep 0.2
    done
    target=$(pgrep -P "$sh_pid" -x polyselect)
    [ -n "$target" ] && status_is "$@" && kill -9 "$target" 2> /dev/null
}

for step in $steps; do
    case $step in
    stream)
        rm -rf "$work/stream" "$work/stream.out" "$work/stream.snap"
        start=$(date +%s)
        if prun "$work/stream" --stream; then
            snapshot "$work/stream" > "$work/stream.snap"
            echo "gate_run: stream: best.poly in $(($(date +%s) - start)) s; $(grep '^run: stage 1' "$work/stream.out")"
            grep -q '^Policy: canonical-v1$' "$work/stream/results/report.txt" || {
                echo "gate_run: stream: the report doesn't name canonical-v1"
                fail=$((fail + 1))
            }
        else
            echo "gate_run: stream: polyselect run failed; see $work/stream.out"
            fail=$((fail + 1))
        fi ;;
    batch)
        needs_stream batch || continue
        b=$work/batch
        rm -rf "$b" "$b.out"
        start=$(date +%s)
        # shellcheck disable=SC2086
        if gpu_wait && "$bin" stage1 --run-dir "$b" --policy canonical-v1 $stage1_args >> "$b.out" 2>&1 &&
            gpu_wait && "$bin" import --run-dir "$b" --input "$b/stage1/hits.ms" >> "$b.out" 2>&1 &&
            gpu_wait && "$bin" ropt --run-dir "$b" $ropt_args >> "$b.out" 2>&1; then
            ok=1
            for f in stage1/hits.ms pipeline/top_input.ms pipeline/resopt_output.txt results/best.poly \
                     results/finalists.poly; do
                same "batch: $f" "$work/stream/$f" "$b/$f" || ok=0
            done
            grep -v '"run_dir"' "$work/stream/results/summary.json" > "$work/summary.stream"
            grep -v '"run_dir"' "$b/results/summary.json" > "$work/summary.batch"
            same "batch: summary.json" "$work/summary.stream" "$work/summary.batch" || ok=0
            e0_pairs "$work/stream/stream/e0.log" > "$work/e0_joined.txt"
            same "batch: import/e0.txt against e0.log's blocks" "$work/e0_joined.txt" "$b/import/e0.txt" || ok=0
            [ "$ok" = 1 ] && echo "gate_run: batch: identical to the streamed run ($(($(date +%s) - start)) s)"
        else
            echo "gate_run: batch: the batch path failed; see $b.out"
            fail=$((fail + 1))
        fi ;;
    nostream)
        needs_stream nostream || continue
        rm -rf "$work/nostream" "$work/nostream.out"
        if prun "$work/nostream"; then
            match_stream nostream "$work/nostream"
        else
            echo "gate_run: nostream: polyselect run failed; see $work/nostream.out"
            fail=$((fail + 1))
        fi ;;
    kills)
        needs_stream kills || continue
        # during stage 1's second unit
        d=$work/kill_stage1
        rm -rf "$d" "$d.out"
        prun "$d" --stream &
        sh_pid=$!
        if kill_at_stage "$sh_pid" "$d" '"stage": "stage1"' '"a_d": "120120"'; then
            wait "$sh_pid"
            if resume "$d"; then match_stream kill_stage1 "$d"; else
                echo "gate_run: kill_stage1: the resumed run failed; see $d.out"
                fail=$((fail + 1))
            fi
        else
            wait "$sh_pid"
            echo "gate_run: kill_stage1: never reached the second unit; see $d.out"
            fail=$((fail + 1))
        fi
        # at the e0 stream's commit of its second unit
        d=$work/kill_e0
        rm -rf "$d" "$d.out"
        POLYSELECT_CRASH_AT=e0:before-fsync POLYSELECT_CRASH_UNIT=2 prun "$d" --stream
        if [ $? -eq 137 ] && grep -q 'crash injected at e0:before-fsync' "$d.out"; then
            if resume "$d" --stream; then match_stream kill_e0 "$d"; else
                echo "gate_run: kill_e0: the resumed run failed; see $d.out"
                fail=$((fail + 1))
            fi
        else
            echo "gate_run: kill_e0: no crash at e0:before-fsync; see $d.out"
            fail=$((fail + 1))
        fi
        # during breadth
        d=$work/kill_breadth
        rm -rf "$d" "$d.out"
        prun "$d" &
        sh_pid=$!
        if kill_at_stage "$sh_pid" "$d" '"stage": "breadth'; then
            wait "$sh_pid"
            if resume "$d"; then match_stream kill_breadth "$d"; else
                echo "gate_run: kill_breadth: the resumed run failed; see $d.out"
                fail=$((fail + 1))
            fi
        else
            wait "$sh_pid"
            echo "gate_run: kill_breadth: never reached breadth; see $d.out"
            fail=$((fail + 1))
        fi ;;
    *)
        echo "gate_run: unknown step $step"
        fail=$((fail + 1)) ;;
    esac
done
echo "gate_run: $fail failure(s)"
[ "$fail" -eq 0 ]

#!/bin/sh
# M6 measurement (STANDALONE_PLAN.md, M6 gate): time to best.poly for the same search
# in several ways, all under canonical-v1, in rounds whose order rotates:
#
#   run        polyselect run: stage 1, then the e0 in the same process (the default
#              since this measurement)
#   stream     polyselect run --stream: the e0 stream beside stage 1, its sopt on the GPU
#   streamcpu  polyselect run --stream-cpu: the same with its sopt on the CPU port (2 threads)
#   commands   polyselect stage1 --policy canonical-v1, then import of its hits.ms, then
#              ropt (the sequential path the plan compares against)
#
#   ARMS="run stream commands" sh measurements/20261114_run/ab.sh [ROUNDS] > runs.tsv
#
# ARMS (default "run stream commands") lists the arms; round r runs them rotated left by
# r - 1, so each arm takes each place in turn. ROUNDS defaults to 5.
#
# The search: the C157 of fixtures/stage1/c157_420.json at a_d 420, 480 and 540 (the
# whole special-q range, as msieve would), then a cut-down root optimization that is the
# same in every arm. Each run, and each of the commands arm's three commands, waits for
# tests/gpu_free.sh (the waits inside an arm are left out of its times; in the README's
# two measurements the import and ropt didn't wait). Prints one TSV line per run:
# round, arm, then seconds from its start until stage 1 was done, the e0 results were all
# in, the top extract was ranked and best.poly was written; the whole run's user and
# system seconds; the 1-minute load at its end; and best.poly's sha256 (the same in every
# run, or the arms disagree).
cd "$(dirname "$0")/../.." || exit 1
rounds=${1:-5}
arms=${ARMS:-run stream commands}
bin=${BIN:-build/polyselect}
work=${WORK:-build/ab_run}
mkdir -p "$work"
n=$(sed -n 's/^  "n": "\([0-9]*\)",$/\1/p' fixtures/stage1/c157_420.json)
printf '420\n480\n540\n' > "$work/coeffs.txt"
stage1_args="--n $n --coeff-list $work/coeffs.txt"
ropt_args="--params job:29,29,14,5000000 --extract 200 --seeds 10 --depth-seeds 2 --depth-maxcells 1e12
 --murphy-seeds 1"

wait_free() {
    until sh tests/gpu_free.sh > /dev/null 2>&1; do sleep 30; done
}
now() { date +%s.%N; }
since() { echo "$1 $(now)" | awk '{ printf "%.1f", $2 - $1 }'; }
load() { cut -d' ' -f1 /proc/loadavg; }
# polyselect run; its own lines give the phase times
run_arm() { # $1 round, $2 arm, $3 extra run arguments
    d=$work/$2
    rm -rf "$d" "$d.out"
    wait_free
    t0=$(now)
    # shellcheck disable=SC2086
    (/usr/bin/time -f '%U\t%S' "$bin" run --run-dir "$d" $stage1_args $ropt_args $3 > "$d.out" 2> "$d.time")
    total=$(since "$t0")
    phases=$(sed -n 's/^run: stage 1 done at \([0-9.]*\) s, e0 drained at \([0-9.]*\) s .*, ranked at \([0-9.]*\) s$/\1\t\2\t\3/p' "$d.out")
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$phases" "$total" "$(tail -n 1 "$d.time")" "$(load)" \
        "$(sha256sum < "$d/results/best.poly" | cut -c1-16)"
}
# wait_free inside an arm, with the time it took added to $waited (left out of the arm's
# times, so the check costs the arm nothing)
wait_free_timed() {
    w0=$(now)
    wait_free
    waited=$(echo "$waited $w0 $(now)" | awk '{ printf "%.3f", $1 + $3 - $2 }')
}
commands_arm() { # $1 round; each command waits for the GPU check
    d=$work/commands
    rm -rf "$d" "$d.out"
    wait_free
    waited=0
    t0=$(now)
    # shellcheck disable=SC2086
    (/usr/bin/time -f '%U\t%S' "$bin" stage1 --run-dir "$d" --policy canonical-v1 $stage1_args > "$d.out" 2> "$d.time1")
    t1=$(since "$t0")
    wait_free_timed
    (/usr/bin/time -f '%U\t%S' "$bin" import --run-dir "$d" --input "$d/stage1/hits.ms" >> "$d.out" 2> "$d.time2")
    t2=$(echo "$(since "$t0") $waited" | awk '{ printf "%.1f", $1 - $2 }')
    wait_free_timed
    # shellcheck disable=SC2086
    (/usr/bin/time -f '%U\t%S' "$bin" ropt --run-dir "$d" $ropt_args >> "$d.out" 2> "$d.time3")
    total=$(echo "$(since "$t0") $waited" | awk '{ printf "%.1f", $1 - $2 }')
    cpu=$(cat "$d.time1" "$d.time2" "$d.time3" | grep -E '^[0-9.]+	[0-9.]+$' |
        awk -F'\t' '{ u += $1; s += $2 } END { printf "%.2f\t%.2f", u, s }')
    printf '%s\tcommands\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$t1" "$t2" "$t2" "$total" "$cpu" "$(load)" \
        "$(sha256sum < "$d/results/best.poly" | cut -c1-16)"
}

# $1 places to rotate, then the arms
rotate() {
    k=$1
    shift
    i=0
    for a; do [ "$i" -ge "$k" ] && printf '%s ' "$a"; i=$((i + 1)); done
    i=0
    for a; do [ "$i" -lt "$k" ] && printf '%s ' "$a"; i=$((i + 1)); done
}

printf 'round\tarm\tstage1_s\te0_done_s\tranked_s\tbest_s\tuser_s\tsys_s\tload1\tbest_sha\n'
# shellcheck disable=SC2086
set -- $arms
for r in $(seq "$rounds"); do
    for a in $(rotate $(((r - 1) % $#)) "$@"); do
        case $a in
        run) run_arm "$r" run "" ;;
        stream) run_arm "$r" stream --stream ;;
        streamcpu) run_arm "$r" streamcpu --stream-cpu ;;
        commands) commands_arm "$r" ;;
        *) echo "ab.sh: unknown arm $a" >&2; exit 2 ;;
        esac
    done
done

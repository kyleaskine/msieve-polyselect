#!/bin/sh
# Stage 1 lanes A/B (STANDALONE_PLAN.md, M7): polyselect stage1 on one coefficient, the
# M6 build against this one at one and two lanes, the arms' order rotating each round.
# Every run waits for tests/gpu_free.sh first (never alongside CUDA linear algebra).
#
#   sh measurements/20261114_stage1_gaps/ab.sh WORKLOAD [ROUNDS] > runs_WORKLOAD.tsv
#
# WORKLOAD: c194 (the C194 golden's slice: a_d 60060, special-q 1e8 to 1.1e8) or c157
# (the C157 golden's whole a_d 420). ROUNDS defaults to 5. ARMS (default "m6 lanes1
# lanes2 poll2s") picks the arms: m6 is M6_BIN (default build/m7/m6src/build/polyselect,
# the M6 commit built from git archive); lanes1 and lanes2 this build with --lanes 1 and
# 2 and --gpu-wait block (the context's blocking sync, as M6 waits); poll2s two lanes with
# --gpu-wait poll (the default: polling, 20 us sleeps, 1 us timer slack). The README's
# poll2 arm (polling with the default 50 us slack) was an experiment in an earlier build
# (environment variables POLYSELECT_STAGE1_POLL_US and _SLACK_NS), which this build
# doesn't have.
#
# Prints one TSV line per run: round, arm, wall s, user s, sys s, the coefficient's own
# seconds from the stage 1 log, batches, hits, sha256 of hits.log (first 16), 1-minute
# load.
set -e
cd "$(dirname "$0")/../.."
workload=${1:?workload: c194 or c157}
rounds=${2:-5}
arms=${ARMS:-m6 lanes1 lanes2 poll2s}
bin=${BIN:-build/polyselect}
m6=${M6_BIN:-build/m7/m6src/build/polyselect}
work=${WORK:-build/ab_stage1_gaps}
case $workload in
c194) fx=fixtures/stage1/c194_60060_q1e8.json
      args="--min-coeff 60060 --max-coeff 60060 --qmin 100000000 --qmax 110000000" ;;
c157) fx=fixtures/stage1/c157_420.json
      args="--min-coeff 420 --max-coeff 420" ;;
*) echo "ab.sh: unknown workload $workload" >&2; exit 1 ;;
esac
n=$(sed -n 's/^  "n": "\([0-9]*\)",$/\1/p' "$fx")
mkdir -p "$work"

wait_free() {
    tries=0
    until sh tests/gpu_free.sh > /dev/null 2>&1; do
        tries=$((tries + 1))
        [ "$tries" -lt 120 ] || { echo "ab.sh: the GPU never came free" >&2; exit 1; }
        sleep 30
    done
}
run_arm() { # $1 round, $2 arm
    dir="$work/$workload.$2"
    rm -rf "$dir"
    case $2 in
    m6) cmd="$m6 stage1"; extra="" ;;
    lanes1) cmd="$bin stage1"; extra="--lanes 1 --gpu-wait block" ;;
    lanes2) cmd="$bin stage1"; extra="--lanes 2 --gpu-wait block" ;;
    poll2s) cmd="$bin stage1"; extra="--lanes 2 --gpu-wait poll" ;;
    *) echo "ab.sh: unknown arm $2" >&2; exit 1 ;;
    esac
    wait_free
    # shellcheck disable=SC2086
    t=$(/usr/bin/time -f '%e\t%U\t%S' $cmd --run-dir "$dir" --n "$n" $args $extra 2>&1 > "$dir.out" | tail -n 1)
    line=$(grep 'polys in' "$dir/logs/stage1.log" | tail -n 1)
    secs=$(echo "$line" | sed -n 's/.* polys in \([0-9.]*\) s; \([0-9]*\) batches.*/\1/p')
    batches=$(echo "$line" | sed -n 's/.* polys in \([0-9.]*\) s; \([0-9]*\) batches.*/\2/p')
    hits=$(grep -c '^n: ' "$dir/stage1/hits.ms")
    sha=$(sha256sum "$dir/stage1/hits.log" | cut -c1-16)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$t" "$secs" "$batches" "$hits" "$sha" \
        "$(cut -d' ' -f1 /proc/loadavg)"
}

printf 'round\tarm\twall_s\tuser_s\tsys_s\tcoeff_s\tbatches\thits\thitslog_sha\tload1\n'
set -- $arms
k=$#
for r in $(seq "$rounds"); do
    # rotate: round r starts at arm (r - 1) mod k
    i=0
    for a in "$@"; do
        eval "arm_$i=\$a"
        i=$((i + 1))
    done
    j=0
    while [ "$j" -lt "$k" ]; do
        idx=$(( (j + r - 1) % k ))
        eval "a=\$arm_$idx"
        run_arm "$r" "$a"
        j=$((j + 1))
    done
done

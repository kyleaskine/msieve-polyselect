#!/bin/sh
# Stage 1 hits/s A/B (STANDALONE_PLAN.md, M5 gate): msieve-s's GPU stage 1 against
# polyselect stage1 on the C157 golden's coefficient, a_d = 420, in interleaved pairs
# whose order alternates. Each run waits for tests/gpu_free.sh. msieve runs as the user
# runs it (-np1 -nps, collengine=gerbicz, no collstats) in a scratch copy of the golden's
# work directory; msieve-s is only read.
#
#   sh measurements/20261113_stage1/ab.sh [PAIRS]      (default 5) > ab.tsv
#
# Prints one TSV line per run: pair, tool, wall s, user s, sys s, hits, 1-minute load.
set -e
cd "$(dirname "$0")/../.."
pairs=${1:-5}
ref=${MSIEVE_S:-/home/kylea/msieve-s}
bin=${BIN:-build/polyselect}
work=${WORK:-build/ab_stage1}
n=$(sed -n 's/^  "n": "\([0-9]*\)",$/\1/p' fixtures/stage1/c157_420.json)
mkdir -p "$work/msieve"
printf '%s\n' "$n" > "$work/msieve/worktodo.ini"
cp "$ref/stage1_core.ptx" "$work/msieve/"

wait_free() {
    until sh tests/gpu_free.sh > /dev/null 2>&1; do sleep 30; done
}
load() { cut -d' ' -f1 /proc/loadavg; }
run_msieve() {
    rm -f "$work/msieve/msieve.dat.ms" "$work/msieve/msieve.log" "$work/msieve/msieve.dat"
    t=$( (cd "$work/msieve" && /usr/bin/time -f '%e\t%U\t%S' "$ref/msieve" -np1 \
        "min_coeff=420 max_coeff=420 collengine=gerbicz colllib=$ref/cub/collision_engine.so" -nps \
        > stdout.txt 2> time.txt; tail -n 1 time.txt))
    printf '%s\tmsieve\t%s\t%s\t%s\n' "$1" "$t" "$(grep -c '^n: ' "$work/msieve/msieve.dat.ms")" "$(load)"
}
run_polyselect() {
    rm -rf "$work/ps"
    t=$( /usr/bin/time -f '%e\t%U\t%S' "$bin" stage1 --run-dir "$work/ps" --n "$n" --min-coeff 420 \
        --max-coeff 420 > "$work/ps.out" 2> "$work/ps.time"; tail -n 1 "$work/ps.time")
    printf '%s\tpolyselect\t%s\t%s\t%s\n' "$1" "$t" "$(grep -c '^n: ' "$work/ps/stage1/hits.ms")" "$(load)"
}

printf 'pair\ttool\twall_s\tuser_s\tsys_s\thits\tload1\n'
for i in $(seq "$pairs"); do
    if [ $((i % 2)) = 1 ]; then
        wait_free; run_msieve "$i"
        wait_free; run_polyselect "$i"
    else
        wait_free; run_polyselect "$i"
        wait_free; run_msieve "$i"
    fi
done

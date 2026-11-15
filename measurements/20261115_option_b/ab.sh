#!/bin/sh
# Option B bound, wall time (README.md here): polyselect stage1 on the C194 golden's slice
# (a_d 60060, special-q 1e8 to 1.1e8; two lanes, polling: the defaults) for each variant
# of variants.py, the arms' order rotating each round. Only base finds hits; the others
# time a batch. Every run waits for tests/gpu_free.sh (never alongside CUDA linear algebra).
#
#   sh measurements/20261115_option_b/ab.sh [ROUNDS] > runs_ab.tsv     (ARMS to choose)
#
# Prints one TSV line per run: round, arm, wall s, user s, sys s, the coefficient's own
# seconds from the stage 1 log, batches, hits, sha256 of hits.log (first 16), 1-minute load.
cd "$(dirname "$0")/../.." || exit 1
rounds=${1:-5}
arms=${ARMS:-base nopout packed packed_pout}
work=${WORK:-build/optb/runs}
fx=fixtures/stage1/c194_60060_q1e8.json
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
    dir="$work/ab.$2"
    rm -rf "$dir"
    wait_free
    t=$(/usr/bin/time -f '%e\t%U\t%S' "build/optb/$2/build/polyselect" stage1 --run-dir "$dir" --n "$n" \
        --min-coeff 60060 --max-coeff 60060 --qmin 100000000 --qmax 110000000 2>&1 > "$dir.out" | tail -n 1)
    line=$(grep 'polys in' "$dir/logs/stage1.log" | tail -n 1)
    secs=$(echo "$line" | sed -n 's/.* polys in \([0-9.]*\) s; \([0-9]*\) batches.*/\1/p')
    batches=$(echo "$line" | sed -n 's/.* polys in \([0-9.]*\) s; \([0-9]*\) batches.*/\2/p')
    hits=$(grep -c '^n: ' "$dir/stage1/hits.ms" 2>/dev/null)
    sha=$(sha256sum "$dir/stage1/hits.log" | cut -c1-16)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$t" "$secs" "$batches" "$hits" "$sha" \
        "$(cut -d' ' -f1 /proc/loadavg)"
}

printf 'round\tarm\twall_s\tuser_s\tsys_s\tcoeff_s\tbatches\thits\thitslog_sha\tload1\n'
set -- $arms
k=$#
for r in $(seq "$rounds"); do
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

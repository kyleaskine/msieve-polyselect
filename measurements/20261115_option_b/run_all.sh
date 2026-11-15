#!/bin/sh
# Everything for the Option B bound and the lanes retest, once the user's CUDA linear
# algebra has finished (README.md here): waits up to 14 h for tests/gpu_free.sh, then
#   1. the lanes A/B again (measurements/20261114_stage1_gaps/runs_c194_4.tsv);
#   2. each variant's device time by kernel: nsys on one lane, the C194 golden's a_d 60060
#      with special-q 1e8 to 1.02e8 (kernels_<variant>.txt, from tools/nsys_gaps.py);
#   3. the variants' wall-time A/B (runs_ab.tsv, ab.sh).
# Build the variants first: python3 measurements/20261115_option_b/variants.py
cd "$(dirname "$0")/../.." || exit 1
d=measurements/20261115_option_b
w=build/optb/runs
mkdir -p "$w"
n=$(sed -n 's/^  "n": "\([0-9]*\)",$/\1/p' fixtures/stage1/c194_60060_q1e8.json)

wait_free() { # $1 tries, $2 seconds between
    tries=0
    until sh tests/gpu_free.sh > /dev/null 2>&1; do
        tries=$((tries + 1))
        [ "$tries" -lt "$1" ] || { echo "run_all: the GPU never came free"; sh tests/gpu_free.sh; exit 1; }
        sleep "$2"
    done
}

echo "waiting for the GPU $(date '+%F %T')"
wait_free 168 300
echo "GPU free $(date '+%F %T'), load $(cut -d' ' -f1 /proc/loadavg)"

ARMS="m6 lanes2 poll2s" sh measurements/20261114_stage1_gaps/ab.sh c194 5 \
    > measurements/20261114_stage1_gaps/runs_c194_4.tsv 2> "$w/ab_lanes.err"
echo "lanes A/B exit $? $(date +%T)"

for v in base nopout nostore noload packed packed_pout; do
    rm -rf "$w/nsys_$v.run" "$w/nsys_$v.nsys-rep" "$w/nsys_$v.sqlite"
    wait_free 24 5
    nsys profile -t cuda -o "$w/nsys_$v" "build/optb/$v/build/polyselect" stage1 --run-dir "$w/nsys_$v.run" \
        --n "$n" --min-coeff 60060 --max-coeff 60060 --qmin 100000000 --qmax 102000000 --lanes 1 \
        > "$w/nsys_$v.out" 2>&1
    nsys export --type sqlite -o "$w/nsys_$v.sqlite" "$w/nsys_$v.nsys-rep" > /dev/null 2>&1
    { python3 tools/nsys_gaps.py "$w/nsys_$v.sqlite" --top 8; grep 'polys in' "$w/nsys_$v.run/logs/stage1.log"; } \
        > "$d/kernels_$v.txt" 2>&1
    echo "nsys $v $(date +%T)"
done

sh "$d/ab.sh" 5 > "$d/runs_ab.tsv" 2> "$w/ab_optb.err"
echo "variants A/B exit $? $(date +%T)"

#!/bin/sh
# The packed-slot engine as built (README.md here, "The real build"): a copy of the tree's
# build/polyselect as build/optb/real, nsys of it as for the variants (kernels_real.txt),
# then the wall-time A/B against base (runs_real.tsv). Every GPU run waits for
# tests/gpu_free.sh (never alongside CUDA linear algebra).
#
#   sh measurements/20261115_option_b/run_real.sh [ROUNDS]
cd "$(dirname "$0")/../.." || exit 1
d=measurements/20261115_option_b
w=build/optb/runs
mkdir -p "$w" build/optb/real/build
cp build/polyselect build/optb/real/build/polyselect
n=$(sed -n 's/^  "n": "\([0-9]*\)",$/\1/p' fixtures/stage1/c194_60060_q1e8.json)

tries=0
until sh tests/gpu_free.sh > /dev/null 2>&1; do
    tries=$((tries + 1))
    [ "$tries" -lt 120 ] || { echo "run_real: the GPU never came free"; sh tests/gpu_free.sh; exit 1; }
    sleep 30
done
v=real
rm -rf "$w/nsys_$v.run" "$w/nsys_$v.nsys-rep" "$w/nsys_$v.sqlite"
nsys profile -t cuda -o "$w/nsys_$v" "build/optb/$v/build/polyselect" stage1 --run-dir "$w/nsys_$v.run" \
    --n "$n" --min-coeff 60060 --max-coeff 60060 --qmin 100000000 --qmax 102000000 --lanes 1 \
    > "$w/nsys_$v.out" 2>&1
nsys export --type sqlite -o "$w/nsys_$v.sqlite" "$w/nsys_$v.nsys-rep" > /dev/null 2>&1
{ python3 tools/nsys_gaps.py "$w/nsys_$v.sqlite" --top 8; grep 'polys in' "$w/nsys_$v.run/logs/stage1.log"; } \
    > "$d/kernels_$v.txt" 2>&1
echo "nsys $v $(date +%T)"

ARMS="base real" sh "$d/ab.sh" "${1:-5}" > "$d/runs_real.tsv" 2> "$w/ab_real.err"
echo "A/B exit $? $(date +%T)"

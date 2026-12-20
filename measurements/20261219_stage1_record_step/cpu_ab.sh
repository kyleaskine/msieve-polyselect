#!/bin/sh
# An older polyselect against the working tree's, both on the CPU reference, on the windows
# tests/gate_stage1.sh uses for its reference step plus a quarter-window, two wide-q and a
# no-q-bound window. stage1/hits.ms must match byte for byte.
#   sh cpu_ab.sh <the other polyselect> [work directory]
# Build the other one with: git archive <rev> | tar -x -C DIR && make -C DIR -j
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
old=${1:?usage: cpu_ab.sh <the other polyselect> [work directory]}
new=build/polyselect
work=${2:-build/cpu_ab}
rm -rf "$work"; mkdir -p "$work"
jf() { sed -n "s/^  \"$2\": \"\{0,1\}\([^\",]*\)\"\{0,1\},\{0,1\}\$/\1/p" "$1" | head -n 1; }
c157=$(jf fixtures/stage1/c157_420.json n)
c194=$(jf fixtures/stage1/c194_60060_q1e8.json n)
c115=$(echo "$c157" | cut -c1-114)1
c125=$(echo "$c157" | cut -c1-124)1
fail=0
run() { # name, then args
    name=$1; shift
    for which in old new; do
        bin=$old; [ "$which" = new ] && bin="$new"
        rm -rf "$work/$name.$which"
        if ! nice -n 19 "$bin" stage1 --run-dir "$work/$name.$which" --cpu-reference "$@" \
                > "$work/$name.$which.out" 2>&1; then
            echo "$name: the $which build failed; see $work/$name.$which.out"; fail=$((fail+1)); return
        fi
    done
    n=$(grep -c '^n: ' "$work/$name.new/stage1/hits.ms")
    if cmp -s "$work/$name.old/stage1/hits.ms" "$work/$name.new/stage1/hits.ms"; then
        echo "$name: identical, $n polynomials"
        [ "$n" -gt 0 ] || { echo "$name: no hits, so the comparison tests nothing"; fail=$((fail+1)); }
    else
        echo "$name: DIFFERENT ($n polynomials in the new build)"; fail=$((fail+1))
    fi
}
run c115_r32   --n "$c115" --min-coeff 12 --max-coeff 120 --qmax 3000 --aprog 1
run c115_r64   --n "$c115" --min-coeff 12 --max-coeff 120 --qmax 3000 --aprog 3
run c115_auto  --n "$c115" --min-coeff 12 --max-coeff 48  --qmax 3000
run c125_pp64  --n "$c125" --min-coeff 60 --max-coeff 400 --qmax 5000 --aprog 1
run c125_aprog2 --n "$c125" --min-coeff 60 --max-coeff 240 --qmax 5000 --aprog 2
run c125_quarter --n "$c125" --min-coeff 60 --max-coeff 400 --qmax 5000 --aprog 1 --offset-alpha 0.25
run wide_2_32  --n "$c194" --min-coeff 60060 --max-coeff 60060 --qmin 4294967296 --qmax 4295017296
run wide_3x    --n "$c194" --min-coeff 60060 --max-coeff 60060 --qmin 12884901888 --qmax 12885051888
run nobound    --n "$c157" --min-coeff 420 --max-coeff 420 --qmin 1356314230 --qmax 1356364230 --no-q-bound
echo "cpu A/B: $fail failure(s)"
exit $fail

#!/bin/sh
# Production wall A/B of item 4 step 3, on the three bench_box windows.
#
#   sh measurements/20261226_transform_coprime/wall_ab.sh [rounds] [windows]
#
# The arms are two whole builds, build/cop_{0,1}, differing only in -DPS_TRANS_COPRIME.
# The switch is on search.cpp's proof, not on the kernels, so both arms compile
# byte-identical device SASS (checked: one sha256 for both) and differ only in the
# coprime_from each group reports. The measurement is therefore of the skipped gcds
# themselves and of nothing the change did to codegen -- holding the flag was separately
# measured to cost no registers on any of the 24 pp64 instances. Coverage is 84-94% of the
# single-root group, growing with N (measurements/20261226_coprime_split/), so C217 should
# gain most if the gcd is worth anything; C193 is the middle of the range where the
# short-q path takes over. Both arms must give the window's recorded polynomial count and
# hits.ms sha256 from tools/bench_box.sh's table, which every run is checked against; a
# disagreement is logged as MISMATCH and its run directory kept rather than deleted.
# The arm order reverses on alternate rounds, so a drift in machine load over the run
# cannot favour whichever arm goes first. Wall clock by `date`, because steady_clock runs
# 3-5% fast under WSL2 (CLAUDE.md). Every run is gated with tests/gpu_free.sh.
cd "$(dirname "$0")/../.." || exit 1
rounds=${1:-5}
windows=${2:-"c172 c193 c217"}
work=build/cop_wall_ab
out=$work/results.txt
out=${OUT:-$out}  # before the guard below, which must test the file actually written
mkdir -p "$work" || exit 1
for a in cop_0 cop_1; do
    [ -x "build/$a/polyselect" ] || { echo "wall_ab: no build/$a/polyselect"; exit 1; }
done

# window a_d qmin qmax want_polys want_sha  (tools/bench_box.sh's table)
table='
c172 2520 150000000 172000000 5217 87566eaaae01fb5c4057a307632f64350ea03e651b9da568de4a64bbba40d848
c193 138600 4270000000 4320000000 1869 e77541ac467567547613f44160fe1957cc14ae4187cd615e8fd3af380d6a1808
c217 360360 4292000000 4297000000 197 25dd81897c0417d25ff2abe5a4ff17d428e8bce144b795156be57ef156a1ab1d
'
# The `eval "n=\$n_$w"` below defeats static tracking, so these read as unused and `n` as
# unassigned. Both are false positives, as in the 12-22 script this is adapted from.
# shellcheck disable=SC2034
n_c172=$(sed -n 's/^n_c172=//p' tools/bench_box.sh)
# shellcheck disable=SC2034
n_c193=$(sed -n 's/^n_c193=//p' tools/bench_box.sh)
# shellcheck disable=SC2034
n_c217=$(sed -n 's/^n_c217=//p' tools/bench_box.sh)

# One invocation, one file. sum.py keys rows by (window, round), so appending a second run
# to the same file would overwrite some rounds, leave others from the first run, and
# summarise the two as one measurement.
if [ -s "$out" ] && grep -qv '^#' "$out" 2> /dev/null; then
    echo "wall_ab: $out already has rows; move it aside or set OUT=<path>"
    exit 1
fi
echo "# round window arm wall_s polys sha256_12 load" > "$out"

for r in $(seq 1 "$rounds"); do
    for w in $windows; do
        # shellcheck disable=SC2046
        set -- $(echo "$table" | awk -v w="$w" '$1 == w')
        ad=$2 qmin=$3 qmax=$4 want_polys=$5 want_sha=$6
        eval "n=\$n_$w"
        # reverse the order on even rounds
        if [ $((r % 2)) -eq 0 ]; then arms="cop_1 cop_0"; else arms="cop_0 cop_1"; fi
        for arm in $arms; do
            bin=build/$arm/polyselect
            extra=""
            rd=$work/$w-$arm-$r
            rm -rf "${rd:?}" "$rd.coeffs" "$rd.out"
            echo "$ad" > "$rd.coeffs" || exit 1
            # the gate must stop the run, not just report: wait for a free card
            until sh tests/gpu_free.sh > /dev/null 2>&1; do sleep 30; done
            load=$(cut -d' ' -f1 /proc/loadavg)
            t0=$(date +%s.%N)
            # shellcheck disable=SC2086,SC2154
            nice -n 19 "$bin" stage1 --run-dir "$rd" --dev 0 --n "$n" --coeff-list "$rd.coeffs" \
                --qmin "$qmin" --qmax "$qmax" $extra > "$rd.out" 2>&1
            status=$?
            t1=$(date +%s.%N)
            wall=$(echo "$t1 $t0" | awk '{printf "%.3f", $1 - $2}')
            if [ "$status" != 0 ]; then
                echo "$r $w $arm FAIL FAIL none $load" | tee -a "$out"
                tail -3 "$rd.out"
                continue
            fi
            hits=$rd/stage1/hits.ms
            polys=$(grep -c '^n: ' "$hits")
            sha=$(sha256sum "$hits" | cut -c1-64)
            short=$(echo "$sha" | cut -c1-12)
            if [ "$polys" != "$want_polys" ] || [ "$sha" != "$want_sha" ]; then
                echo "$r $w $arm $wall $polys $short $load   MISMATCH want $want_polys ${want_sha}" | tee -a "$out"
                # keep the run: a hit-set disagreement is the one thing this script exists to
                # catch, and deleting its hits.ms would leave nothing to look at
                echo "wall_ab: kept $rd for inspection"
                continue
            fi
            echo "$r $w $arm $wall $polys $short $load" | tee -a "$out"
            # the run directories are large; the numbers above are what the measurement keeps
            rm -rf "${rd:?}" "$rd.coeffs"
        done
    done
done
echo "ALLDONE"

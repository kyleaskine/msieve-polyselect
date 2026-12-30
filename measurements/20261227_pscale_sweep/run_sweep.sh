#!/bin/sh
# Run the 3x3 progression-range sweep (p_max_mult in {32,48,64} x p_scale in {2.4,4.0,6.0})
# for C170 or C208, gating every GPU run with tests/gpu_free.sh and timing with wall clock.
#
#   sh measurements/20261227_pscale_sweep/run_sweep.sh c170|c208
#
# Writes per-arm run directories and sopt outputs under build/pscale_sweep/<target>/,
# and records wall times in build/pscale_sweep/<target>/timings.txt.
set -e
cd "$(dirname "$0")/../.." || exit 1

target=${1:?usage: run_sweep.sh c170|c208}
W=build/pscale_sweep
D="$W/$target"
mkdir -p "$D"

n_c170=10061998928089051737717523459603835859147239709826695052539993966520210692775710757259761210379478956310452268918039368493576144922240373619642972248534990243048041803173
n_c208=1991979465818281600729772904112164050259923915688976657421881215882651768187880988247353946968897309297043932926120829163302830265532734505542550001985183019017300829357915414016745088424005327578745897580143

case "$target" in
    c170)
        n=$n_c170
        ad=15120
        qmin=100000000
        qmax=150000000
        ;;
    c208)
        n=$n_c208
        ad=360360
        qmin=1000000000
        qmax=1025000000
        ;;
    *)
        echo "run_sweep: unknown target '$target' (expected c170 or c208)" >&2
        exit 1
        ;;
esac

echo "$ad" > "$D/coeffs.txt"

gpu_wait() {
    tries=0
    until sh tests/gpu_free.sh > /dev/null; do
        tries=$((tries + 1))
        [ "$tries" -lt 60 ] || { sh tests/gpu_free.sh; return 1; }
        sleep 5
    done
}

# Warm up CUDA context once (not timed) using a tiny 1-root window on control build
gpu_wait
rm -rf "$D/warmup"
"$W/polyselect_m64_s2.4" stage1 --run-dir "$D/warmup" --dev 0 --n "$n" \
    --coeff-list "$D/coeffs.txt" --qmin 1 --qmax 1 > /dev/null 2>&1 || true
rm -rf "$D/warmup"

timings="$D/timings.txt"
printf "# target=%s ad=%s qmin=%s qmax=%s\n" "$target" "$ad" "$qmin" "$qmax" > "$timings"
printf "# tag mult scale stage1_wall_s load1 sopt_wall_s\n" >> "$timings"

for mult in 64 48 32; do
    for scale in 2.4 4.0 6.0; do
        tag="m${mult}_s${scale}"
        bin="$W/polyselect_${tag}"
        rd="$D/$tag"
        rm -rf "$rd" "$rd.out" "$rd.sopt.txt"

        gpu_wait
        load1=$(cut -d' ' -f1 /proc/loadavg)
        t0=$(date +%s.%N)
        "$bin" stage1 --run-dir "$rd" --dev 0 --n "$n" --coeff-list "$D/coeffs.txt" \
            --qmin "$qmin" --qmax "$qmax" > "$rd.out" 2>&1
        t1=$(date +%s.%N)
        s1_wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", b - a }')

        # Production GPU sopt (effort 0) on all hits of this arm
        gpu_wait
        ts0=$(date +%s.%N)
        build/polyselect sopt -gpu -dev 0 "$rd/stage1/hits.ms" > "$rd.sopt.txt" 2> "$rd.sopt.err"
        ts1=$(date +%s.%N)
        sopt_wall=$(awk -v a="$ts0" -v b="$ts1" 'BEGIN { printf "%.3f", b - a }')

        printf "%s %s %s %s %s %s\n" "$tag" "$mult" "$scale" "$s1_wall" "$load1" "$sopt_wall" >> "$timings"
        echo "[$target] $tag done: stage1=${s1_wall}s (load $load1), sopt=${sopt_wall}s"
    done
done

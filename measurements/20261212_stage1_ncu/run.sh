#!/bin/sh
# ncu on slices of bench_box's c172 and c217 windows: each stage 1 kernel's duration and
# its throughput against the SM, DRAM and L2 limits, at the card's own clocks
# (--clock-control none). Gated by gpu_free.sh before each run.
set -u
cd "$(dirname "$0")/../.." || exit 1 # the project root
out=build/ncu_probe
rm -rf "$out"
mkdir -p "$out" || exit 1
ncu=/usr/local/cuda/bin/ncu
n_c172=$(sed -n 's/^n_c172=//p' tools/bench_box.sh)
n_c217=$(sed -n 's/^n_c217=//p' tools/bench_box.sh)
if [ "${#n_c172}" != 172 ] || [ "${#n_c217}" != 217 ]; then echo "bad N"; exit 1; fi

probe() { # name N a_d qmin qmax
    echo "$3" > "$out/$1.coeffs"
    sh tests/gpu_free.sh || return 1
    echo "=== $1 $(date)"
    "$ncu" --clock-control none --set basic --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
        --launch-skip 400 --launch-count 300 --export "$out/$1" --force-overwrite \
        build/polyselect stage1 --run-dir "$out/$1.run" --dev 0 --n "$2" --coeff-list "$out/$1.coeffs" \
        --qmin "$4" --qmax "$5" > "$out/$1.out" 2>&1
    st=$?
    echo "$1: ncu exit $st at $(date)"
    tail -n 3 "$out/$1.out"
    grep "polys in" "$out/$1.run/logs/stage1.log" | cut -c1-120
    return $st
}
probe c172 "$n_c172" 2520 150000000 151000000 || exit 1
sleep 5
probe c217 "$n_c217" 360360 4294500000 4295500000

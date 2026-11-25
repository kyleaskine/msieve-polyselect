#!/bin/sh
# Rebuild the spread test (../README.md, ../spread.txt): CPU only, nice 19, about 25 min on
# 8 threads. Work files (samples and per-hit outputs, about 30 MB) go in build/q_spread.
#   sh measurements/20261124_q_quality/spread/run.sh      (from the repo root)
set -e
M=measurements/20261124_q_quality
W=build/q_spread
mkdir -p $W
make build/libps_host.a
# the exact sopt path with the experiment's candidate options (PS_SPREAD, PS_SPREAD_ADD,
# PS_MULTI; unset, it is src/sopt/sopt_exact.cpp's)
patch -o $W/sopt_exact_spread.cpp src/sopt/sopt_exact.cpp < $M/spread/sopt_spread.patch
F="-O2 -std=c++17 -ffp-contract=off -fno-fast-math -fopenmp -Isrc -Ibuild"
g++ $F -c $W/sopt_exact_spread.cpp -o $W/sopt_exact_spread.o
g++ $F $M/spread/driver.cpp $W/sopt_exact_spread.o build/libps_host.a -lgmp -lm -o $W/sopt_spread
nice -n 19 python3 $M/spread/samples.py $W
run() { # sample tag [VAR=value...]
    s=$1 t=$2
    shift 2
    env OMP_NUM_THREADS=8 "$@" nice -n 19 $W/sopt_spread $W/$s.poly > $W/${s}_$t.txt
}
run thr f1
for F in 1 3 10 30 100 300; do run low f$F PS_SPREAD=$F; done
for F in 1 3 10 30 100; do run high f$F PS_SPREAD=$F; done
run low add30 PS_SPREAD=30 PS_SPREAD_ADD=1
run high add30 PS_SPREAD=30 PS_SPREAD_ADD=1
run same f1
run same f30 PS_SPREAD=30
run blo f1
run blo add100 PS_SPREAD=100 PS_SPREAD_ADD=1
run blo multi PS_MULTI=1
for F in 0.03 0.3 1; do run bhi f$F PS_SPREAD=$F; done
run bhi add100 PS_SPREAD=100 PS_SPREAD_ADD=1
run bhi multi PS_MULTI=1
python3 $M/spread/summary.py $W > $M/spread.txt

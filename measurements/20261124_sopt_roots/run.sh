#!/bin/sh
# Rebuild README.md here: the C214 sample (every 100th hit, as ../20261123_sopt_lambda/),
# effort-0 sopt on the exact path with CADO's double resultant (base), with the missed exact
# roots added (add), and with the exact roots only (exact). CPU only, nice 19, about 2
# minutes on 8 threads. Work files (about 10 MB) go in build/sopt_roots.
#   sh measurements/20261124_sopt_roots/run.sh      (from the repo root)
set -e
M=measurements/20261124_sopt_roots
W=build/sopt_roots
stock=4f87f16dd000c1ecbffa6f5d527c7eb00ed919d6
mkdir -p $W/sopt
make build/libps_host.a
git show "$stock:src/sopt/sopt_exact.cpp" > $W/sopt_exact_stock.cpp
git show "$stock:src/sopt/sopt_exact.h" > $W/sopt/sopt_exact.h
patch -o $W/sopt_exact_roots.cpp $W/sopt_exact_stock.cpp < $M/sopt_roots.patch
F="-O2 -std=c++17 -ffp-contract=off -fno-fast-math -fopenmp -I$W -Isrc -Ibuild"
g++ $F -c $W/sopt_exact_roots.cpp -o $W/sopt_exact_roots.o
g++ $F $M/driver.cpp $W/sopt_exact_roots.o build/libps_host.a -lgmp -lm -o $W/sopt_roots
awk -v RS= -v ORS='\n\n' 'NR % 100 == 1' runs/c214/import/hits.poly > $W/c214_sample.poly
OMP_NUM_THREADS=8 nice -n 19 $W/sopt_roots $W/c214_sample.poly > $W/base.txt
OMP_NUM_THREADS=8 PS_ROOTS=1 nice -n 19 $W/sopt_roots $W/c214_sample.poly > $W/add.txt
OMP_NUM_THREADS=8 PS_ROOTS=2 nice -n 19 $W/sopt_roots $W/c214_sample.poly > $W/exact.txt
python3 $M/summary.py $W > $M/roots.txt

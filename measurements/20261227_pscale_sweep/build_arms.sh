#!/bin/sh
# Build the 9 progression-range sweep binaries (p_max_mult in {32,48,64} x p_scale in
# {2.4,4.0,6.0}) plus the Y1-free sopt scorer from measurements/20261124_q_quality/spread/.
# Reuses all already-built .o/.cu.o objects in build/ and recompiles only search.cpp per arm
# (~1 s/arm, identical device SASS across all 9 arms).
set -e
cd "$(dirname "$0")/../.." || exit 1

# Ensure build/ objects and libps_host.a match the current headers before linking sweep arms.
make -j build/polyselect build/libps_host.a

W=build/pscale_sweep
mkdir -p "$W"

# Collect all object files that link into build/polyselect except build/src/stage1/search.o.
objs=""
for f in \
    build/src/core/*.o \
    build/src/driver/*.o \
    build/src/policy/*.o \
    build/src/ropt/*.o \
    build/src/score/*.o \
    build/src/sopt/*.o \
    build/src/stage1/*.o
do
    [ "$f" = "build/src/stage1/search.o" ] && continue
    objs="$objs $f"
done

for mult in 32 48 64; do
    for scale in 2.4 4.0 6.0; do
        tag="m${mult}_s${scale}"
        g++ -O2 -g -std=c++17 -ffp-contract=off -fno-fast-math -fopenmp -Wall -Wextra \
            -Isrc -Ibuild -DPS_STAGE1_P_MAX_MULT=${mult}u -DPS_STAGE1_P_SCALE=${scale} \
            -c src/stage1/search.cpp -o "$W/search_${tag}.o"
        /usr/local/cuda/bin/nvcc -arch=sm_120 -ccbin g++ -Xcompiler -fopenmp \
            $objs "$W/search_${tag}.o" -o "$W/polyselect_${tag}" -lgmp -lm
    done
done

# Build the Y1-free sopt scorer (same patch & driver as measurements/20261124_q_quality/spread/).
M=measurements/20261124_q_quality
patch -o "$W/sopt_exact_spread.cpp" src/sopt/sopt_exact.cpp < "$M/spread/sopt_spread.patch"
F="-O2 -std=c++17 -ffp-contract=off -fno-fast-math -fopenmp -Isrc -Ibuild"
g++ $F -c "$W/sopt_exact_spread.cpp" -o "$W/sopt_exact_spread.o"
g++ $F "$M/spread/driver.cpp" "$W/sopt_exact_spread.o" build/libps_host.a -lgmp -lm -o "$W/sopt_spread"

echo "built 9 sweep binaries + sopt_spread in $W"

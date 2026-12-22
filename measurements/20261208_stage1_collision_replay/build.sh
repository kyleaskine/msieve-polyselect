#!/bin/sh
set -eu
measurement=$(dirname "$0")
out=${1:-build/collision-replay}
mkdir -p "$out"
make -j8 BUILD="$out" "$out/libps_host.a"
python3 "$measurement/generate.py" "$out/generated_gpu.cuh"
"${NVCC:-/usr/local/cuda/bin/nvcc}" -std=c++17 -O2 -arch=sm_120 -rdc=true --fmad=false --ftz=false \
    --prec-div=true --prec-sqrt=true -Xptxas=-v -Xcompiler -fopenmp,-ffp-contract=off,-fno-fast-math,-Wall \
    -Isrc -I"$out" -I"$measurement" "$measurement/main.cu" "$out/libps_host.a" -lgmp -lm -o "$out/replay"

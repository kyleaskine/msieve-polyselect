// Device counterpart of test_fp_host.cpp: with --fmad=false, a*b + c on the GPU is
// unfused, and fma() still fuses.

#include <cmath>
#include <cuda_runtime.h>

#include "check.h"

__global__ void mul_add(const double *in, double *out)
{
    out[0] = in[0] * in[1] + in[2];
    out[1] = fma(in[0], in[1], in[2]);
}

int main()
{
    const double in[3] = {1 + 0x1p-30, 1 + 0x1p-30, -(1 + 0x1p-29)};
    double out[2] = {-1, -1};
    double *d_in = nullptr, *d_out = nullptr;
    CHECK(cudaMalloc(&d_in, sizeof in) == cudaSuccess);
    CHECK(cudaMalloc(&d_out, sizeof out) == cudaSuccess);
    CHECK(cudaMemcpy(d_in, in, sizeof in, cudaMemcpyHostToDevice) == cudaSuccess);
    mul_add<<<1, 1>>>(d_in, d_out);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaMemcpy(out, d_out, sizeof out, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK_BITS(out[0], 0.0);
    CHECK_BITS(out[1], 0x1p-60);
    cudaFree(d_in);
    cudaFree(d_out);
    return check_done("test_fp_gpu");
}

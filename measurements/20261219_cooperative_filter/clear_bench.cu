#include <cstdio>
#include <cuda_runtime.h>
__global__ void clear32(unsigned *p, unsigned n) {
    unsigned s = gridDim.x * blockDim.x;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += s) p[i] = 0;
}
__global__ void clear128(uint4 *p, unsigned n) {
    unsigned s = gridDim.x * blockDim.x;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += s) p[i] = make_uint4(0,0,0,0);
}
int main() {
    const unsigned words = (1u << 27) / 32;           // 2^27 bits = 16 MiB = 4,194,304 words
    unsigned *p; cudaMalloc(&p, (size_t)words * 4);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int warm = 0; warm < 3; warm++) { clear32<<<288,256>>>(p, words); }
    cudaDeviceSynchronize();
    const int reps = 200;
    float ms;
    cudaEventRecord(a); for (int i = 0; i < reps; i++) clear32<<<288,256>>>(p, words);
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("32-bit stores, 288x256: %8.3f us a clear, %7.1f GB/s\n",
           ms * 1000.0 / reps, (double)words * 4 * reps / (ms / 1000.0) / 1e9);
    cudaEventRecord(a); for (int i = 0; i < reps; i++) clear128<<<288,256>>>((uint4 *)p, words / 4);
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("uint4 stores,  288x256: %8.3f us a clear, %7.1f GB/s\n",
           ms * 1000.0 / reps, (double)words * 4 * reps / (ms / 1000.0) / 1e9);
    cudaEventRecord(a); for (int i = 0; i < reps; i++) cudaMemsetAsync(p, 0, (size_t)words * 4);
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("cudaMemsetAsync:        %8.3f us a clear, %7.1f GB/s\n",
           ms * 1000.0 / reps, (double)words * 4 * reps / (ms / 1000.0) / 1e9);
    return 0;
}

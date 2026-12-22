// Does a small bit table stay in L1 under random probes, and how much cheaper is it than
// probing a 16 MiB table in L2? This is the premise behind replacing the collision
// filter's Select pass (random probes into a 16 MiB table) with a 64 KiB Bloom.
#include <cstdio>
#include <chrono>

__device__ __forceinline__ unsigned long long h64(unsigned long long x)
{
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 29;
    return x;
}

// Plain coherent loads, which is what the filter must use: ld.global.nc is not invalidated
// across a grid.sync(), so the Bloom cannot read its table through the read-only path.
//
// `const unsigned *__restrict__` is exactly the signature that makes nvcc emit
// LDG.E.CONSTANT, i.e. the read-only path this comment claims to avoid; the first version of
// this probe had it, so the ratio it measured was taken on a path the real kernel cannot use
// (found in review, 2026-12-22). Dropping __restrict__ gives plain LDG.E, matching
// replay_bloom_select's `a.dup[...]`. Check with:
//     nvcc -arch=sm_120 -O2 -c probe.cu && cuobjdump -sass probe.o | grep -o 'LDG\.E[A-Z.]*'
template <unsigned WordsMask>
__global__ void probe(const unsigned *table, unsigned long long *out, int iters, unsigned long long seed)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long x = seed + id;
    unsigned long long hits = 0;
    for (int i = 0; i < iters; i++) {
        x = h64(x);
        const unsigned w = (unsigned)(x >> 5) & WordsMask;   // random word in the table
        const unsigned b = 1u << (unsigned)(x & 31);
        hits += (table[w] & b) ? 1 : 0;
    }
    out[id] = hits;
}

int main()
{
    const int tpb = 256;
    int sms = 0, bps = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, probe<16383u>, tpb, 0);
    const int blocks = bps * sms;
    const int iters = 4096;
    const long long probes = (long long)blocks * tpb * iters;
    printf("%d blocks x %d threads (%d/SM), %d probes a thread = %.2f G probes a run\n\n",
           blocks, tpb, bps, iters, probes / 1e9);

    unsigned *t16m, *t64k, *t8m;
    cudaMalloc(&t16m, 16u << 20);
    cudaMalloc(&t8m, 8u << 20);
    cudaMalloc(&t64k, 64u << 10);
    cudaMemset(t16m, 0x5a, 16u << 20);
    cudaMemset(t8m, 0x5a, 8u << 20);
    cudaMemset(t64k, 0x5a, 64u << 10);
    unsigned long long *out;
    cudaMalloc(&out, (size_t)blocks * tpb * 8);

    auto run = [&](const char *name, auto kernel, const unsigned *tab) {
        kernel<<<blocks, tpb>>>(tab, out, iters, 12345);     // warm up
        cudaDeviceSynchronize();
        // CUDA events, not steady_clock: CLAUDE.md records that steady_clock runs 3-5% fast
        // under WSL2, and clear_bench.cu next door already uses events. A uniform bias cancels
        // in the ratio these runs exist for, but the absolute G probes/s is quoted against
        // clear_bench's figures, so the two must be measured the same way.
        cudaEvent_t beg, fin;
        cudaEventCreate(&beg); cudaEventCreate(&fin);
        double best = 1e30;
        for (int r = 0; r < 3; r++) {
            cudaEventRecord(beg);
            kernel<<<blocks, tpb>>>(tab, out, iters, 12345 + r);
            cudaEventRecord(fin);
            cudaEventSynchronize(fin);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, beg, fin);
            if (ms < best) best = ms;
        }
        cudaEventDestroy(beg); cudaEventDestroy(fin);
        printf("%-28s %8.2f ms   %7.1f G probes/s\n", name, best, probes / best / 1e6);
        return best;
    };

    const double a = run("64 KiB table (L1?)", probe<16383u>, t64k);        // 16384 words
    const double b = run("8 MiB table (L2)", probe<2097151u>, t8m);
    const double c = run("16 MiB table (L2)", probe<4194303u>, t16m);
    printf("\n16 MiB / 64 KiB = %.2fx   8 MiB / 64 KiB = %.2fx\n", c / a, b / a);
    printf("(the Select pass probes the big table once an entry; the Bloom design probes the small one)\n");
    cudaFree(t16m); cudaFree(t8m); cudaFree(t64k); cudaFree(out);
    return 0;
}

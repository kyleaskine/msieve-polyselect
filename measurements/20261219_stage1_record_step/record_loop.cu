#include <cstdint>
#include "stage1/trans.h"
using namespace ps::s1;

template <int NR> __global__ void cur(const uint64_t *__restrict__ roots, const uint64_t *__restrict__ starts,
                    uint64_t pp, uint32_t w, uint64_t inv, uint32_t records, uint64_t *__restrict__ out)
{
    uint64_t st[NR];
#pragma unroll
    for (int m = 0; m < NR; m++) st[m] = starts[m];
#pragma unroll 1
    for (uint32_t r = 0; r < records; r++) {
        const uint64_t qroot = roots[r] % pp;
#pragma unroll
        for (int m = 0; m < NR; m++)
            out[r * NR + m] = montmul64(modsub64(st[m], qroot, pp), inv, pp, w);
    }
}

template <int NR> __global__ void nxt(const uint64_t *__restrict__ roots, const uint64_t *__restrict__ starts,
                    uint64_t pp, uint32_t w, uint64_t inv, uint32_t records, uint64_t *__restrict__ out)
{
    uint64_t sc[NR];
#pragma unroll
    for (int m = 0; m < NR; m++) sc[m] = montmul64(starts[m], inv, pp, w);
#pragma unroll 1
    for (uint32_t r = 0; r < records; r++) {
        const uint64_t t = montmul64(roots[r], inv, pp, w);
#pragma unroll
        for (int m = 0; m < NR; m++)
            out[r * NR + m] = modsub64(sc[m], t, pp);
    }
}
template __global__ void cur<1>(const uint64_t*,const uint64_t*,uint64_t,uint32_t,uint64_t,uint32_t,uint64_t*);
template __global__ void nxt<1>(const uint64_t*,const uint64_t*,uint64_t,uint32_t,uint64_t,uint32_t,uint64_t*);
template __global__ void cur<5>(const uint64_t*,const uint64_t*,uint64_t,uint32_t,uint64_t,uint32_t,uint64_t*);
template __global__ void nxt<5>(const uint64_t*,const uint64_t*,uint64_t,uint32_t,uint64_t,uint32_t,uint64_t*);

/* Host/device portability. Headers marked PS_HD compile both with nvcc (device code)
 * and with a plain C++ compiler (host), so the arithmetic can be unit-tested on the
 * CPU against the CADO reference dumps without a GPU. From msieve-s
 * stage23_gpu/include/hd.h. */
#pragma once

#ifdef __CUDACC__
#define PS_HD __host__ __device__ __forceinline__
/* Large routines: real calls on the device, so inlining doesn't multiply code size. */
#define PS_HD_CALL __host__ __device__ __noinline__
/* PS_HD_CALL for a non-template function defined in a header: `inline` too, so nvcc's
   host copy has the same (vague) linkage as a C++ compiler's and two .cu files that
   include it still link (PS_HD_CALL alone gives a strong symbol) */
#define PS_HD_CALL_INLINE __host__ __device__ __noinline__ inline
#else
#define PS_HD inline
#define PS_HD_CALL inline
#define PS_HD_CALL_INLINE inline
#endif

/* Unroll a loop whose trip count is a compile-time constant, so its array stays in
   registers. Only in the device pass: g++ does this on its own for a small constant
   count and warns about the pragma, and nvcc runs the host pass through g++. */
#if defined(__CUDA_ARCH__)
#define PS_UNROLL _Pragma("unroll")
#else
#define PS_UNROLL
#endif

#include <stdint.h>

namespace ps {

/* Number of leading zero bits of a nonzero 32-bit word. */
PS_HD int clz32(uint32_t x)
{
#if defined(__CUDA_ARCH__)
    return __clz((int)x);
#else
    return __builtin_clz(x);
#endif
}

} // namespace ps

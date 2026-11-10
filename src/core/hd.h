/* Host/device portability. Headers marked PS_HD compile both with nvcc (device code)
 * and with a plain C++ compiler (host), so the arithmetic can be unit-tested on the
 * CPU against the CADO reference dumps without a GPU. From msieve-s
 * stage23_gpu/include/hd.h. */
#pragma once

#ifdef __CUDACC__
#define PS_HD __host__ __device__ __forceinline__
/* Large routines: real calls on the device, so inlining doesn't multiply code size. */
#define PS_HD_CALL __host__ __device__ __noinline__
#else
#define PS_HD inline
#define PS_HD_CALL inline
#endif

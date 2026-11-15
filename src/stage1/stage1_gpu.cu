/* Stage 1 on the GPU: msieve's transform kernels (stage1_core.cu, as src/stage1/trans.h)
 * and the Gerbicz collision engine of msieve-s (cub/collision_engine.cu, written for
 * msieve-s by its owner), with the capacity handling described in stage1_gpu.h. The
 * engine's kernels are the reference's, less its debug output and its sort-path
 * remnants; its statistics histogram is left out. */
#include "stage1/stage1_gpu.h"

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <sys/prctl.h>
#include <time.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ps { namespace s1 {

namespace {

#define S1_CHECK(call)                                                                                         \
    do {                                                                                                       \
        const cudaError_t e_ = (call);                                                                         \
        if (e_ != cudaSuccess)                                                                                 \
            throw std::runtime_error(std::string("stage 1 GPU: ") + #call + ": " + cudaGetErrorString(e_));    \
    } while (0)

typedef uint32_t uint32;
typedef uint64_t uint64;
typedef int64_t int64;

/* ---- msieve's transform kernels ---------------------------------------------------- */

__global__ void k_trans_pp32_r32(const uint32_t *p_array, uint32_t num_p, const uint32_t *start_roots,
                                 uint32_t num_roots, uint32_t *p_out, uint32_t *roots_out, const SpecialQ *q_batch,
                                 uint32_t num_specialq, uint32_t specialq_block, uint32_t num_entries,
                                 uint32_t shift, uint32_t num_aprog_vals)
{
    trans_pp32_r32(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y, p_array, num_p, start_roots, num_roots, p_out,
                   roots_out, q_batch, num_specialq, specialq_block, num_entries, shift, num_aprog_vals);
}

__global__ void k_trans_pp32_r64(const uint32_t *p_array, uint32_t num_p, const uint32_t *start_roots,
                                 uint32_t num_roots, uint32_t *p_out, uint64_t *roots_out, const SpecialQ *q_batch,
                                 uint32_t num_specialq, uint32_t specialq_block, uint32_t num_entries,
                                 uint32_t shift, uint32_t num_aprog_vals)
{
    trans_pp32_r64(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y, p_array, num_p, start_roots, num_roots, p_out,
                   roots_out, q_batch, num_specialq, specialq_block, num_entries, shift, num_aprog_vals);
}

__global__ void k_trans_pp64_r64(const uint32_t *p_array, uint32_t num_p, const uint64_t *start_roots,
                                 uint32_t num_roots, uint32_t *p_out, int64_t *roots_out, const SpecialQ *q_batch,
                                 uint32_t num_specialq, uint32_t specialq_block, uint32_t num_entries,
                                 uint32_t shift, uint32_t num_aprog_vals)
{
    trans_pp64_r64(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y, p_array, num_p, start_roots, num_roots, p_out,
                   roots_out, q_batch, num_specialq, specialq_block, num_entries, shift, num_aprog_vals);
}

/* ---- the Gerbicz collision engine ---------------------------------------------------- */

const uint32 kLog2NumBuckets = 14;
const uint32 kNumBuckets = 1u << kLog2NumBuckets;
const uint64 kBucketHashMix = 0x9E3779B97F4A7C15ULL;
const int kMaxFilterIters = 20;
const uint32 kBlockThreads = 128;
const uint32 kMaxCIlog2 = 20;
const uint32 kMaxDSize = (1u << kMaxCIlog2) + 64u;
const uint32 kMaxSSize = ((1u << kMaxCIlog2) >> 5) + 64u;

__host__ __device__ inline uint32 compute_bucket(uint64 key)
{
    return (uint32)((key * kBucketHashMix) >> (64 - kLog2NumBuckets));
}

__device__ inline uint32 compute_ilog2(uint32 cnt, uint32 key_bits)
{
    if (cnt == 0)
        return 5;
    const uint32 lg = 31u - __clz(cnt);
    uint32 il = max(5u, lg + 5u);
    const uint32 hash_bits_available = key_bits - kLog2NumBuckets;
    if (il > hash_bits_available)
        il = hash_bits_available;
    return il;
}

__device__ inline uint32 compute_capped_ilog2(uint32 cnt, uint32 key_bits, uint32 max_tsize_words)
{
    uint32 il = compute_ilog2(cnt, key_bits);
    uint32 max_il = 5u;
    if (max_tsize_words > 1u)
        max_il += 31u - __clz(max_tsize_words);
    if (il > max_il)
        il = max_il;
    return il;
}

__device__ void clear_table_parallel(uint32 *tbl, uint32 nwords)
{
    for (uint32 j = threadIdx.x; j < nwords; j += kBlockThreads)
        tbl[j] = 0;
}

__device__ uint32 gcd32_generic(uint32 a, uint32 b)
{
    while (b != 0) {
        const uint32 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

__device__ void store_hit_collision(Found *found_array, uint32 found_array_size, uint32 p1, uint32 p2, int64 root,
                                    const SpecialQ *q)
{
    /* the counter keeps counting past the array, so the host sees how much was needed */
    const uint32 index = atomicAdd(&found_array[0].p1, 1);
    if (index < found_array_size - 1) {
        Found *f = found_array + index + 1;
        f->p1 = p1;
        f->p2 = p2;
        f->q = q->p;
        f->qroot = q->root;
        f->offset = root;
    }
}

__global__ void scatter_roots_kernel(const void *__restrict__ roots, uint32 root_bytes, uint32 N, uint32 max_per_bucket,
                                     uint32 *__restrict__ bucket_count, uint32 *__restrict__ overflow_flag,
                                     uint64 *__restrict__ bucket_storage)
{
    const uint32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N)
        return;
    uint64 k;
    if (root_bytes == sizeof(uint32))
        k = ((const uint32 *)roots)[tid];
    else
        k = ((const uint64 *)roots)[tid];
    if (k == 0)
        return;
    const uint32 bucket = compute_bucket(k);
    /* warp-aggregated slots; the threads that returned above have exited, which the
       full-mask intrinsics allow (the reference's form) */
    const uint32 lane = threadIdx.x & 31u;
    const uint32 mask = __match_any_sync(0xFFFFFFFFu, bucket);
    const uint32 leader = __ffs(mask) - 1u;
    const uint32 count = __popc(mask);
    uint32 base = 0;
    if (lane == leader)
        base = atomicAdd(&bucket_count[bucket], count);
    base = __shfl_sync(0xFFFFFFFFu, base, leader);
    const uint32 within = __popc(mask & ((1u << lane) - 1u));
    const uint32 slot = base + within;
    if (slot >= max_per_bucket) {
        atomicOr(overflow_flag, 1u);
        return;
    }
    bucket_storage[(size_t)bucket * max_per_bucket + slot] = k;
}

extern __shared__ uint32 s_hash[];

/* Per bucket, keep only the keys that share a hash with another key, under a new hash
   each round, until the survivors stop shrinking: equal keys always survive together,
   so no collision is lost. */
__global__ void filter_per_bucket_kernel(const uint32 *__restrict__ bucket_count_in, uint32 max_per_bucket,
                                         uint64 *__restrict__ arr_a, uint64 *__restrict__ arr_b,
                                         uint64 *__restrict__ candidate_keys, uint32 *__restrict__ candidate_cnt,
                                         uint32 *__restrict__ candidate_overflow, uint32 candidate_cap,
                                         uint32 key_bits, uint32 max_tsize_words)
{
    const uint32 bucket = blockIdx.x;
    uint32 cnt = bucket_count_in[bucket];
    if (cnt > max_per_bucket)
        cnt = max_per_bucket;
    if (cnt == 0)
        return;

    const size_t offset = (size_t)bucket * max_per_bucket;
    uint64 *arr_in = arr_a + offset;
    uint64 *arr_out = arr_b + offset;
    uint32 *T = s_hash;
    uint32 *T2 = s_hash + max_tsize_words;
    uint32 *T3 = s_hash + 2u * max_tsize_words;

    uint32 ilog2 = compute_capped_ilog2(cnt, key_bits, max_tsize_words);
    uint32 tsize = 1u << (ilog2 - 5u);
    uint32 hash_value2 = (ilog2 >= 32u) ? 0xFFFFFFFFu : ((1u << ilog2) - 1u);
    uint32 my_shift2 = kLog2NumBuckets;

    clear_table_parallel(T, tsize);
    clear_table_parallel(T2, tsize);
    __syncthreads();
    for (uint32 j = threadIdx.x; j < cnt; j += kBlockThreads) {
        const uint64 item = arr_in[j];
        const uint32 hv = (uint32)((item >> my_shift2) & hash_value2);
        const uint32 bit = 1u << (hv & 31u);
        const uint32 prev = atomicOr(&T2[hv >> 5], bit);
        if (prev & bit)
            atomicOr(&T[hv >> 5], bit);
    }
    __syncthreads();

    __shared__ uint32 s_nsize[kMaxFilterIters];
    __shared__ uint32 s_cnt_out;
    bool emit = false;
    for (int it = 0; it < kMaxFilterIters; it++) {
        const uint32 my_shift = my_shift2;
        const uint32 hash_value = hash_value2;
        ilog2 = compute_capped_ilog2(cnt, key_bits, max_tsize_words);
        tsize = 1u << (ilog2 - 5u);
        uint32 *U, *U2, *U3;
        if ((it & 1) == 0) {
            U = T;
            U2 = T2;
            U3 = T3;
        } else {
            U = T3;
            U2 = T2;
            U3 = T;
        }
        my_shift2 = my_shift + 6u;
        if (my_shift2 + ilog2 > key_bits)
            my_shift2 = kLog2NumBuckets;
        hash_value2 = (ilog2 >= 32u) ? 0xFFFFFFFFu : ((1u << ilog2) - 1u);

        clear_table_parallel(U2, tsize);
        clear_table_parallel(U3, tsize);
        if (threadIdx.x == 0)
            s_cnt_out = 0;
        __syncthreads();

        for (uint32 j_base = 0; j_base < cnt; j_base += kBlockThreads) {
            const uint32 j = j_base + threadIdx.x;
            bool survives = false;
            uint64 item = 0;
            if (j < cnt) {
                item = arr_in[j];
                const uint32 hv = (uint32)((item >> my_shift) & hash_value);
                const uint32 bit = 1u << (hv & 31u);
                if (U[hv >> 5] & bit) {
                    const uint32 hv2 = (uint32)((item >> my_shift2) & hash_value2);
                    const uint32 bit2 = 1u << (hv2 & 31u);
                    const uint32 prev = atomicOr(&U2[hv2 >> 5], bit2);
                    if (prev & bit2)
                        atomicOr(&U3[hv2 >> 5], bit2);
                    survives = true;
                }
            }
            const uint32 vote = __ballot_sync(0xFFFFFFFFu, survives);
            const uint32 lane = threadIdx.x & 31u;
            uint32 leader_slot = 0;
            if (vote) {
                const uint32 wcount = __popc(vote);
                if (lane == 0)
                    leader_slot = atomicAdd(&s_cnt_out, wcount);
                leader_slot = __shfl_sync(0xFFFFFFFFu, leader_slot, 0);
                if (survives) {
                    const uint32 within = __popc(vote & ((1u << lane) - 1u));
                    arr_out[leader_slot + within] = item;
                }
            }
        }
        __syncthreads();
        const uint32 cnt_out = s_cnt_out;
        if (threadIdx.x == 0)
            s_nsize[it] = cnt_out;
        __syncthreads();
        cnt = cnt_out;
        uint64 *tmp = arr_in;
        arr_in = arr_out;
        arr_out = tmp;

        const bool stop_zero = cnt == 0;
        const bool stop_cap = !stop_zero && it == kMaxFilterIters - 1;
        const bool stop_conv = !stop_zero && !stop_cap && it >= 3 && s_nsize[it - 3] == s_nsize[it];
        if (stop_zero || stop_cap || stop_conv) {
            emit = true;
            break;
        }
    }
    if (!emit || cnt == 0)
        return;

    __shared__ uint32 s_emit_base;
    if (threadIdx.x == 0)
        s_emit_base = atomicAdd(candidate_cnt, cnt);
    __syncthreads();
    const uint32 base = s_emit_base;
    if (base + cnt > candidate_cap) {
        if (threadIdx.x == 0)
            atomicOr(candidate_overflow, 1u);
        return;
    }
    for (uint32 j = threadIdx.x; j < cnt; j += kBlockThreads)
        candidate_keys[base + j] = arr_in[j];
}

__global__ void dedup_kernel(const uint64 *__restrict__ sorted_keys, uint32 csize, uint64 *__restrict__ dedup_keys,
                             uint32 *__restrict__ dedup_cnt)
{
    const uint32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= csize)
        return;
    const uint64 k = sorted_keys[tid];
    const bool is_first = tid == 0 || sorted_keys[tid - 1] != k;
    const bool has_neighbor = tid + 1 < csize && sorted_keys[tid + 1] == k;
    if (is_first && has_neighbor) {
        const uint32 pos = atomicAdd(dedup_cnt, 1u);
        dedup_keys[pos] = k;
    }
}

__global__ void count_secondary_kernel(const uint64 *__restrict__ dedup_keys, uint32 csize, uint32 hash_value,
                                       uint32 *__restrict__ D, uint32 *__restrict__ S)
{
    const uint32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= csize)
        return;
    const uint64 k = dedup_keys[tid];
    const uint32 hv = (uint32)(k & hash_value);
    atomicAdd(&D[hv], 1u);
    atomicOr(&S[hv >> 5], 1u << (hv & 31u));
}

__global__ void scatter_secondary_kernel(const uint64 *__restrict__ dedup_keys, uint32 csize, uint32 hash_value,
                                         uint32 *__restrict__ D_pos, uint64 *__restrict__ X)
{
    const uint32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= csize)
        return;
    const uint64 k = dedup_keys[tid];
    const uint32 hv = (uint32)(k & hash_value);
    const uint32 slot = atomicAdd(&D_pos[hv], 1u);
    X[slot] = k;
}

__device__ inline int find_candidate_slot(uint64 k, uint32 hash_value, const uint32 *__restrict__ S,
                                          const uint32 *__restrict__ D, const uint64 *__restrict__ X,
                                          uint32 *slot_out)
{
    const uint32 hv = (uint32)(k & hash_value);
    if ((S[hv >> 5] & (1u << (hv & 31u))) == 0)
        return 0;
    const uint32 lo = D[hv], hi = D[hv + 1u];
    for (uint32 j = lo; j < hi; j++) {
        if (X[j] == k) {
            *slot_out = j;
            return 1;
        }
    }
    return 0;
}

__device__ inline uint64 load_key(const void *roots, uint32 root_bytes, uint32 tid)
{
    if (root_bytes == sizeof(uint32))
        return ((const uint32 *)roots)[tid];
    return ((const uint64 *)roots)[tid];
}

__global__ void count_matched_values_kernel(const void *__restrict__ roots, uint32 root_bytes, uint32 N,
                                            uint32 hash_value, const uint32 *__restrict__ S,
                                            const uint32 *__restrict__ D, const uint64 *__restrict__ X,
                                            uint32 dedup_count, uint32 *__restrict__ value_counts,
                                            uint32 *__restrict__ match_total, uint32 *__restrict__ value_overflow,
                                            uint32 value_cap)
{
    const uint32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N)
        return;
    const uint64 k = load_key(roots, root_bytes, tid);
    if (k == 0)
        return;
    uint32 slot;
    if (find_candidate_slot(k, hash_value, S, D, X, &slot) && slot < dedup_count) {
        const uint32 total_pos = atomicAdd(match_total, 1u);
        atomicAdd(&value_counts[slot], 1u);
        if (total_pos >= value_cap)
            atomicOr(value_overflow, 1u);
    }
}

__global__ void scatter_matched_values_kernel(const void *__restrict__ roots, const uint32 *__restrict__ values,
                                              uint32 root_bytes, uint32 N, uint32 hash_value,
                                              const uint32 *__restrict__ S, const uint32 *__restrict__ D,
                                              const uint64 *__restrict__ X, uint32 dedup_count,
                                              uint32 *__restrict__ value_cursor, uint32 *__restrict__ matched_values,
                                              uint32 value_cap)
{
    const uint32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N)
        return;
    const uint64 k = load_key(roots, root_bytes, tid);
    if (k == 0)
        return;
    uint32 slot;
    if (find_candidate_slot(k, hash_value, S, D, X, &slot) && slot < dedup_count) {
        const uint32 pos = atomicAdd(&value_cursor[slot], 1u);
        if (pos < value_cap)
            matched_values[pos] = values[tid];
    }
}

__global__ void count_and_store_matched_values_kernel(const void *__restrict__ roots, const uint32 *__restrict__ values,
                                                      uint32 root_bytes, uint32 N, uint32 hash_value,
                                                      const uint32 *__restrict__ S, const uint32 *__restrict__ D,
                                                      const uint64 *__restrict__ X, uint32 dedup_count,
                                                      uint32 *__restrict__ value_counts,
                                                      uint32 *__restrict__ match_total,
                                                      uint32 *__restrict__ value_overflow,
                                                      uint32 *__restrict__ matched_values, uint32 value_cap,
                                                      uint32 arena_width)
{
    const uint32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N)
        return;
    const uint64 k = load_key(roots, root_bytes, tid);
    if (k == 0)
        return;
    uint32 slot;
    if (find_candidate_slot(k, hash_value, S, D, X, &slot) && slot < dedup_count) {
        const uint32 total_pos = atomicAdd(match_total, 1u);
        const uint32 pos = atomicAdd(&value_counts[slot], 1u);
        const size_t arena_pos = (size_t)slot * arena_width + pos;
        if (total_pos >= value_cap)
            atomicOr(value_overflow, 1u);
        else if (pos < arena_width && arena_pos < value_cap)
            matched_values[arena_pos] = values[tid];
        else
            atomicOr(value_overflow, 1u);
    }
}

__global__ void emit_found_kernel(const uint64 *__restrict__ X, const uint32 *__restrict__ matched_values,
                                  const uint32 *__restrict__ value_offsets, uint32 dedup_count, uint32 pshift,
                                  uint32 root_bytes, const SpecialQ *__restrict__ q_batch,
                                  Found *__restrict__ found_array, uint32 found_size)
{
    const uint32 slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= dedup_count)
        return;
    const uint32 lo = value_offsets[slot], hi = value_offsets[slot + 1u];
    const uint32 mask = (1u << pshift) - 1u;
    const int64 root = root_bytes == sizeof(uint32) ? (int64)(int)((uint32)X[slot]) : (int64)X[slot];
    for (uint32 i = lo; i + 1u < hi; i++) {
        const uint32 v1 = matched_values[i];
        const uint32 q1 = v1 >> pshift, p1 = v1 & mask;
        for (uint32 j = i + 1u; j < hi; j++) {
            const uint32 v2 = matched_values[j];
            const uint32 q2 = v2 >> pshift, p2 = v2 & mask;
            if (q1 == q2 && gcd32_generic(p1, p2) == 1u)
                store_hit_collision(found_array, found_size, p1, p2, root, q_batch + q1);
        }
    }
}

/* runs before the host has read the flags: after an overflow some arena slots were
   never written this pass (stale or uninitialized, and their q index can pass the
   batch), so it emits nothing and leaves the batch to the scan path or the replay */
__global__ void emit_found_arena_kernel(const uint64 *__restrict__ X, const uint32 *__restrict__ matched_values,
                                        const uint32 *__restrict__ value_counts,
                                        const uint32 *__restrict__ value_overflow, uint32 dedup_count,
                                        uint32 pshift, uint32 root_bytes, const SpecialQ *__restrict__ q_batch,
                                        Found *__restrict__ found_array, uint32 found_size, uint32 arena_width)
{
    const uint32 slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= dedup_count || *value_overflow)
        return;
    uint32 cnt = value_counts[slot];
    if (cnt > arena_width)
        cnt = arena_width;
    const size_t base = (size_t)slot * arena_width;
    const uint32 mask = (1u << pshift) - 1u;
    const int64 root = root_bytes == sizeof(uint32) ? (int64)(int)((uint32)X[slot]) : (int64)X[slot];
    for (uint32 i = 0; i + 1u < cnt; i++) {
        const uint32 v1 = matched_values[base + i];
        const uint32 q1 = v1 >> pshift, p1 = v1 & mask;
        for (uint32 j = i + 1u; j < cnt; j++) {
            const uint32 v2 = matched_values[base + j];
            const uint32 q2 = v2 >> pshift, p2 = v2 & mask;
            if (q1 == q2 && gcd32_generic(p1, p2) == 1u)
                store_hit_collision(found_array, found_size, p1, p2, root, q_batch + q1);
        }
    }
}

uint32 host_ilog2(uint32 cnt)
{
    if (cnt <= 1)
        return 5;
    const uint32 lg = 31u - __builtin_clz(cnt);
    const uint32 il = lg + 5u;
    return il < 5u ? 5u : il;
}

template <typename T> struct DevBuf {
    T *p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : p(o.p), n(o.n)
    {
        o.p = nullptr;
        o.n = 0;
    }
    DevBuf &operator=(DevBuf &&o) noexcept
    {
        std::swap(p, o.p);
        std::swap(n, o.n);
        return *this;
    }
    ~DevBuf() { cudaFree(p); }
    /* at least count elements; contents not kept */
    void reserve(size_t count)
    {
        if (count <= n)
            return;
        cudaFree(p);
        p = nullptr;
        n = 0;
        S1_CHECK(cudaMalloc((void **)&p, count * sizeof(T)));
        n = count;
    }
};

/* what one engine pass needs grown, if anything */
enum class EngineStatus { Ok, NeedCandidates, NeedValues };

struct Engine {
    EngineCaps caps;
    int max_optin_smem = 0;
    uint32 max_n = 0, max_key_bits = 0, max_per_bucket = 0;
    uint32 cand_cap = 0, value_cap = 0;

    DevBuf<uint32> bucket_count, flags; /* flags: bucket overflow, candidate count, candidate overflow, dedup
                                           count, match total, value overflow */
    DevBuf<uint64> arr_a, arr_b, candidate_keys, sorted_keys, dedup_keys, X;
    DevBuf<uint32> D, D_scan, D_pos, S, max_bucket, value_counts, value_offsets, value_cursor, matched_values;
    DevBuf<unsigned char> cub_max, cub_sort, cub_scan_D, cub_scan_values;
    size_t cub_max_bytes = 0, cub_sort_bytes = 0, cub_scan_D_bytes = 0, cub_scan_values_bytes = 0;
    uint32 *h = nullptr; /* pinned: [0] max bucket, [1..6] the flags */
    cudaEvent_t ev_start = nullptr, ev_end = nullptr;
    bool poll_waits = true; /* Stage1GpuOptions::poll_waits */

    /* the host waits for the stream's work so far: by the context's blocking sync, or
       by polling with 20 us sleeps, which run_batch puts on a 1 us timer slack (with the
       default 50 us slack the sleeps were uneven and some runs 24% slower;
       measurements/20261114_stage1_gaps/) */
    void wait(cudaStream_t stream)
    {
        if (!poll_waits) {
            S1_CHECK(cudaStreamSynchronize(stream));
            return;
        }
        const timespec ts{0, 20000};
        for (;;) {
            const cudaError_t e = cudaStreamQuery(stream);
            if (e == cudaSuccess)
                return;
            if (e != cudaErrorNotReady)
                S1_CHECK(e);
            nanosleep(&ts, nullptr);
        }
    }

    enum { F_BUCKET_OVERFLOW, F_CAND_CNT, F_CAND_OVERFLOW, F_DEDUP_CNT, F_MATCH_TOTAL, F_VALUE_OVERFLOW, F_NUM };

    Engine(const EngineCaps &c, bool poll) : caps(c), cand_cap(c.candidates), value_cap(c.values), poll_waits(poll)
    {
        try {
            init();
        } catch (...) {
            /* a lane that doesn't fit is an expected failure (GpuBackend); the buffers
               are members, and free themselves */
            release();
            throw;
        }
    }
    ~Engine() { release(); }
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;

    void release()
    {
        if (h)
            cudaFreeHost(h);
        if (ev_start)
            cudaEventDestroy(ev_start);
        if (ev_end)
            cudaEventDestroy(ev_end);
        h = nullptr;
        ev_start = ev_end = nullptr;
    }
    void init()
    {
        S1_CHECK(cudaMallocHost((void **)&h, 8 * sizeof(uint32)));
        S1_CHECK(cudaEventCreateWithFlags(&ev_start, cudaEventBlockingSync));
        S1_CHECK(cudaEventCreateWithFlags(&ev_end, cudaEventBlockingSync));
        flags.reserve(F_NUM);
        max_bucket.reserve(1);
        int dev = 0;
        S1_CHECK(cudaGetDevice(&dev));
        S1_CHECK(cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        /* the filter's hash table is dynamic shared memory on top of its static arrays */
        cudaFuncAttributes fa;
        S1_CHECK(cudaFuncGetAttributes(&fa, filter_per_bucket_kernel));
        max_optin_smem -= (int)fa.sharedSizeBytes;
        /* the limit once, at the most any pass asks for: a function's attribute is the
           process's, and lanes launch the filter at once with different sizes */
        if (max_optin_smem > 0)
            S1_CHECK(cudaFuncSetAttribute(filter_per_bucket_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          max_optin_smem));
        alloc_candidates();
        alloc_values();
        D.reserve(kMaxDSize);
        D_scan.reserve(kMaxDSize);
        D_pos.reserve(kMaxDSize);
        S.reserve(kMaxSSize);
        bucket_count.reserve(kNumBuckets);
        cub::DeviceReduce::Max(nullptr, cub_max_bytes, bucket_count.p, max_bucket.p, (int)kNumBuckets);
        cub_max.reserve(cub_max_bytes);
        cub::DeviceScan::ExclusiveSum(nullptr, cub_scan_D_bytes, D.p, D_scan.p, (int)kMaxDSize);
        cub_scan_D.reserve(cub_scan_D_bytes);
    }

    void alloc_candidates()
    {
        candidate_keys.reserve(cand_cap);
        sorted_keys.reserve(cand_cap);
        dedup_keys.reserve(cand_cap);
        X.reserve(cand_cap);
        value_counts.reserve((size_t)cand_cap + 1);
        value_offsets.reserve((size_t)cand_cap + 1);
        value_cursor.reserve((size_t)cand_cap + 1);
        size_t bytes = 0;
        cub::DeviceRadixSort::SortKeys(nullptr, bytes, candidate_keys.p, sorted_keys.p, (int)cand_cap);
        cub_sort.reserve(bytes);
        cub_sort_bytes = bytes;
        cub::DeviceScan::ExclusiveSum(nullptr, bytes, value_counts.p, value_offsets.p, (int)(cand_cap + 1));
        cub_scan_values.reserve(bytes);
        cub_scan_values_bytes = bytes;
    }
    void alloc_values() { matched_values.reserve(value_cap); }

    /* msieve's first per-bucket capacity for n entries: the mean and six sigma */
    static uint32 bucket_estimate(uint32 n)
    {
        const uint32 mean_per_bucket = (n + kNumBuckets - 1u) / kNumBuckets;
        const uint32 sigma = (uint32)sqrt((double)mean_per_bucket + 1.0);
        return mean_per_bucket + 6u * sigma + 32u;
    }
    /* the bucket arrays' bytes for n entries at that capacity */
    static size_t bucket_bytes(uint32 n) { return 2 * (size_t)kNumBuckets * bucket_estimate(n) * sizeof(uint64); }

    void ensure_buckets(uint32 n, uint32 key_bits, uint32 min_per_bucket)
    {
        if (n <= max_n && key_bits <= max_key_bits && min_per_bucket <= max_per_bucket)
            return;
        max_n = n > max_n ? n : max_n;
        max_key_bits = key_bits > max_key_bits ? key_bits : max_key_bits;
        uint32 min_bucket = min_per_bucket > max_per_bucket ? min_per_bucket : max_per_bucket;
        uint32 est = bucket_estimate(max_n);
        if (caps.bucket_start && min_bucket == 0)
            est = caps.bucket_start;
        max_per_bucket = est > min_bucket ? est : min_bucket;
        const size_t words = (size_t)kNumBuckets * max_per_bucket;
        arr_a.reserve(words);
        arr_b.reserve(words);
    }

    /* the end of a pass: the end event, then the found array's counter slot and first
       stage_n hits (into stage, pinned) and the flags, read back in one wait */
    void read_back(const Found *found, Found *stage, uint32 stage_n, cudaStream_t stream)
    {
        S1_CHECK(cudaEventRecord(ev_end, stream));
        S1_CHECK(cudaMemcpyAsync(stage, found, (1u + stage_n) * sizeof(Found), cudaMemcpyDeviceToHost, stream));
        S1_CHECK(cudaMemcpyAsync(h + 1, flags.p, F_NUM * sizeof(uint32), cudaMemcpyDeviceToHost, stream));
        wait(stream);
    }

    /* one pass over the batch's n entries (keys_in: 32- or 64-bit roots, data_in: the
       (q << shift | p) values); hits go to found (found_size slots, counter included,
       which the caller cleared). On Ok, read_back has run: stage[0].p1 is the hit count
       and stage[1..] the first min(count, stage_n) hits, and ev_end is complete. */
    EngineStatus run(const void *keys_in, const uint32 *data_in, uint32 n, uint32 key_bits, uint32 root_bytes,
                     uint32 shift, const SpecialQ *q_batch, Found *found, uint32 found_size, Found *stage,
                     uint32 stage_n, cudaStream_t stream, BatchStats &st)
    {
        const dim3 block256(256);
        const dim3 scatter_grid((n + 255u) / 256u);
        uint32 *fl = flags.p;

        ensure_buckets(n, key_bits, 0);
        for (;;) {
            S1_CHECK(cudaMemsetAsync(bucket_count.p, 0, kNumBuckets * sizeof(uint32), stream));
            S1_CHECK(cudaMemsetAsync(fl, 0, F_NUM * sizeof(uint32), stream));
            scatter_roots_kernel<<<scatter_grid, block256, 0, stream>>>(keys_in, root_bytes, n, max_per_bucket,
                                                                         bucket_count.p, fl + F_BUCKET_OVERFLOW,
                                                                         arr_a.p);
            S1_CHECK(cudaGetLastError());
            S1_CHECK(cub::DeviceReduce::Max(cub_max.p, cub_max_bytes, bucket_count.p, max_bucket.p,
                                            (int)kNumBuckets, stream));
            S1_CHECK(cudaMemcpyAsync(h, max_bucket.p, sizeof(uint32), cudaMemcpyDeviceToHost, stream));
            S1_CHECK(cudaMemcpyAsync(h + 1, fl, sizeof(uint32), cudaMemcpyDeviceToHost, stream));
            wait(stream);
            if (!h[1] && h[0] <= max_per_bucket)
                break;
            uint32 observed = h[0];
            if (observed <= max_per_bucket)
                observed = max_per_bucket + 1u;
            st.bucket_grows++;
            ensure_buckets(n, key_bits, observed + observed / 4u + 64u);
        }
        st.bucket_max = h[0];

        uint32 max_bucket_for_hash = h[0] ? h[0] : 1;
        uint32 ilog2 = (31u - __builtin_clz(max_bucket_for_hash)) + 5u;
        const uint32 hash_bits_avail = key_bits - kLog2NumBuckets;
        if (ilog2 > hash_bits_avail)
            ilog2 = hash_bits_avail;
        uint32 max_tsize_words = 1u << (ilog2 - 5u);
        uint32 max_words = max_optin_smem > 0 ? (uint32)max_optin_smem / (3u * (uint32)sizeof(uint32)) : 0;
        if (caps.hash_words_max && (max_words == 0 || caps.hash_words_max < max_words))
            max_words = caps.hash_words_max;
        if (max_words) {
            uint32 capped = 1u;
            while ((capped << 1) <= max_words)
                capped <<= 1;
            if (max_tsize_words > capped) {
                st.hash_caps++;
                max_tsize_words = capped;
            }
        }
        const size_t hash_bytes = 3u * max_tsize_words * sizeof(uint32);
        filter_per_bucket_kernel<<<kNumBuckets, kBlockThreads, hash_bytes, stream>>>(
            bucket_count.p, max_per_bucket, arr_a.p, arr_b.p, candidate_keys.p, fl + F_CAND_CNT,
            fl + F_CAND_OVERFLOW, cand_cap, key_bits, max_tsize_words);
        S1_CHECK(cudaGetLastError());
        S1_CHECK(cudaMemcpyAsync(h + 1, fl, F_NUM * sizeof(uint32), cudaMemcpyDeviceToHost, stream));
        wait(stream);
        const uint32 cand_cnt = h[1 + F_CAND_CNT];
        st.candidates = cand_cnt;
        if (h[1 + F_CAND_OVERFLOW] || cand_cnt > cand_cap) {
            cand_cap = cand_cnt + cand_cnt / 4 + 1024;
            alloc_candidates();
            st.candidate_grows++;
            return EngineStatus::NeedCandidates;
        }
        if (cand_cnt == 0) {
            read_back(found, stage, stage_n, stream);
            return EngineStatus::Ok;
        }

        S1_CHECK(cub::DeviceRadixSort::SortKeys(cub_sort.p, cub_sort_bytes, candidate_keys.p, sorted_keys.p,
                                                (int)cand_cnt, 0, (int)(sizeof(uint64) * 8), stream));
        const dim3 dedup_grid((cand_cnt + 255u) / 256u);
        dedup_kernel<<<dedup_grid, block256, 0, stream>>>(sorted_keys.p, cand_cnt, dedup_keys.p, fl + F_DEDUP_CNT);
        S1_CHECK(cudaGetLastError());
        S1_CHECK(cudaMemcpyAsync(h + 1 + F_DEDUP_CNT, fl + F_DEDUP_CNT, sizeof(uint32), cudaMemcpyDeviceToHost,
                                 stream));
        wait(stream);
        const uint32 dedup_cnt = h[1 + F_DEDUP_CNT];
        st.dedup = dedup_cnt;
        if (dedup_cnt == 0) {
            read_back(found, stage, stage_n, stream);
            return EngineStatus::Ok;
        }

        uint32 c_ilog2 = host_ilog2(dedup_cnt + 1u);
        if (c_ilog2 > kMaxCIlog2)
            c_ilog2 = kMaxCIlog2;
        const uint32 hash_value = (1u << c_ilog2) - 1u;
        const uint32 dsize = (1u << c_ilog2) + 1u;
        const uint32 ssize = (1u << c_ilog2) / 32u + 1u;
        S1_CHECK(cudaMemsetAsync(D.p, 0, dsize * sizeof(uint32), stream));
        S1_CHECK(cudaMemsetAsync(S.p, 0, ssize * sizeof(uint32), stream));
        const dim3 dcount_grid((dedup_cnt + 255u) / 256u);
        count_secondary_kernel<<<dcount_grid, block256, 0, stream>>>(dedup_keys.p, dedup_cnt, hash_value, D.p, S.p);
        S1_CHECK(cudaGetLastError());
        S1_CHECK(cub::DeviceScan::ExclusiveSum(cub_scan_D.p, cub_scan_D_bytes, D.p, D_scan.p, (int)dsize, stream));
        S1_CHECK(cudaMemcpyAsync(D_pos.p, D_scan.p, dsize * sizeof(uint32), cudaMemcpyDeviceToDevice, stream));
        scatter_secondary_kernel<<<dcount_grid, block256, 0, stream>>>(dedup_keys.p, dedup_cnt, hash_value, D_pos.p,
                                                                        X.p);
        S1_CHECK(cudaGetLastError());

        S1_CHECK(cudaMemsetAsync(value_counts.p, 0, ((size_t)dedup_cnt + 1u) * sizeof(uint32), stream));
        const dim3 scan_grid((n + 255u) / 256u);
        const bool use_arena = dedup_cnt <= value_cap / caps.arena_width;
        if (use_arena) {
            /* the arena's hits are emitted before the host has seen the match count, and
               read back with it; when the arena overflowed the emit kernel stops (it reads
               the flag), and the scan path below emits them all (or the pass is redone
               with more room) */
            count_and_store_matched_values_kernel<<<scan_grid, block256, 0, stream>>>(
                keys_in, data_in, root_bytes, n, hash_value, S.p, D_scan.p, X.p, dedup_cnt, value_counts.p,
                fl + F_MATCH_TOTAL, fl + F_VALUE_OVERFLOW, matched_values.p, value_cap, caps.arena_width);
            S1_CHECK(cudaGetLastError());
            emit_found_arena_kernel<<<dcount_grid, block256, 0, stream>>>(
                X.p, matched_values.p, value_counts.p, fl + F_VALUE_OVERFLOW, dedup_cnt, shift, root_bytes, q_batch,
                found, found_size, caps.arena_width);
            S1_CHECK(cudaGetLastError());
            read_back(found, stage, stage_n, stream);
            const uint32 match_total = h[1 + F_MATCH_TOTAL];
            st.matched = match_total;
            if (match_total > value_cap) {
                value_cap = match_total + match_total / 4 + 1024;
                alloc_values();
                st.value_grows++;
                return EngineStatus::NeedValues;
            }
            if (!h[1 + F_VALUE_OVERFLOW])
                return EngineStatus::Ok;
            st.arena_fallbacks++;
            S1_CHECK(cudaMemsetAsync(found, 0, sizeof(Found), stream));
        } else {
            count_matched_values_kernel<<<scan_grid, block256, 0, stream>>>(
                keys_in, root_bytes, n, hash_value, S.p, D_scan.p, X.p, dedup_cnt, value_counts.p,
                fl + F_MATCH_TOTAL, fl + F_VALUE_OVERFLOW, value_cap);
            S1_CHECK(cudaGetLastError());
            S1_CHECK(cudaMemcpyAsync(h + 1 + F_MATCH_TOTAL, fl + F_MATCH_TOTAL, 2 * sizeof(uint32),
                                     cudaMemcpyDeviceToHost, stream));
            wait(stream);
            const uint32 match_total = h[1 + F_MATCH_TOTAL];
            st.matched = match_total;
            if (h[1 + F_VALUE_OVERFLOW] || match_total > value_cap) {
                value_cap = match_total + match_total / 4 + 1024;
                alloc_values();
                st.value_grows++;
                return EngineStatus::NeedValues;
            }
            if (match_total == 0) {
                read_back(found, stage, stage_n, stream);
                return EngineStatus::Ok;
            }
        }
        S1_CHECK(cub::DeviceScan::ExclusiveSum(cub_scan_values.p, cub_scan_values_bytes, value_counts.p,
                                               value_offsets.p, (int)(dedup_cnt + 1u), stream));
        S1_CHECK(cudaMemcpyAsync(value_cursor.p, value_offsets.p, dedup_cnt * sizeof(uint32),
                                 cudaMemcpyDeviceToDevice, stream));
        scatter_matched_values_kernel<<<scan_grid, block256, 0, stream>>>(keys_in, data_in, root_bytes, n,
                                                                           hash_value, S.p, D_scan.p, X.p, dedup_cnt,
                                                                           value_cursor.p, matched_values.p,
                                                                           value_cap);
        S1_CHECK(cudaGetLastError());
        emit_found_kernel<<<dcount_grid, block256, 0, stream>>>(X.p, matched_values.p, value_offsets.p, dedup_cnt,
                                                                 shift, root_bytes, q_batch, found, found_size);
        S1_CHECK(cudaGetLastError());
        read_back(found, stage, stage_n, stream);
        return EngineStatus::Ok;
    }
};

/* ---- the backend --------------------------------------------------------------------- */

/* hits read back with the found counter, in the batch's last wait; more take another */
const uint32_t kStageHits = 63;

/* the batch capacity's entries, and its roots' bytes (32- or 64-bit) */
uint64_t lane_entries(const Stage1GpuOptions &o) { return std::max(o.max_entries32, o.max_entries64); }
uint64_t lane_root_bytes(const Stage1GpuOptions &o) { return std::max(o.max_entries32 * 4, o.max_entries64 * 8); }

/* for its scope the thread's timer slack is 1 us (polling waits), and then what it was */
class PollSlack {
  public:
    explicit PollSlack(bool on) : old_(on ? prctl(PR_GET_TIMERSLACK, 0ul, 0ul, 0ul, 0ul) : -1)
    {
        if (old_ > 0)
            prctl(PR_SET_TIMERSLACK, 1000ul, 0ul, 0ul, 0ul);
    }
    ~PollSlack()
    {
        if (old_ > 0)
            prctl(PR_SET_TIMERSLACK, (unsigned long)old_, 0ul, 0ul, 0ul);
    }
    PollSlack(const PollSlack &) = delete;
    PollSlack &operator=(const PollSlack &) = delete;

  private:
    const long old_;
};

/* one lane: a stream, the transform's output and an engine of its own */
struct Lane {
    Engine engine;
    cudaStream_t stream = nullptr;
    DevBuf<uint32_t> p_array;
    DevBuf<unsigned char> root_array;
    DevBuf<SpecialQ> q;
    DevBuf<Found> found;
    uint32_t found_size;
    Found *stage = nullptr; /* pinned: the found array's counter slot and first kStageHits hits */

    explicit Lane(const Stage1GpuOptions &o) : engine(o.caps, o.poll_waits), found_size(o.caps.found)
    {
        try {
            S1_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            p_array.reserve(lane_entries(o));
            root_array.reserve(lane_root_bytes(o));
            found.reserve(found_size);
            S1_CHECK(cudaMallocHost((void **)&stage, (1 + kStageHits) * sizeof(Found)));
        } catch (...) {
            release();
            throw;
        }
    }
    ~Lane() { release(); }
    void release()
    {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (stage) {
            cudaFreeHost(stage);
            stage = nullptr;
        }
    }
    Lane(const Lane &) = delete;
    Lane &operator=(const Lane &) = delete;
};

class GpuBackend : public CollisionBackend {
  public:
    explicit GpuBackend(const Stage1GpuOptions &o) : dev_(o.dev)
    {
        cudaDeviceProp prop;
        S1_CHECK(cudaGetDeviceProperties(&prop, o.dev));
        warp_size_ = (uint32_t)prop.warpSize;
        cudaFuncAttributes fa;
        S1_CHECK(cudaFuncGetAttributes(&fa, k_trans_pp32_r32));
        tpb_[0] = (uint32_t)fa.maxThreadsPerBlock;
        S1_CHECK(cudaFuncGetAttributes(&fa, k_trans_pp32_r64));
        tpb_[1] = (uint32_t)fa.maxThreadsPerBlock;
        S1_CHECK(cudaFuncGetAttributes(&fa, k_trans_pp64_r64));
        tpb_[2] = (uint32_t)fa.maxThreadsPerBlock;

        /* the first lane, as before lanes; more while the free memory holds each one's
           fixed buffers (measured from the first, and at least its transform output, in
           case another process freed memory in between) and its bucket arrays at
           msieve's estimate for the largest batch, leaving a sixteenth of the card. The
           sixteenth is also what a lane can grow into: at the default capacities the
           C194 and C157 goldens grow nothing (a batch's candidates and matches are under
           1/700 of the 2^22 caps). */
        size_t free0 = 0, free1 = 0, total = 0;
        S1_CHECK(cudaMemGetInfo(&free0, &total));
        lanes_.push_back(std::make_unique<Lane>(o));
        S1_CHECK(cudaMemGetInfo(&free1, &total));
        const size_t buckets = Engine::bucket_bytes((uint32)lane_entries(o));
        const size_t fixed = std::max<size_t>(free0 > free1 ? free0 - free1 : 0,
                                              lane_entries(o) * sizeof(uint32_t) + lane_root_bytes(o));
        const size_t per_lane = fixed + buckets;
        size_t avail = free1 > buckets + total / 16 ? free1 - buckets - total / 16 : 0;
        while (lanes_.size() < (o.lanes ? o.lanes : 1) && avail >= per_lane) {
            try {
                lanes_.push_back(std::make_unique<Lane>(o));
            } catch (const std::exception &) {
                cudaGetLastError(); /* an allocation failed: no more lanes */
                break;
            }
            avail -= per_lane;
        }
        lane_mb_ = per_lane >> 20;
    }
    ~GpuBackend() override = default;

    unsigned lanes() const override { return (unsigned)lanes_.size(); }
    size_t lane_mb() const { return lane_mb_; }

    void begin_coefficient(const std::vector<const PGroup *> &groups, bool pp_is_64, uint32_t num_entries) override
    {
        cudaStream_t stream = lanes_[0]->stream;
        pp_is_64_ = pp_is_64;
        num_entries_ = num_entries;
        dev_groups_.resize(groups.size());
        for (size_t i = 0; i < groups.size(); i++) {
            const PGroup &g = *groups[i];
            DevGroup &d = dev_groups_[i];
            d.num_p = (uint32_t)g.p.size();
            d.num_roots = g.num_roots;
            d.p.reserve(d.num_p);
            S1_CHECK(cudaMemcpyAsync(d.p.p, g.p.data(), d.num_p * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            const size_t nr = g.start_roots.size();
            if (pp_is_64) {
                d.roots.reserve(nr * 8);
                S1_CHECK(cudaMemcpyAsync(d.roots.p, g.start_roots.data(), nr * 8, cudaMemcpyHostToDevice, stream));
            } else {
                d.host32.resize(nr);
                for (size_t k = 0; k < nr; k++)
                    d.host32[k] = (uint32_t)g.start_roots[k];
                d.roots.reserve(nr * 4);
                S1_CHECK(cudaMemcpyAsync(d.roots.p, d.host32.data(), nr * 4, cudaMemcpyHostToDevice, stream));
            }
        }
        /* every lane reads them: done before any batch is launched */
        S1_CHECK(cudaStreamSynchronize(stream));
    }

    void run_batch(unsigned lane, const Batch &b, std::vector<Found> &out, BatchStats &st) override
    {
        S1_CHECK(cudaSetDevice(dev_)); /* the lane's thread */
        Lane &L = *lanes_.at(lane);
        const PollSlack slack(L.engine.poll_waits);
        cudaStream_t stream = L.stream;
        const uint32_t root_bytes = batch_root_bytes(pp_is_64_, b.key_bits);
        const uint32_t n = b.num_specialq * num_entries_ * b.num_aprog_vals;
        L.q.reserve(b.num_specialq);
        S1_CHECK(cudaMemcpyAsync(L.q.p, b.q, b.num_specialq * sizeof(SpecialQ), cudaMemcpyHostToDevice, stream));
        /* the transform fills plane 0 when there is one offset per progression; the
           other planes skip zero-product slots, so they start cleared */
        if (b.num_aprog_vals > 1)
            S1_CHECK(cudaMemsetAsync(L.root_array.p, 0, (size_t)n * root_bytes, stream));

        uint32_t j = 0;
        for (DevGroup &g : dev_groups_) {
            const int variant = pp_is_64_ ? 2 : root_bytes == 8 ? 1 : 0;
            /* blocks with about equal arithmetic: a modular multiply per root and a
               modular inverse (3 multiplies) per (p, q) pair */
            uint32_t total_blocks = (3 * g.num_p * b.num_q + g.num_p * g.num_roots * b.num_specialq) / 50000;
            if (total_blocks > 1000)
                total_blocks = 1000;
            if (total_blocks < 1)
                total_blocks = 1;
            uint32_t size_x = tpb_[variant] < 256 ? tpb_[variant] : 256;
            uint32_t blocks_x, blocks_y, size_y;
            for (;;) {
                blocks_x = (g.num_p + size_x - 1) / size_x;
                blocks_y = (total_blocks + blocks_x - 1) / blocks_x;
                size_y = (b.num_specialq + blocks_y - 1) / blocks_y;
                if (size_x == 128 || blocks_x * size_x - g.num_p <= size_x / 3)
                    break;
                size_x -= warp_size_;
            }
            const dim3 grid(blocks_x, blocks_y), block(size_x);
            uint32_t *p_out = L.p_array.p + j;
            if (variant == 2)
                k_trans_pp64_r64<<<grid, block, 0, stream>>>(g.p.p, g.num_p, (const uint64_t *)g.roots.p, g.num_roots,
                                                             p_out, (int64_t *)L.root_array.p + j, L.q.p,
                                                             b.num_specialq, size_y, num_entries_, b.shift,
                                                             b.num_aprog_vals);
            else if (variant == 1)
                k_trans_pp32_r64<<<grid, block, 0, stream>>>(g.p.p, g.num_p, (const uint32_t *)g.roots.p, g.num_roots,
                                                             p_out, (uint64_t *)L.root_array.p + j, L.q.p,
                                                             b.num_specialq, size_y, num_entries_, b.shift,
                                                             b.num_aprog_vals);
            else
                k_trans_pp32_r32<<<grid, block, 0, stream>>>(g.p.p, g.num_p, (const uint32_t *)g.roots.p, g.num_roots,
                                                             p_out, (uint32_t *)L.root_array.p + j, L.q.p,
                                                             b.num_specialq, size_y, num_entries_, b.shift,
                                                             b.num_aprog_vals);
            S1_CHECK(cudaGetLastError());
            j += g.num_p * g.num_roots;
        }

        Engine &engine = L.engine;
        S1_CHECK(cudaEventRecord(engine.ev_start, stream));
        for (;;) {
            S1_CHECK(cudaMemsetAsync(L.found.p, 0, sizeof(Found), stream));
            BatchStats pass;
            const uint32_t stage_n = std::min(kStageHits, L.found_size - 1);
            const EngineStatus s = engine.run(L.root_array.p, L.p_array.p, n, b.key_bits, root_bytes, b.shift, L.q.p,
                                              L.found.p, L.found_size, L.stage, stage_n, stream, pass);
            st.bucket_grows += pass.bucket_grows;
            st.candidate_grows += pass.candidate_grows;
            st.value_grows += pass.value_grows;
            st.hash_caps = pass.hash_caps;
            st.arena_fallbacks = pass.arena_fallbacks;
            st.candidates = pass.candidates;
            st.dedup = pass.dedup;
            st.matched = pass.matched;
            st.bucket_max = pass.bucket_max;
            if (s != EngineStatus::Ok)
                continue;
            const uint32_t count = L.stage[0].p1;
            if (count > L.found_size - 1) {
                /* the counter kept counting: redo the batch with room for all */
                L.found_size = count + 1 + count / 4;
                L.found.reserve(L.found_size);
                st.found_grows++;
                continue;
            }
            float ms = 0;
            S1_CHECK(cudaEventElapsedTime(&ms, engine.ev_start, engine.ev_end));
            st.engine_ms = ms;
            if (count) {
                const size_t at = out.size();
                const uint32_t staged = std::min(count, stage_n);
                out.insert(out.end(), L.stage + 1, L.stage + 1 + staged);
                if (count > staged) {
                    out.resize(at + count);
                    S1_CHECK(cudaMemcpyAsync(out.data() + at + staged, L.found.p + 1 + staged,
                                             (count - staged) * sizeof(Found), cudaMemcpyDeviceToHost, stream));
                    engine.wait(stream);
                }
            }
            return;
        }
    }

    const char *name() const override { return "gpu"; }

  private:
    struct DevGroup {
        uint32_t num_p = 0, num_roots = 0;
        DevBuf<uint32_t> p;
        DevBuf<unsigned char> roots;
        std::vector<uint32_t> host32;
    };
    const int dev_;
    uint32_t warp_size_ = 32, tpb_[3] = {256, 256, 256};
    bool pp_is_64_ = false;
    uint32_t num_entries_ = 0;
    std::vector<DevGroup> dev_groups_; /* the coefficient's progressions, read by every lane */
    std::vector<std::unique_ptr<Lane>> lanes_;
    size_t lane_mb_ = 0;
};

} // namespace

Stage1GpuOpen open_stage1_gpu(const Stage1GpuOptions &o)
{
    Stage1GpuOpen r;
    int count = 0;
    if (const cudaError_t e = cudaGetDeviceCount(&count); e != cudaSuccess || count == 0) {
        r.why = e != cudaSuccess ? std::string("cudaGetDeviceCount: ") + cudaGetErrorString(e) : "no CUDA device";
        return r;
    }
    if (o.dev < 0 || o.dev >= count) {
        r.why = "no device " + std::to_string(o.dev);
        return r;
    }
    if (const cudaError_t e = cudaSetDevice(o.dev); e != cudaSuccess) {
        r.why = std::string("cudaSetDevice: ") + cudaGetErrorString(e);
        return r;
    }
    /* blocking sync, as msieve's context: the host thread sleeps while the GPU works
       (stage 1's host thread is its bottleneck under CPU contention). The flags are
       the current device's, so this comes after cudaSetDevice; since CUDA 12 they apply
       to a context that already exists too. */
    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    cudaGetLastError();
    unsigned flags = 0;
    const bool blocking = cudaGetDeviceFlags(&flags) == cudaSuccess &&
                          (flags & cudaDeviceScheduleMask) == cudaDeviceScheduleBlockingSync;
    cudaGetLastError();
    cudaDeviceProp prop;
    if (const cudaError_t e = cudaGetDeviceProperties(&prop, o.dev); e != cudaSuccess) {
        r.why = std::string("cudaGetDeviceProperties: ") + cudaGetErrorString(e);
        return r;
    }
    char buf[512];
    snprintf(buf, sizeof buf, "%s, sm_%d%d, %.1f GiB%s", prop.name, prop.major, prop.minor,
             prop.totalGlobalMem / 1073741824.0, blocking ? "" : " (not blocking sync: the host spins while it waits)");
    r.device = buf;
    if (prop.major < 7) {
        r.why = "the collision engine needs compute capability 7.0 or newer";
        return r;
    }
    try {
        auto b = std::make_unique<GpuBackend>(o);
        r.lanes = b->lanes();
        r.lane_mb = b->lane_mb();
        r.backend = std::move(b);
    } catch (const std::exception &e) {
        r.why = e.what();
        r.backend.reset();
    }
    return r;
}

}} // namespace ps::s1

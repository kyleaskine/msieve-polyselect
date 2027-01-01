/* Stage 1 on the GPU: msieve's transform kernels (stage1_core.cu, as src/stage1/trans.h)
 * and a collision engine, with the capacity handling described in stage1_gpu.h. Through
 * its filter the engine is msieve-s's Gerbicz engine (cub/collision_engine.cu, written
 * for msieve-s by its owner), less its debug output, its sort-path remnants and its
 * statistics histogram. After the filter it is this project's packed slots (below): from
 * there on no kernel corresponds to the reference's.
 *
 * Since 2026-12-22 the selection pass is by default the cooperative Bloom filter in
 * src/stage1/filter_bloom.cu, not the bucket scatter and per-bucket hash here; those
 * remain as --packed-filter and as the fallback where a cooperative launch is impossible.
 * Both feed the same sort and emit_collisions_kernel. An entry's index decodes to its
 * special-q and p in four places now, not three: entry_q_p here, begin_coefficient's
 * table, run_batch's per-group base, and record_tid in filter_bloom.cu, which is the one
 * on the default path. A change to trans.h's layout must change all four. */
#include "stage1/stage1_gpu.h"
#include "stage1/filter_bloom.h"
#include "stage1/trans_short.h"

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

/* without the entries' values (so with no p_out and no shift): the engine takes the
   special-q index and p from an entry's position. kWide: the batch has high words
   (q_hi), for special-q above 2^32; otherwise q_hi is null and the kernel is msieve's. */
template <bool kWide>
__global__ void k_trans_pp32_r32(const uint32_t *p_array, uint32_t num_p, const uint32_t *start_roots,
                                 uint32_t num_roots, uint32_t *roots_out, const SpecialQ *q_batch,
                                 const SpecialQHi *q_hi, uint32_t num_specialq, uint32_t specialq_block,
                                 uint32_t num_entries, uint32_t num_aprog_vals, bool quarter_offset)
{
    trans_pp32_r32<false, kWide>(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y, p_array, num_p, start_roots,
                                 num_roots, nullptr, roots_out, q_batch, q_hi, num_specialq, specialq_block,
                                 num_entries, 0, num_aprog_vals, quarter_offset);
}

template <bool kWide>
__global__ void k_trans_pp32_r64(const uint32_t *p_array, uint32_t num_p, const uint32_t *start_roots,
                                 uint32_t num_roots, uint64_t *roots_out, const SpecialQ *q_batch,
                                 const SpecialQHi *q_hi, uint32_t num_specialq, uint32_t specialq_block,
                                 uint32_t num_entries, uint32_t num_aprog_vals, bool quarter_offset)
{
    trans_pp32_r64<false, kWide>(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y, p_array, num_p, start_roots,
                                 num_roots, nullptr, roots_out, q_batch, q_hi, num_specialq, specialq_block,
                                 num_entries, 0, num_aprog_vals, quarter_offset);
}

/* kOnePlane: the batch has one offset plane a progression, which is every batch whose
   special-q filled it (search.cpp's num_aprog_vals). Dropping the multi-plane loop halves
   the registers, so this is the instance the hot path wants; the kOnePlane = false one
   runs the tail batches and small jobs. */
template <bool kWide, bool kOnePlane, unsigned kNR>
__global__ void k_trans_pp64_r64(const uint32_t *p_array, uint32_t num_p, PpInfo pp_info, const uint64_t *start_roots,
                                 uint32_t num_roots, int64_t *roots_out, const SpecialQ *q_batch,
                                 const SpecialQHi *q_hi, uint32_t num_specialq, uint32_t specialq_block,
                                 uint32_t num_entries, uint32_t num_aprog_vals, bool quarter_offset)
{
    trans_pp64_r64<false, kWide, kOnePlane, kNR>(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y, p_array, num_p,
                                                 pp_info, start_roots, num_roots, nullptr, roots_out, q_batch, q_hi,
                                                 num_specialq, specialq_block, num_entries, 0, num_aprog_vals,
                                                 quarter_offset);
}

/* kNR is 5 only when the progression group has exactly five roots a p (the dispatch
   below and `s1_hoist_starts`'s contract); every other group takes the kNR = 0 instance. */
constexpr unsigned kHoistedRoots = 5;

template <bool OnePlane, unsigned NR>
inline auto pp64_kernel_w(bool wide)
{
    return wide ? k_trans_pp64_r64<true, OnePlane, NR> : k_trans_pp64_r64<false, OnePlane, NR>;
}

/* The hoist only with one plane: with several, the two together reach 128 registers and
   a third of the occupancy, and a multi-plane batch is the cold path anyway (one arises
   only when a batch's special-q could not fill it). */
inline auto pp64_kernel(bool wide, bool one_plane, uint32_t num_roots = 0)
{
    if (!one_plane)
        return pp64_kernel_w<false, 0>(wide);
    return num_roots == kHoistedRoots ? pp64_kernel_w<true, kHoistedRoots>(wide) : pp64_kernel_w<true, 0>(wide);
}

/* kWide as for the general kernels: the batch has high words (q_hi) for special-q above
   2^32. A batch with every q below 2^32 takes the Wide = false instance, which ignores
   q_hi; the batch shapes a short transform fits are as common there
   (measurements/20261209_stage1_short_transform/, the 1e8 and 1e9 C217 windows). */
template <unsigned Groups, bool Wide, bool OnePlane, unsigned NR>
__global__ void k_trans_pp64_short(const uint32_t *p_array, uint32_t num_p, PpInfo pp_info,
                                   const uint64_t *start_roots,
                                   uint32_t num_roots, int64_t *roots_out, const SpecialQ *q_batch,
                                   const SpecialQHi *q_hi, ShortQGroups groups, uint32_t num_specialq,
                                   uint32_t specialq_block, uint32_t num_entries, uint32_t num_aprog_vals,
                                   bool quarter_offset)
{
    trans_pp64_r64_short<Groups, Wide, OnePlane, NR>(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y, p_array,
                                                     num_p, pp_info, start_roots, num_roots, roots_out, q_batch, q_hi,
                                                     groups, num_specialq, specialq_block, num_entries,
                                                     num_aprog_vals, quarter_offset);
}

template <bool Wide, bool OnePlane, unsigned NR>
inline auto short_q_kernel_g(uint32_t groups)
{
    return groups == 1 ? k_trans_pp64_short<1, Wide, OnePlane, NR> :
           groups == 2 ? k_trans_pp64_short<2, Wide, OnePlane, NR> : k_trans_pp64_short<3, Wide, OnePlane, NR>;
}

template <bool OnePlane, unsigned NR>
inline auto short_q_kernel_w(uint32_t groups, bool wide)
{
    return wide ? short_q_kernel_g<true, OnePlane, NR>(groups) : short_q_kernel_g<false, OnePlane, NR>(groups);
}

inline auto short_q_kernel(uint32_t groups, bool wide, bool one_plane, uint32_t num_roots = 0)
{
    if (!one_plane)
        return short_q_kernel_w<false, 0>(groups, wide);
    return num_roots == kHoistedRoots ? short_q_kernel_w<true, kHoistedRoots>(groups, wide)
                                      : short_q_kernel_w<true, 0>(groups, wide);
}

/* ---- the collision engine -------------------------------------------------------------- */

/* msieve-s's Gerbicz engine (cub/collision_engine.cu) through its filter; after the filter,
   this project's packed slots (STANDALONE_PLAN.md, M9; measurements/20261115_option_b/).
   A batch's entries go into 2^14 buckets, and per bucket the filter keeps only those that
   share their hashes with another. In msieve-s a slot held the key: the surviving keys
   were deduplicated, hashed again, and matched against a rescan of all n entries to find
   their values. Here the bucket is the top 14 bits of h = key * kBucketHashMix mod
   2^key_bits, a bijection on key_bits-bit keys, so a slot needn't hold them. It holds h's
   low hash_bits bits, which the filter hashes, and the entry's index above them. The
   survivors, sorted by (bucket, those bits), give their entries directly: the special-q
   index and p from the entry's position (trans.h), the key from the root array.
   hash_bits is key_bits - 14, or less when the index needs the room; then two keys can
   share a bucket and those bits, so the emit compares the keys themselves. */
const uint32 kLog2NumBuckets = 14;
const uint32 kNumBuckets = 1u << kLog2NumBuckets;
const uint64 kBucketHashMix = 0x9E3779B97F4A7C15ULL;
const int kMaxFilterIters = 20;
const uint32 kBlockThreads = 128;

/* h: the bucket and the hash bits (key_bits <= 64) */
__device__ inline uint64 key_hash(uint64 k, uint32 key_bits)
{
    const uint64 mask = key_bits >= 64u ? ~0ull : (1ull << key_bits) - 1ull;
    return ((k & mask) * kBucketHashMix) & mask;
}

__device__ inline uint64 load_key(const void *roots, uint32 root_bytes, uint32 tid)
{
    if (root_bytes == sizeof(uint32))
        return ((const uint32 *)roots)[tid];
    return ((const uint64 *)roots)[tid];
}

__device__ inline uint32 compute_ilog2(uint32 cnt, uint32 hash_bits)
{
    if (cnt == 0)
        return 5;
    const uint32 lg = 31u - __clz(cnt);
    uint32 il = max(5u, lg + 5u);
    if (il > hash_bits)
        il = hash_bits;
    return il;
}

__device__ inline uint32 compute_capped_ilog2(uint32 cnt, uint32 hash_bits, uint32 max_tsize_words)
{
    uint32 il = compute_ilog2(cnt, hash_bits);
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
                                    const SpecialQ *q_batch, const SpecialQHi *q_hi, uint32 qa)
{
    /* the counter keeps counting past the array, so the host sees how much was needed */
    const uint32 index = atomicAdd(&found_array[0].p1, 1);
    if (index < found_array_size - 1) {
        Found *f = found_array + index + 1;
        f->p1 = p1;
        f->p2 = p2;
        f->q = q_batch[qa].p;
        f->qroot = q_batch[qa].root_lo;
        f->qroot_hi = q_hi ? q_hi[qa].root_hi : 0;
        f->offset = root;
    }
}

/* __match_any_sync, which scatter_roots_kernel below uses to aggregate a warp's writes into
 * one atomic a bucket, is sm_70 and up: it is the only thing in this project that needs more
 * than sm_50, and without this helper the whole program inherits its floor (every other .cu
 * file compiles at sm_50). Below sm_70 the same mask comes from a ballot loop -- take the
 * lowest still-unmatched lane's value, ballot for equality, let that group record its mask
 * and retire -- which ends in at most 32 passes because each retires at least one distinct
 * value. `todo` is warp-uniform (it starts uniform and is only ever cleared by a
 * __ballot_sync result), so every participating lane runs the same number of iterations and
 * the collectives inside are executed by the whole group, which is what makes them legal.
 *
 * The participating set is __activemask(), not a literal 0xFFFFFFFF: scatter_roots_kernel
 * returns early twice before reaching here, so lanes have already retired, and naming a
 * thread that is not participating is undefined. The sm_70+ branch keeps the reference's
 * literal mask, so the shipped path on every card this has ever run on is byte for byte what
 * it was; pre-Volta has no independent thread scheduling and reconverges anyway.
 *
 * Define PS_MATCH_EMUL to take the emulated path on any architecture. That is how the
 * emulation is tested on hardware we actually have -- otherwise it would only ever run on
 * cards too old to check it against, which is the sort of untested fallback this project
 * does not allow. It changes NVCCFLAGS and so the build identity, so a run directory will
 * not silently resume across it. */
__device__ __forceinline__ uint32 s1_match_any(uint32 value)
{
#if defined(PS_MATCH_EMUL) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)
    const uint32 active = __activemask();
    uint32 result = 0, todo = active;
    while (todo) {
        const uint32 leader = __ffs(todo) - 1u;
        const uint32 lv = __shfl_sync(active, value, leader);
        const uint32 same = __ballot_sync(active, value == lv) & active;
        if (value == lv)
            result = same;
        todo &= ~same;
    }
    return result;
#else
    return __match_any_sync(0xFFFFFFFFu, value);
#endif
}

__global__ void scatter_roots_kernel(const void *__restrict__ roots, uint32 root_bytes, uint32 N, uint32 max_per_bucket,
                                     uint32 key_bits, uint32 hash_bits, uint32 *__restrict__ bucket_count,
                                     uint32 *__restrict__ overflow_flag, uint64 *__restrict__ bucket_storage)
{
    const uint32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N)
        return;
    const uint64 k = load_key(roots, root_bytes, tid);
    if (k == 0)
        return;
    const uint64 h = key_hash(k, key_bits);
    const uint32 bucket = (uint32)(h >> (key_bits - kLog2NumBuckets));
    /* warp-aggregated slots; the threads that returned above have exited, which the
       full-mask intrinsics allow (the reference's form) */
    const uint32 lane = threadIdx.x & 31u;
    const uint32 mask = s1_match_any(bucket);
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
    const uint64 hash = h & ((1ull << hash_bits) - 1ull);
    bucket_storage[(size_t)bucket * max_per_bucket + slot] = hash | ((uint64)tid << hash_bits);
}

extern __shared__ uint32 s_hash[];

/* Per bucket, keep only the slots whose hash bits share a hash with another slot's, under
   a new hash each round, until the survivors stop shrinking: equal keys have equal hash
   bits, so they always survive together and no collision is lost. The hashes are windows
   of the hash bits, never of the index above them. Each survivor goes out as its group
   key (bucket << hash_bits | its hash bits) and its entry's index. */
__global__ void filter_per_bucket_kernel(const uint32 *__restrict__ bucket_count_in, uint32 max_per_bucket,
                                         uint64 *__restrict__ arr_a, uint64 *__restrict__ arr_b,
                                         uint64 *__restrict__ candidate_keys, uint32 *__restrict__ candidate_tids,
                                         uint32 *__restrict__ candidate_cnt, uint32 *__restrict__ candidate_overflow,
                                         uint32 candidate_cap, uint32 hash_bits, uint32 max_tsize_words)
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

    uint32 ilog2 = compute_capped_ilog2(cnt, hash_bits, max_tsize_words);
    uint32 tsize = 1u << (ilog2 - 5u);
    uint32 hash_value2 = (ilog2 >= 32u) ? 0xFFFFFFFFu : ((1u << ilog2) - 1u);
    uint32 my_shift2 = 0;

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
        ilog2 = compute_capped_ilog2(cnt, hash_bits, max_tsize_words);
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
        if (my_shift2 + ilog2 > hash_bits)
            my_shift2 = 0;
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
    const uint64 hash_mask = (1ull << hash_bits) - 1ull;
    for (uint32 j = threadIdx.x; j < cnt; j += kBlockThreads) {
        const uint64 item = arr_in[j];
        candidate_keys[base + j] = ((uint64)bucket << hash_bits) | (item & hash_mask);
        candidate_tids[base + j] = (uint32)(item >> hash_bits);
    }
}

/* entry t's special-q index and p, from its position (trans.h): plane entries per offset
   plane, num_entries per special-q, and p_of_e[e] the p of a special-q's e-th entry */
__device__ inline void entry_q_p(uint32 t, uint32 num_entries, uint32 plane, const uint32 *__restrict__ p_of_e,
                                 uint32 &q, uint32 &p)
{
    const uint32 r = t % plane;
    q = r / num_entries;
    p = p_of_e[r - q * num_entries];
}

/* The survivors, sorted by group key: each run of equal group keys holds the entries of
   one key or more (more only when hash_bits was cut, or for unequal keys that share every
   hash bit), and each pair of entries with equal keys, the same special-q and coprime p
   is a collision, as in msieve's emit (whose p1, p2 came in the match arena's order; here
   p1 < p2). One thread per run. It also counts, for msieve's statistics, the keys with
   two entries or more (dedup) and their entries (matched). */
__global__ void emit_collisions_kernel(const uint64 *__restrict__ keys, const uint32 *__restrict__ tids, uint32 cnt,
                                       const void *__restrict__ roots, uint32 root_bytes, uint32 num_entries,
                                       uint32 plane, const uint32 *__restrict__ p_of_e,
                                       const SpecialQ *__restrict__ q_batch,
                                       const SpecialQHi *__restrict__ q_hi, Found *__restrict__ found_array,
                                       uint32 found_size, uint32 *__restrict__ dedup_cnt,
                                       uint32 *__restrict__ match_total)
{
    const uint32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt)
        return;
    const uint64 g = keys[i];
    if (i > 0 && keys[i - 1] == g)
        return;
    uint32 end = i + 1;
    while (end < cnt && keys[end] == g)
        end++;
    for (uint32 a = i; a + 1 < end; a++) {
        const uint32 ta = tids[a];
        const uint64 ka = load_key(roots, root_bytes, ta);
        uint32 qa, pa;
        entry_q_p(ta, num_entries, plane, p_of_e, qa, pa);
        bool first = true; /* a is its key's first entry in the run */
        for (uint32 b = i; b < a && first; b++)
            first = load_key(roots, root_bytes, tids[b]) != ka;
        uint32 same = 1;
        for (uint32 b = a + 1; b < end; b++) {
            const uint32 tb = tids[b];
            if (load_key(roots, root_bytes, tb) != ka)
                continue;
            same++;
            uint32 qb, pb;
            entry_q_p(tb, num_entries, plane, p_of_e, qb, pb);
            if (qa == qb && gcd32_generic(pa, pb) == 1u)
                store_hit_collision(found_array, found_size, min(pa, pb), max(pa, pb), key_root(ka, root_bytes),
                                    q_batch, q_hi, qa);
        }
        if (first && same > 1u) {
            atomicAdd(dedup_cnt, 1u);
            atomicAdd(match_total, same);
        }
    }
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
enum class EngineStatus { Ok, NeedCandidates };

struct Engine {
    EngineCaps caps;
    int max_optin_smem = 0;
    uint32 max_n = 0, max_per_bucket = 0;
    uint32 cand_cap = 0;

    DevBuf<uint32> bucket_count, flags; /* flags: bucket overflow, candidate count, candidate overflow, dedup
                                           count, match total */
    DevBuf<uint64> arr_a, arr_b, candidate_keys, sorted_keys;
    DevBuf<uint32> candidate_tids, sorted_tids, max_bucket;
    DevBuf<unsigned char> cub_max, cub_sort;
    size_t cub_max_bytes = 0, cub_sort_bytes = 0;
    uint32 *h = nullptr; /* pinned: [0] max bucket, [1..5] the flags */
    cudaEvent_t ev_start = nullptr, ev_end = nullptr;
    bool poll_waits = true; /* Stage1GpuOptions::poll_waits */

    /* The cooperative selection pass. seen/dup are its two tables; bloom_tids and
       bloom_surv_h take pass 1's survivors, and pass 2 writes into candidate_keys and
       candidate_tids, which is what the sort and emit below already read -- so only the
       selection changes and the whole tail is shared.

       Both pass-1 buffers are sized to the batch's entry count, not to a measured peak
       (on C217 the peak batch produced about 1.0M survivors from its ~34.7M entries: the
       window's 9.78 G over 282 batches). A batch cannot produce more survivors than it
       has entries, so at that size overflow is impossible by construction and needs no
       detect-and-replay path, which is what "no silent drops" asks for. The cost is
       12 bytes an entry a lane, so about 400 MiB at that batch size -- still 0.69x the
       packed path's arrays, as the per-lane estimate below works out. */
    DevBuf<uint32> bloom_seen, bloom_dup, bloom_tids, bloom_count;
    DevBuf<uint64> bloom_surv_h;
    bool use_bloom = true;  /* Stage1GpuOptions::bloom_filter, and the device can do it */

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

    enum { F_BUCKET_OVERFLOW, F_CAND_CNT, F_CAND_OVERFLOW, F_DEDUP_CNT, F_MATCH_TOTAL, F_NUM };

    Engine(const EngineCaps &c, bool poll, bool bloom)
        : caps(c), cand_cap(c.candidates), poll_waits(poll),
          /* a device that cannot hold the cooperative grid keeps the packed path */
          use_bloom(bloom && bloom_filter_blocks() != 0)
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
        bucket_count.reserve(kNumBuckets);
        cub::DeviceReduce::Max(nullptr, cub_max_bytes, bucket_count.p, max_bucket.p, (int)kNumBuckets);
        cub_max.reserve(cub_max_bytes);
    }

    void alloc_candidates()
    {
        candidate_keys.reserve(cand_cap);
        sorted_keys.reserve(cand_cap);
        candidate_tids.reserve(cand_cap);
        sorted_tids.reserve(cand_cap);
        size_t bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, bytes, candidate_keys.p, sorted_keys.p, candidate_tids.p,
                                        sorted_tids.p, (int)cand_cap);
        cub_sort.reserve(bytes);
        cub_sort_bytes = bytes;
    }

    /* msieve's first per-bucket capacity for n entries: the mean and six sigma */
    static uint32 bucket_estimate(uint32 n)
    {
        const uint32 mean_per_bucket = (n + kNumBuckets - 1u) / kNumBuckets;
        const uint32 sigma = (uint32)sqrt((double)mean_per_bucket + 1.0);
        return mean_per_bucket + 6u * sigma + 32u;
    }
    /* the bucket arrays' bytes for n entries at that capacity */
    static size_t bucket_bytes(uint32 n) { return 2 * (size_t)kNumBuckets * bucket_estimate(n) * sizeof(uint64); }

    /* what the cooperative filter allocates instead: its two tables, and pass 1's
       survivor index and hash sized to the batch (see the note on bloom_tids) */
    static size_t bloom_bytes(uint32 n)
    {
        return (bloom_filter_seen_words() + bloom_filter_dup_words()) * sizeof(uint32) +
               (size_t)n * (sizeof(uint32) + sizeof(uint64));
    }

    void ensure_buckets(uint32 n, uint32 min_per_bucket)
    {
        if (n <= max_n && min_per_bucket <= max_per_bucket)
            return;
        max_n = n > max_n ? n : max_n;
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

    /* One pass over the batch's n entries: keys_in holds their 32- or 64-bit roots in the
       transform's layout (trans.h: plane entries per offset plane, num_entries per
       special-q), and p_of_e the p of each of a special-q's num_entries entries. Hits go
       to found (found_size slots, counter included, which the caller cleared). On Ok,
       read_back has run: stage[0].p1 is the hit count and stage[1..] the first
       min(count, stage_n) hits, and ev_end is complete. Three waits: the bucket maximum,
       the candidate count, the end. */
    /* The cooperative selection pass in place of the bucket scatter and the per-bucket
       hash. Everything after selection is the packed path's: pass 2 writes its survivors
       straight into candidate_keys and candidate_tids, so the sort and
       emit_collisions_kernel below run unchanged, and the emit still rejects a false pair
       by exact key -- which is why a filter that returns a superset is safe.

       Not reported here: bucket_max, hash_caps and hash_cuts have no counterpart, since
       there are no buckets and no per-slot hash budget. candidates, dedup and matched
       come from the shared tail exactly as before.

       Two waits: the candidate count, then the end. */
    EngineStatus run_bloom(const void *keys_in, uint32 n, uint32 key_bits, uint32 root_bytes,
                           uint32 num_entries, uint32 plane, const uint32 *p_of_e,
                           const SpecialQ *q_batch, const SpecialQHi *q_hi, Found *found,
                           uint32 found_size, Found *stage, uint32 stage_n, cudaStream_t stream,
                           BatchStats &st)
    {
        bloom_seen.reserve(bloom_filter_seen_words());
        bloom_dup.reserve(bloom_filter_dup_words());
        bloom_tids.reserve(n);
        bloom_surv_h.reserve(n);
        bloom_count.reserve(1);
        uint32 *fl = flags.p;

        for (;;) {
            S1_CHECK(cudaMemsetAsync(fl, 0, F_NUM * sizeof(uint32), stream));
            BloomFilterInput in;
            in.keys = keys_in;
            in.key_bytes = root_bytes;
            in.entries = num_entries;
            in.plane = plane;
            in.size = n;
            /* the same arithmetic bloom_filter_launch does, so the log reports the geometry
               the filter actually ran on; both helpers are public for exactly this */
            {
                const uint32 nrec = plane ? (uint32)(plane / num_entries) : 0;
                const uint32 rsz = nrec ? (uint32)(n / nrec) : 0;
                if (rsz > st.filter_record_size) {
                    st.filter_record_size = rsz;
                    st.filter_slice_bits = bloom_filter_slice_bits(rsz);
                    st.filter_chunk_records = bloom_filter_chunk_records(rsz, nrec);
                }
            }
            BloomFilterBuffers buf;
            buf.seen = bloom_seen.p;
            buf.dup = bloom_dup.p;
            buf.tids = bloom_tids.p;
            buf.surv_h = bloom_surv_h.p;
            buf.count = bloom_count.p;         /* pass 1's survivors */
            buf.tids2 = candidate_tids.p;
            buf.groups2 = candidate_keys.p;
            buf.count2 = fl + F_CAND_CNT;
            buf.capacity2 = cand_cap;
            buf.overflow2 = fl + F_CAND_OVERFLOW;
            /* A refused cooperative launch falls back rather than killing the run.
               bloom_filter_blocks() already rules out a device that cannot do it at all, so
               this is the case that query did not foresee -- a driver or virtualisation
               layer that refuses at launch. Nothing of the filter has run, so the packed
               path starts from the same keys; the memsets above only zeroed counters it
               zeroes again. use_bloom stays false for the rest of the lane's life, and
               each Engine is its own lane's, so no other thread reads this write.

               These three errors mean the launch itself was refused and nothing ran.
               cudaErrorLaunchFailure is deliberately not among them: it is sticky, so the
               context is already finished and the packed path could not run either --
               catching it would turn a device fault into an engine switch that then dies
               downstream reporting the same error from somewhere misleading. */
            const cudaError_t launched = bloom_filter_launch(in, buf, stream);
            if (launched == cudaErrorCooperativeLaunchTooLarge || launched == cudaErrorNotSupported ||
                launched == cudaErrorInvalidDeviceFunction) {
                cudaGetLastError();   /* clear it, or the next S1_CHECK reports this one */
                use_bloom = false;
                st.filter_fallbacks++;
                /* give the filter's buffers back: move-assigning an empty DevBuf swaps the
                   pointers, and the temporary's destructor frees the old one. The packed
                   path is about to want the bucket arrays this was holding memory from. */
                bloom_seen = DevBuf<uint32>{};
                bloom_dup = DevBuf<uint32>{};
                bloom_tids = DevBuf<uint32>{};
                bloom_count = DevBuf<uint32>{};
                bloom_surv_h = DevBuf<uint64>{};
                return run(keys_in, n, key_bits, root_bytes, num_entries, plane, p_of_e, q_batch,
                           q_hi, found, found_size, stage, stage_n, stream, st);
            }
            S1_CHECK(launched);

            S1_CHECK(cudaMemcpyAsync(h + 1, fl, F_NUM * sizeof(uint32), cudaMemcpyDeviceToHost, stream));
            wait(stream);
            const uint32 cand_cnt = h[1 + F_CAND_CNT];
            st.candidates = cand_cnt;
            if (h[1 + F_CAND_OVERFLOW] || cand_cnt > cand_cap) {
                cand_cap = cand_cnt + cand_cnt / 4 + 1024;
                alloc_candidates();
                st.candidate_grows++;
                /* retried here rather than returned: run_batch's retry would redo the
                   flags round trip for nothing, since the keys have not changed and the
                   grown candidate arrays are all this needs */
                continue;
            }
            if (cand_cnt == 0) {
                read_back(found, stage, stage_n, stream);
                return EngineStatus::Ok;
            }

            S1_CHECK(cub::DeviceRadixSort::SortPairs(cub_sort.p, cub_sort_bytes, candidate_keys.p,
                                                     sorted_keys.p, candidate_tids.p, sorted_tids.p,
                                                     (int)cand_cnt, 0, 64, stream));
            emit_collisions_kernel<<<(cand_cnt + 255u) / 256u, dim3(256), 0, stream>>>(
                sorted_keys.p, sorted_tids.p, cand_cnt, keys_in, root_bytes, num_entries, plane,
                p_of_e, q_batch, q_hi, found, found_size, fl + F_DEDUP_CNT, fl + F_MATCH_TOTAL);
            S1_CHECK(cudaGetLastError());
            read_back(found, stage, stage_n, stream);
            st.dedup = h[1 + F_DEDUP_CNT];
            st.matched = h[1 + F_MATCH_TOTAL];
            return EngineStatus::Ok;
        }
    }

    EngineStatus run(const void *keys_in, uint32 n, uint32 key_bits, uint32 root_bytes, uint32 num_entries,
                     uint32 plane, const uint32 *p_of_e, const SpecialQ *q_batch, const SpecialQHi *q_hi,
                     Found *found, uint32 found_size,
                     Found *stage, uint32 stage_n, cudaStream_t stream, BatchStats &st)
    {
        const dim3 block256(256);
        const dim3 scatter_grid((n + 255u) / 256u);
        uint32 *fl = flags.p;

        if (use_bloom)
            return run_bloom(keys_in, n, key_bits, root_bytes, num_entries, plane, p_of_e,
                             q_batch, q_hi, found, found_size, stage, stage_n, stream, st);

        /* the slot: h's low hash_bits bits, then the entry's index (keys are 64 bits at
           most, whatever key_bits says) */
        if (key_bits > 64u)
            key_bits = 64u;
        const uint32 tid_bits = n > 1u ? 32u - (uint32)__builtin_clz(n - 1u) : 1u;
        uint32 hash_bits = key_bits - kLog2NumBuckets;
        uint32 hash_room = 64u - tid_bits;
        if (caps.hash_bits_max && caps.hash_bits_max < hash_room)
            hash_room = caps.hash_bits_max;
        if (hash_bits > hash_room) {
            /* the filter has fewer bits, so more survivors; the emit compares keys */
            hash_bits = hash_room;
            st.hash_cuts++;
        }

        ensure_buckets(n, 0);
        for (;;) {
            S1_CHECK(cudaMemsetAsync(bucket_count.p, 0, kNumBuckets * sizeof(uint32), stream));
            S1_CHECK(cudaMemsetAsync(fl, 0, F_NUM * sizeof(uint32), stream));
            scatter_roots_kernel<<<scatter_grid, block256, 0, stream>>>(keys_in, root_bytes, n, max_per_bucket,
                                                                         key_bits, hash_bits, bucket_count.p,
                                                                         fl + F_BUCKET_OVERFLOW, arr_a.p);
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
            ensure_buckets(n, observed + observed / 4u + 64u);
        }
        st.bucket_max = h[0];

        uint32 max_bucket_for_hash = h[0] ? h[0] : 1;
        uint32 ilog2 = (31u - __builtin_clz(max_bucket_for_hash)) + 5u;
        if (ilog2 > hash_bits)
            ilog2 = hash_bits;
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
            bucket_count.p, max_per_bucket, arr_a.p, arr_b.p, candidate_keys.p, candidate_tids.p, fl + F_CAND_CNT,
            fl + F_CAND_OVERFLOW, cand_cap, hash_bits, max_tsize_words);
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

        /* stable, so a run's entries keep the filter's order; the emit's results don't
           depend on it */
        S1_CHECK(cub::DeviceRadixSort::SortPairs(cub_sort.p, cub_sort_bytes, candidate_keys.p, sorted_keys.p,
                                                 candidate_tids.p, sorted_tids.p, (int)cand_cnt, 0,
                                                 (int)(hash_bits + kLog2NumBuckets), stream));
        emit_collisions_kernel<<<(cand_cnt + 255u) / 256u, block256, 0, stream>>>(
            sorted_keys.p, sorted_tids.p, cand_cnt, keys_in, root_bytes, num_entries, plane, p_of_e, q_batch, q_hi, found,
            found_size, fl + F_DEDUP_CNT, fl + F_MATCH_TOTAL);
        S1_CHECK(cudaGetLastError());
        read_back(found, stage, stage_n, stream);
        st.dedup = h[1 + F_DEDUP_CNT];
        st.matched = h[1 + F_MATCH_TOTAL];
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
    DevBuf<unsigned char> root_array;
    DevBuf<SpecialQ> q;
    DevBuf<SpecialQHi> qh; /* a wide batch's high words */
    DevBuf<Found> found;
    uint32_t found_size;
    Found *stage = nullptr; /* pinned: the found array's counter slot and first kStageHits hits */

    explicit Lane(const Stage1GpuOptions &o)
        : engine(o.caps, o.poll_waits, o.bloom_filter), found_size(o.caps.found)
    {
        try {
            S1_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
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
        S1_CHECK(cudaFuncGetAttributes(&fa, k_trans_pp32_r32<false>));
        tpb_[0][0] = (uint32_t)fa.maxThreadsPerBlock;
        S1_CHECK(cudaFuncGetAttributes(&fa, k_trans_pp32_r64<false>));
        tpb_[1][0] = (uint32_t)fa.maxThreadsPerBlock;
        S1_CHECK(cudaFuncGetAttributes(&fa, k_trans_pp32_r32<true>));
        tpb_[0][1] = (uint32_t)fa.maxThreadsPerBlock;
        S1_CHECK(cudaFuncGetAttributes(&fa, k_trans_pp32_r64<true>));
        tpb_[1][1] = (uint32_t)fa.maxThreadsPerBlock;
        /* The pp64 instances differ in registers, so each may take a different block:
           one plane rather than several, and five hoisted roots rather than a runtime
           count, both cut the register count. Each entry is the limit of the instance
           that batch and group shape will launch. */
        for (unsigned pl = 0; pl < 2; pl++)
            for (unsigned nr = 0; nr < 2; nr++) {
                const uint32_t roots = nr ? kHoistedRoots : 0;
                for (unsigned w = 0; w < 2; w++) {
                    S1_CHECK(cudaFuncGetAttributes(&fa, pp64_kernel(w != 0, pl != 0, roots)));
                    pp64_tpb_[w][pl][nr] = (uint32_t)fa.maxThreadsPerBlock;
                    for (uint32_t groups = 1; groups <= kShortQGroups; groups++) {
                        S1_CHECK(cudaFuncGetAttributes(&fa, short_q_kernel(groups, w != 0, pl != 0, roots)));
                        short_tpb_[groups - 1][w][pl][nr] = (uint32_t)fa.maxThreadsPerBlock;
                    }
                }
            }

        /* the first lane, as before lanes; more while the free memory holds each one's
           fixed buffers (measured from the first, and at least its transform output, in
           case another process freed memory in between) and its bucket arrays at
           msieve's estimate for the largest batch, leaving a sixteenth of the card. The
           sixteenth is also what a lane can grow into: at the default capacities the
           C194 and C157 goldens grow nothing (a batch's candidates are under 1/700 of
           the 2^22 cap). */
        size_t free0 = 0, free1 = 0, total = 0;
        S1_CHECK(cudaMemGetInfo(&free0, &total));
        lanes_.push_back(std::make_unique<Lane>(o));
        S1_CHECK(cudaMemGetInfo(&free1, &total));
        /* the selection pass decides which of the two large per-lane allocations happens:
           the packed path's bucket arrays (ensure_buckets, which the Bloom branch returns
           before reaching) or the Bloom's survivor buffers. Charging the wrong one was
           conservative at every batch size checked -- the Bloom needs about 0.69x as much
           -- but it reported a lane_mb that was never allocated, and nothing holds that
           ratio in place. */
        const bool lane_bloom = o.bloom_filter && bloom_filter_blocks() != 0;
        const uint32 lane_n = (uint32)lane_entries(o);
        const size_t engine_bytes = lane_bloom ? Engine::bloom_bytes(lane_n) : Engine::bucket_bytes(lane_n);
        /* Admitted against the larger of the two, because a lane that gives the filter up
           at run time calls ensure_buckets for the packed arrays -- about 1.45x the
           Bloom's -- and a reserve that fails there throws, killing the run the fallback
           exists to keep alive. Reported as what the lane actually holds, which is what
           charging the wrong one got wrong before. On any box where lanes are not
           memory-bound the two agree on the lane count. */
        const size_t worst = std::max(Engine::bloom_bytes(lane_n), Engine::bucket_bytes(lane_n));
        const size_t fixed = std::max<size_t>(free0 > free1 ? free0 - free1 : 0, lane_root_bytes(o));
        const size_t per_lane = fixed + worst;
        size_t avail = free1 > worst + total / 16 ? free1 - worst - total / 16 : 0;
        while (lanes_.size() < (o.lanes ? o.lanes : 1) && avail >= per_lane) {
            try {
                lanes_.push_back(std::make_unique<Lane>(o));
            } catch (const std::exception &) {
                cudaGetLastError(); /* an allocation failed: no more lanes */
                break;
            }
            avail -= per_lane;
        }
        lane_mb_ = (fixed + engine_bytes) >> 20;
    }
    ~GpuBackend() override = default;

    unsigned lanes() const override { return (unsigned)lanes_.size(); }
    size_t lane_mb() const { return lane_mb_; }
    /* the engine the lanes were actually built with, not the one asked for */
    const char *filter() const { return lanes_.empty() || lanes_[0]->engine.use_bloom ? "bloom" : "packed"; }
    /* why the packed path is running, when the filter was wanted and the device refused
       it; "" when it was asked for, or when the filter is running */
    const char *filter_why() const
    {
        if (lanes_.empty() || lanes_[0]->engine.use_bloom)
            return "";
        const char *why = nullptr;
        return bloom_filter_blocks(&why) == 0 && why ? why : "";
    }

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
            d.coprime_from = g.coprime_from; /* search.cpp proved it; trans.h's PpInfo */
            d.p.reserve(d.num_p);
            S1_CHECK(cudaMemcpyAsync(d.p.p, g.p.data(), d.num_p * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            /* R^2 mod p^2 per p, so the transforms load it instead of running
               montmul64_r's 21-35 iteration loop once a tile (trans.h's PS_TRANS_R2).
               Only the pp64 transforms read it; a pp32 coefficient leaves it unused, and
               p^2 there is 32-bit, where montmul64's word inverse would not apply. */
            if (pp_is_64) {
                d.host_r2.resize(d.num_p);
                /* `if` because the 25-root group is a few hundred p and the 5-root group
                   an order under the single-root one, and spawning a team for those costs
                   more than the loop. The team is left unbounded: this box is often busy
                   with the user's sievers, but a bound has nothing in scope to come from
                   and the loop runs once a coefficient, so that trade is unmeasured. */
#pragma omp parallel for schedule(static) if (d.num_p >= 10000)
                for (int64_t k = 0; k < (int64_t)d.num_p; k++) {
                    const uint64_t pp = (uint64_t)g.p[k] * g.p[k];
                    d.host_r2[k] = montmul64_r(pp, montmul32_w((uint32_t)pp));
                }
                d.pp_r2.reserve(d.num_p);
                S1_CHECK(cudaMemcpyAsync(d.pp_r2.p, d.host_r2.data(), d.num_p * sizeof(uint64_t),
                                         cudaMemcpyHostToDevice, stream));
            }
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
        /* the p of each of a special-q's entries, in the transform's layout (trans.h): by
           group, then root, then p */
        std::vector<uint32_t> p_of_e;
        p_of_e.reserve(num_entries);
        for (const PGroup *g : groups)
            for (uint32_t m = 0; m < g->num_roots; m++)
                p_of_e.insert(p_of_e.end(), g->p.begin(), g->p.end());
        if (p_of_e.size() != num_entries)
            throw std::logic_error("stage 1 GPU: the groups' entries aren't num_entries");
        p_of_e_.reserve(num_entries);
        S1_CHECK(cudaMemcpyAsync(p_of_e_.p, p_of_e.data(), num_entries * sizeof(uint32_t), cudaMemcpyHostToDevice,
                                 stream));
        /* every lane reads them: done before any batch is launched (and before p_of_e
           goes) */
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
        const bool wide = b.q_hi != nullptr;
        if (wide) {
            L.qh.reserve(b.num_specialq);
            S1_CHECK(cudaMemcpyAsync(L.qh.p, b.q_hi, b.num_specialq * sizeof(SpecialQHi), cudaMemcpyHostToDevice,
                                     stream));
        }
        const SpecialQHi *qh = wide ? L.qh.p : nullptr;
        /* the transform fills plane 0 when there is one offset per progression; the
           other planes skip zero-product slots, so they start cleared */
        if (b.num_aprog_vals > 1)
            S1_CHECK(cudaMemsetAsync(L.root_array.p, 0, (size_t)n * root_bytes, stream));

        const bool one_plane = b.num_aprog_vals == 1;
        const bool use_short_q = pp_is_64_ && b.num_q >= 1 && b.num_q <= kShortQGroups;
        const ShortQGroups short_bounds =
            use_short_q ? short_q_groups(b.q, b.num_specialq, b.num_q) : ShortQGroups{};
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
            /* the hoisted-root instances only for a group with exactly that many roots */
            const unsigned nr = one_plane && g.num_roots == kHoistedRoots;
            const auto short_kernel =
                use_short_q ? short_q_kernel(b.num_q, wide, one_plane, g.num_roots) : nullptr;
            uint32_t tpb = variant == 2 ? pp64_tpb_[wide][one_plane][nr] : tpb_[variant][wide];
            if (use_short_q)
                tpb = std::min(tpb, short_tpb_[b.num_q - 1][wide][one_plane][nr]);
            uint32_t size_x = tpb < 256 ? tpb : 256;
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
            /* the wide instances only for a batch with high words */
            if (short_kernel)
                short_kernel<<<grid, block, 0, stream>>>(
                    g.p.p, g.num_p, PpInfo{g.pp_r2.p, g.coprime_from}, (const uint64_t *)g.roots.p, g.num_roots,
                    (int64_t *)L.root_array.p + j, L.q.p,
                    qh, short_bounds, b.num_specialq, size_y, num_entries_, b.num_aprog_vals, b.quarter_offset);
            else if (variant == 2)
                pp64_kernel(wide, one_plane, g.num_roots)<<<grid, block, 0, stream>>>(
                    g.p.p, g.num_p, PpInfo{g.pp_r2.p, g.coprime_from}, (const uint64_t *)g.roots.p, g.num_roots,
                    (int64_t *)L.root_array.p + j, L.q.p,
                    qh, b.num_specialq, size_y, num_entries_, b.num_aprog_vals, b.quarter_offset);
            else if (variant == 1)
                (wide ? k_trans_pp32_r64<true> : k_trans_pp32_r64<false>)<<<grid, block, 0, stream>>>(
                    g.p.p, g.num_p, (const uint32_t *)g.roots.p, g.num_roots, (uint64_t *)L.root_array.p + j, L.q.p,
                    qh, b.num_specialq, size_y, num_entries_, b.num_aprog_vals, b.quarter_offset);
            else
                (wide ? k_trans_pp32_r32<true> : k_trans_pp32_r32<false>)<<<grid, block, 0, stream>>>(
                    g.p.p, g.num_p, (const uint32_t *)g.roots.p, g.num_roots, (uint32_t *)L.root_array.p + j, L.q.p,
                    qh, b.num_specialq, size_y, num_entries_, b.num_aprog_vals, b.quarter_offset);
            S1_CHECK(cudaGetLastError());
            j += g.num_p * g.num_roots;
        }

        Engine &engine = L.engine;
        S1_CHECK(cudaEventRecord(engine.ev_start, stream));
        for (;;) {
            S1_CHECK(cudaMemsetAsync(L.found.p, 0, sizeof(Found), stream));
            BatchStats pass;
            const uint32_t stage_n = std::min(kStageHits, L.found_size - 1);
            const EngineStatus s = engine.run(L.root_array.p, n, b.key_bits, root_bytes, num_entries_,
                                              b.num_specialq * num_entries_, p_of_e_.p, L.q.p, qh, L.found.p,
                                              L.found_size, L.stage, stage_n, stream, pass);
            st.bucket_grows += pass.bucket_grows;
            st.candidate_grows += pass.candidate_grows;
            /* += and not =, because `pass` is fresh on every turn of this loop: a lane
               gives the filter up once, and the turn that did it must not be overwritten
               by the turns that follow it on the packed path. */
            st.filter_fallbacks += pass.filter_fallbacks;
            st.hash_caps = pass.hash_caps;
            st.hash_cuts = pass.hash_cuts;
            st.candidates = pass.candidates;
            st.dedup = pass.dedup;
            st.matched = pass.matched;
            st.bucket_max = pass.bucket_max;
            /* the filter records these on `pass`, so they need carrying out like the rest;
               max, not assign, for the same reason the comment above gives for +=: a lane
               that gave the filter up has later turns with no geometry to report, and they
               must not erase the turn that had one */
            if (pass.filter_record_size > st.filter_record_size) {
                st.filter_record_size = pass.filter_record_size;
                st.filter_slice_bits = pass.filter_slice_bits;
                st.filter_chunk_records = pass.filter_chunk_records;
            }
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
        /* 0xffffffff, not 0, for the reason PGroup::coprime_from gives: 0 would mean
           "skip every gcd", so this mirror must fail safe the same way (search.h). */
        uint32_t coprime_from = 0xffffffffu;
        DevBuf<uint32_t> p;
        DevBuf<uint64_t> pp_r2; /* R^2 mod p^2, one per p, in p's order (trans.h's PpInfo) */
        DevBuf<unsigned char> roots;
        std::vector<uint32_t> host32;
        std::vector<uint64_t> host_r2;
    };
    const int dev_;
    uint32_t warp_size_ = 32, tpb_[2][2] = {{256, 256}, {256, 256}}; /* [pp32 variant][wide] */
    /* [groups - 1][wide][one plane][five hoisted roots] */
    uint32_t short_tpb_[kShortQGroups][2][2][2] = {};
    uint32_t pp64_tpb_[2][2][2] = {}; /* [wide][one plane][five hoisted roots] */
    bool pp_is_64_ = false;
    uint32_t num_entries_ = 0;
    std::vector<DevGroup> dev_groups_; /* the coefficient's progressions, read by every lane */
    DevBuf<uint32_t> p_of_e_;          /* and the p of each of a special-q's entries */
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
        r.filter = b->filter();
        r.filter_why = b->filter_why();
        r.backend = std::move(b);
    } catch (const std::exception &e) {
        r.why = e.what();
        r.backend.reset();
    }
    return r;
}

}} // namespace ps::s1

/* The cooperative selection pass. Ported from the validated harness in
 * measurements/20261208_stage1_collision_replay/bloom.cuh, which proved it against the
 * packed path on three windows: C194 at two chunk sizes, C217 at three slice counts and
 * C172 at chunk 7, over 120 billion entries, every run reproducing the packed engine's
 * collision multiset exactly.
 *
 * The experiment knobs are not ported. The harness reads nine environment variables to
 * ablate and price the design; what survived measurement is fixed here: a 16 MiB seen[],
 * a 64 KiB Bloom, pass 2 always on, the hash carried forward in surv_h rather than
 * re-gathered, and the full cooperative grid.
 *
 * Build: -rdc=true, for cg::this_grid().sync(). See filter_bloom.h for why that is this
 * file's business and not stage1_gpu.cu's.
 */
#include "stage1/filter_bloom.h"

#include <cooperative_groups.h>

#include <algorithm>
#include <atomic>

namespace cg = cooperative_groups;

namespace ps { namespace s1 {

namespace {

typedef uint32_t uint32;
typedef uint64_t uint64;

/* seen[] is 2^27 one-bit cells, 16 MiB: exactly the table the old select pass used. dup[]
   is two 2^18-bit halves, 64 KiB, which stays L1-resident and is about 6.9x cheaper a
   random probe than the 16 MiB table (measurements/20261219_l1_bloom_probe/). */
constexpr uint32 kSeenBits = 27, kDupBits = 18;
constexpr uint32 kSeenWords = (1u << kSeenBits) / 32;
constexpr uint32 kDupWords = (1u << kDupBits) / 32;
constexpr uint32 kThreads = 256;

/* A fill stays under the fill-squared cliff: survivors go 2.4% at 2.9M entries, 5.5% at 4M
   and 58% at 10M. Measured, not derived -- at 3,000,000 C217's 3,160,247-entry records ran
   at P = 2, which was 1.265x slower than P = 1 over 8 of 8 rounds. */
constexpr uint32 kMaxSliceEntries = 4000000;

/* Grouping whole records into one fill is the opposite trade to slicing: it raises fill in
   exchange for clearing 16 MiB less often. The clear saved goes as (1 - 1/R) and false
   positives as fill squared, so unlike P this has an interior optimum. Measured best is
   R = 3 on C194 (1.227x) and R = 7 on C172 (1.662x), both near 2.05M entries a fill, over
   a 2.3x range of record size; 2,000,000 just misses C194's R = 3 and picks R = 2, for 5%
   more filter time. The analytic optimum is a 1.93-2.46M band, so this rests on the two
   measured optima and not on the model (measurements/20261221_bloom_pass2/). */
constexpr uint32 kChunkEntries = 2100000;

/* An independent salt for pass 2, so its aliases are uncorrelated with pass 1's. Both
   members of a pair still share it, because they share the key. */
constexpr uint64 kPass2Salt = 0x2545f4914f6cdd1dull;

__device__ inline uint64 load_key(const void *roots, uint32 root_bytes, uint32 tid)
{
    if (root_bytes == sizeof(uint32))
        return ((const uint32 *)roots)[tid];
    return ((const uint64 *)roots)[tid];
}

/* Reversible on the key for a fixed record, and a 64-bit function of (key, record): a true
   pair shares both, so it shares the whole of this, so it agrees on every field taken out
   of it below. That is what makes slicing and chunking exact rather than approximate. */
__device__ inline uint64 filter_hash(uint64 key, uint32 record)
{
    key ^= (uint64)record * 0x9e3779b97f4a7c15ull;
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ull;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebull;
    return key ^ (key >> 31);
}

/* A second mixer, so the slice, the seen cell and the two Bloom indices need no shared bit
   budget: h gives the slice and the cell, g gives both Bloom bits. */
__device__ inline uint64 mix2(uint64 h)
{
    h *= 0xd6e8feb86659fd93ull;
    return h ^ (h >> 32);
}

/* Pass 2's mixer: a distinct odd multiplier, so its cell and Bloom positions are not a
   second application of the same multiply-xorshift to a value just through it. */
__device__ inline uint64 mix_pass2(uint64 h)
{
    h *= 0xbf58476d1ce4e5b9ull;
    return h ^ (h >> 32);
}

/* The slice comes from bits [33:26], below the cell's [60:34]. Taken from the top of h it
   overlapped the cell, so every entry in a slice shared those bits and the reachable table
   halved for each one -- measured as exactly the predicted 2x excess survivors at P = 16,
   against a model matching to 3% at P = 1 through 8. Never a correctness problem, since a
   pair agrees on all of h. */
__device__ inline uint32 slice_of(uint64 h, uint32 bits)
{
    return bits ? (uint32)((h >> 26) & ((1u << bits) - 1)) : 0u;
}
__device__ inline uint32 cell_of(uint64 h)
{
    return (uint32)((h >> 34) & ((1u << kSeenBits) - 1));
}
__device__ inline uint32 bloom_a(uint64 g) { return (uint32)(g & ((1u << kDupBits) - 1)); }
__device__ inline uint32 bloom_b(uint64 g) { return (uint32)((g >> kDupBits) & ((1u << kDupBits) - 1)); }

/* An entry's index within its record, over all the record's offset planes. */
__device__ inline uint32 record_tid(uint32 local, uint32 record, uint32 entries, uint32 plane)
{
    const uint32 first = record * entries;
    return local < entries ? first + local : first + (local / entries) * plane + local % entries;
}

__device__ __forceinline__ void clear_words(uint32 *p, uint32 words, uint32 id, uint32 stride)
{
    /* uint4 stores: 1340 against 1172 GB/s, worth about 4% of C194's filter time */
    uint4 *v = reinterpret_cast<uint4 *>(p);
    const uint32 n4 = words / 4;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (uint32 w = id; w < n4; w += stride)
        v[w] = zero;
    for (uint32 w = 4 * n4 + id; w < words; w += stride)
        p[w] = 0u;
}

/* One atomicAdd a warp rather than one a survivor: with 69M survivors on a C217 slice the
   per-entry form put that many contended atomics on one address and cost more than it
   saved. No __shared__, which keeps 6 blocks an SM and the whole 128 KiB L1 for the Bloom. */
/* capacity 0 means "cannot overflow": pass 1's buffers are sized to the batch's entry
   count, and a batch cannot produce more survivors than it has entries. */
__device__ __forceinline__ void append(uint32 *out, uint32 *count, uint32 tid, bool survived,
                                       uint64 *out_h, uint64 h,
                                       uint32 capacity = 0, uint32 *overflow = nullptr)
{
    const uint32 lane = threadIdx.x & 31;
    const uint32 mask = __ballot_sync(0xffffffffu, survived);
    /* only the lanes named in mask may execute __shfl_sync(mask, ...): a lane outside it
       taking part is undefined, and traps with "an illegal instruction was encountered" */
    if (survived) {
        const uint32 leader = (uint32)__ffs((int)mask) - 1;
        uint32 base = 0;
        if (lane == leader)
            base = atomicAdd(count, (uint32)__popc(mask));
        base = __shfl_sync(mask, base, (int)leader);
        const uint32 pos = base + __popc(mask & ((1u << lane) - 1));
        /* the counter above still advanced, so *count is the true total either way */
        if (capacity && pos >= capacity) {
            /* atomicOr, as scatter_roots_kernel and filter_per_bucket_kernel already do:
               many threads in many blocks publish this, and a plain store is a formal race
               on the one flag standing between a truncated candidate array and a lost
               collision, even though it is benign on this hardware. */
            if (overflow)
                atomicOr(overflow, 1u);
            return;
        }
        out[pos] = tid;
        if (out_h)
            out_h[pos] = h;
    }
}

__device__ __forceinline__ void mark(uint32 *seen, uint32 *dup, uint64 h)
{
    const uint32 cell = cell_of(h), bit = 1u << (cell & 31);
    if (atomicOr(&seen[cell >> 5], bit) & bit) {
        const uint64 g = mix2(h);
        const uint32 pa = bloom_a(g), pb = bloom_b(g);
        const uint32 wa = pa >> 5, ba = 1u << (pa & 31);
        const uint32 wb = kDupWords + (pb >> 5), bb = 1u << (pb & 31);
        if (!(dup[wa] & ba)) atomicOr(&dup[wa], ba);
        if (!(dup[wb] & bb)) atomicOr(&dup[wb], bb);
    }
}

__device__ __forceinline__ bool probe(const uint32 *dup, uint64 h)
{
    const uint64 g = mix2(h);
    const uint32 pa = bloom_a(g), pb = bloom_b(g);
    return (dup[pa >> 5] & (1u << (pa & 31))) && (dup[kDupWords + (pb >> 5)] & (1u << (pb & 31)));
}

struct Args {
    BloomFilterInput in;
    BloomFilterBuffers buf;
    uint32 num_records, record_size, slice_bits, chunk_records;
};

/* The cooperative grid's requirement, stated to the compiler. Without it a kernel that
   wants more registers just gets a narrower grid: the occupancy query returns fewer blocks,
   bloom_filter_blocks() hands back that many times the SM count, and nothing reports it.
   That is not hypothetical off sm_120 -- measured registers, with the attribute and
   without, and the blocks of 256 threads an SM that follow:

       sm_75    47 (ignored, see below) / 50      sm_86, sm_89   40 / 48   ->  6 / 5
       sm_80    40 / 50   ->  6 / 5               sm_90          36 / 35   ->  7 / 7
                                                  sm_120         35 / 35   ->  6 / 6

   So every Ada and Ampere box was running a grid a sixth narrower than it could, and on
   sm_80 the attribute gains a block too. It never costs one: 8 blocks would need 32
   registers or fewer, which this kernel does not reach either way. No arch spills for it
   (STACK:0 LOCAL:0 throughout).

   The minimum is per-arch because it is bounded by the SM's thread capacity, not by
   anything universal: 1536 threads an SM (Turing 1024, and sm_86/89/120) against 2048 on
   sm_80 and sm_90. 6 x 256 exceeds Turing's 1024, where ptxas warns "Value of threads per
   SM ... is out of range" and ignores the attribute, so Turing asks for 4 -- it cannot run
   this kernel anyway, its L2 being far below the 16 MiB table, but the build should be
   clean. Measured neutral on sm_120 (measurements/20261225_bloom_ilp/); the register
   results above, not that timing, are what justify the attribute. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define PS_FILTER_MIN_BLOCKS 4
#else
#define PS_FILTER_MIN_BLOCKS 6
#endif
__global__ void __launch_bounds__(kThreads, PS_FILTER_MIN_BLOCKS) k_filter_select(Args a)
{
    cg::grid_group grid = cg::this_grid();
    const uint32 stride = gridDim.x * blockDim.x;
    const uint32 id = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32 slices = 1u << a.slice_bits;
    uint32 *seen = a.buf.seen, *dup = a.buf.dup;

    /* One table fill covers a chunk of whole records, or one slice of a record too big for
       a fill; the two never combine, since chunk_records is 1 whenever slice_bits is not 0.
       Both are safe for the same reason: the hash is filter_hash(key, record), so two
       entries with the same key in different records get different cells and can only
       alias, never be mistaken for a pair, while a true pair shares key and record and so
       lands in the same fill and the same cells. */
    for (uint32 r0 = 0; r0 < a.num_records; r0 += a.chunk_records) {
        const uint32 rend = min(r0 + a.chunk_records, a.num_records);
        for (uint32 s = 0; s < slices; s++) {
            clear_words(seen, kSeenWords, id, stride);
            clear_words(dup, 2 * kDupWords, id, stride);
            grid.sync();

            for (uint32 record = r0; record < rend; record++)
            for (uint32 i = id; i < a.record_size; i += stride) {
                const uint32 tid = record_tid(i, record, a.in.entries, a.in.plane);
                const uint64 key = load_key(a.in.keys, a.in.key_bytes, tid);
                if (!key) continue;
                const uint64 h = filter_hash(key, record);
                if (slice_of(h, a.slice_bits) != s) continue;
                mark(seen, dup, h);
            }
            grid.sync();

            /* Reads only the 64 KiB Bloom, never seen[]. Plain coherent loads: __ldg
               promises read-only for the kernel's life and is not invalidated at a
               grid.sync(). Rounded to a multiple of 32 so every lane reaches each
               __ballot_sync; the grid stride is a multiple of 32, so a warp stays in step. */
            const uint32 rounded = (a.record_size + 31u) & ~31u;
            for (uint32 record = r0; record < rend; record++)
            for (uint32 i = id; i < rounded; i += stride) {
                uint32 tid = 0;
                bool survived = false;
                uint64 hh = 0;
                if (i < a.record_size) {
                    tid = record_tid(i, record, a.in.entries, a.in.plane);
                    const uint64 key = load_key(a.in.keys, a.in.key_bytes, tid);
                    if (key) {
                        const uint64 h = filter_hash(key, record);
                        if (slice_of(h, a.slice_bits) == s) {
                            survived = probe(dup, h);
                            hh = h;
                        }
                    }
                }
                /* carrying h is what lets pass 2 skip a random gather into root_array */
                append(a.buf.tids, a.buf.count, tid, survived, a.buf.surv_h, hh);
            }
            grid.sync();   /* before the next fill clears the tables */
        }
    }

    /* Pass 2: the same filter over pass 1's survivors with an independent salt and mixer,
       inside the same launch. Records mix here at no cost, for the reason above. */
    const uint32 n = *a.buf.count;
    if (n < 2)         /* nothing can pair, so skip the clear and both scans */
        return;
    clear_words(seen, kSeenWords, id, stride);
    clear_words(dup, 2 * kDupWords, id, stride);
    grid.sync();

    for (uint32 i = id; i < n; i += stride)
        mark(seen, dup, mix_pass2(a.buf.surv_h[i] ^ kPass2Salt));
    grid.sync();

    const uint32 rounded2 = (n + 31u) & ~31u;
    for (uint32 i = id; i < rounded2; i += stride) {
        uint32 tid = 0;
        bool survived = false;
        uint64 h1 = 0;
        if (i < n) {
            tid = a.buf.tids[i];
            h1 = a.buf.surv_h[i];
            survived = probe(dup, mix_pass2(h1 ^ kPass2Salt));
        }
        /* pass 1's hash is the sort key the emit groups on: a pair shares key and record,
           so it shares this exactly. Writing it here saves a whole pass over the
           survivors to recompute it. */
        append(a.buf.tids2, a.buf.count2, tid, survived, a.buf.groups2, h1,
               a.buf.capacity2, a.buf.overflow2);
    }
}

} // namespace

std::size_t bloom_filter_seen_words() { return kSeenWords; }
std::size_t bloom_filter_dup_words() { return 2 * kDupWords; }

uint32_t bloom_filter_blocks(const char **why)
{
    const char *unused = nullptr;
    if (!why)
        why = &unused;
    *why = nullptr;
    /* The current device, not device 0, and cached per device: open_stage1_gpu calls
       cudaSetDevice(o.dev) before the backend is built, so --dev 1 on a box whose cards
       differ would otherwise have sized the cooperative grid from card 0 -- too wide and
       the launch fails outright, too narrow and it silently runs on part of the GPU. The
       occupancy query is per device too, so one cache slot could not serve both. */
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        *why = "no CUDA device";
        return 0;
    }
    /* Support first, and separately: the occupancy query answers "how many blocks fit",
       which a device that cannot launch cooperatively at all still answers with a positive
       number. Sizing the grid from that alone returned a usable width on such a device, so
       the caller kept use_bloom set and the first launch threw -- the opposite of the
       fallback this function's contract promises. */
    int coop = 0;
    if (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess || !coop) {
        *why = "this GPU cannot launch the filter cooperatively";
        return 0;
    }
    /* Then L2, because cooperative launch is not the narrow capability: cards back to
       Pascal report it, the 3 MiB-L2 RTX 3060 and the 5-6 MiB RTX 3080/3090 among them.
       What this kernel's time actually rests on is a 16 MiB seen[] staying L2-resident
       while the records stream past it, so a card that cannot hold the table loses much
       more than the packed path it would be replacing. Measured on this 48 MiB card by
       sweeping the table rather than the cache: 16 MiB, L2 three times the table, is the
       design point, and 32 MiB, L2 1.5 times it, is 3.02x slower over five interleaved
       rounds, 0 of 5 won -- and the extra clear accounts for only 40 ms of the 970 lost,
       so it is residency (measurements/20261221_bloom_pass2/, "The seen table must stay
       at 16 MiB"). The cut is two times the table, derived from kSeenBits so it tracks
       the design: it refuses every small-L2 card the capability query waves through.
       Between two and three times is extrapolated from one card, so such a device still
       takes the filter -- and if the launch is then refused outright,
       BatchStats::filter_fallbacks counts it in the coefficient's log line. */
    int l2 = 0;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess ||
        (std::size_t)l2 < 2 * kSeenWords * sizeof(uint32)) {
        *why = "this GPU's L2 is too small to hold the filter's 16 MiB table";
        return 0;
    }
    /* Cached per device, and atomically: every lane's Engine asks, and although today
       they are all built on the main thread before the lane threads start, a torn
       publish would be a data race the moment that stops being true. The answer is a
       pure function of the device, so a racing pair computes the same width and relaxed
       ordering is enough. Static storage zero-initializes the array before any lane
       runs, which is the "not yet asked" state. */
    constexpr int kMaxCachedDevices = 16;
    static std::atomic<uint32_t> cached[kMaxCachedDevices];
    const bool cacheable = dev >= 0 && dev < kMaxCachedDevices;
    if (cacheable) {
        const uint32_t hit = cached[dev].load(std::memory_order_relaxed);
        if (hit)
            return hit;
    }
    {
        int sms = 0, bps = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_filter_select, kThreads, 0) != cudaSuccess) {
            *why = "this GPU cannot hold the filter's blocks";
            return 0;
        }
        /* The whole GPU, so with two lanes the second launch waits for the first to drain.
           Measured: a half grid lost all six rounds at a median of 0.738, because halving
           it halves the warps hiding latency over 9.8G entries, and ncu puts the kernel at
           23% compute and 54% memory -- latency-bound at full occupancy
           (measurements/20261219_cooperative_filter/). The full grid is right. */
        const uint32_t width = (uint32_t)(bps * sms);
        if (cacheable)
            cached[dev].store(width, std::memory_order_relaxed);
        return width;
    }
}

uint32_t bloom_filter_slice_bits(uint32_t record_size)
{
    uint32_t bits = 0;
    while ((record_size >> bits) > kMaxSliceEntries && bits < 8)
        bits++;
    return bits;
}

uint32_t bloom_filter_chunk_records(uint32_t record_size, uint32_t num_records)
{
    if (bloom_filter_slice_bits(record_size))
        return 1;      /* exclusive with slicing */
    if (!record_size)
        return 1;
    /* std::min(0u, >= 1u) is 0, and chunk_records = 0 makes k_filter_select's outer loop
       do r0 += 0 forever. bloom_filter_launch rejects num_records == 0 before reaching
       here, but this is an exported entry point documented as returning at least 1. */
    uint32_t chunk = std::max(1u, std::min(num_records, std::max(1u, kChunkEntries / record_size)));
    /* The invariant nothing else enforces: a fill holds chunk * record_size entries and
       that product is what the cap bounds, while the slice count only ever sees
       record_size. Automatic sizing cannot break it, since kChunkEntries is below
       kMaxSliceEntries, but the clamp states it rather than leaving it to be rederived. */
    while (chunk > 1 && (uint64_t)chunk * record_size > kMaxSliceEntries)
        chunk--;
    return chunk;
}

cudaError_t bloom_filter_launch(const BloomFilterInput &in, const BloomFilterBuffers &buf,
                                cudaStream_t stream)
{
    const uint32_t blocks = bloom_filter_blocks();
    if (!blocks)
        return cudaErrorCooperativeLaunchTooLarge;
    /* The kernel visits exactly num_records * record_size entries, both of them truncating
       divisions, while the scatter it replaces covered all of [0, size). Today's only
       caller divides exactly -- size is num_specialq * num_entries * num_aprog_vals against
       plane = num_specialq * num_entries -- but if that ever stopped holding the trailing
       entries would simply never be marked or probed, and their collisions would vanish
       with no flag, counter or replay. in.size < num_records is worse: record_size is 0 and
       a non-empty batch yields no candidates, indistinguishable from "no collisions". */
    if (!in.entries || in.plane % in.entries != 0)
        return cudaErrorInvalidValue;
    const uint32_t num_records = in.plane / in.entries;
    if (!num_records || in.size % num_records != 0)
        return cudaErrorInvalidValue;
    const uint32_t record_size = in.size / num_records;
    if (!record_size)
        return cudaErrorInvalidValue;

    cudaError_t e = cudaMemsetAsync(buf.count, 0, sizeof(uint32_t), stream);
    if (e != cudaSuccess)
        return e;
    e = cudaMemsetAsync(buf.count2, 0, sizeof(uint32_t), stream);
    if (e != cudaSuccess)
        return e;
    if (buf.overflow2) {
        e = cudaMemsetAsync(buf.overflow2, 0, sizeof(uint32_t), stream);
        if (e != cudaSuccess)
            return e;
    }

    /* capacity2 == 0 would reach append()'s "cannot overflow" case and store through a
       pointer DevBuf::reserve(0) leaves null; the packed filter bounds-checks
       unconditionally and handles 0. Pass 1's buffers really cannot overflow, so the
       overload is right there and wrong here. */
    if (!buf.capacity2 || !buf.tids2 || !buf.groups2 || !buf.count2)
        return cudaErrorInvalidValue;
    Args a{in, buf, num_records, record_size, bloom_filter_slice_bits(record_size),
           bloom_filter_chunk_records(record_size, num_records)};
    void *args[] = {&a};
    return cudaLaunchCooperativeKernel((void *)k_filter_select, dim3(blocks), dim3(kThreads),
                                       args, 0, stream);
}

}} // namespace ps::s1

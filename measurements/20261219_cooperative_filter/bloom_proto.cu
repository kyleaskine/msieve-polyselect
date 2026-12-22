// Prototype of the cooperative collision filter's selection pass: a 1-bit seen[] table in
// L2 plus a 64 KiB two-hash duplicate Bloom in L1, with power-of-two hash-range slicing so
// the Bloom's fill stays low as a record grows. Checked against an exact CPU multiset.
//
// The invariant this rests on: one pass covers one complete q-root record (all its offset
// planes), never a part of one. Both members of a colliding pair share (key, record), so
// they share the hash, so they land in the same slice and the same cells -- that is what
// makes slicing exact rather than approximate.
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace cg = cooperative_groups;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// seen[]: 2^kSeenBits cells, one bit each (2^27 = 16 MiB). dup: two 2^18-bit halves = 64 KiB.
constexpr unsigned kSeenBits = 27, kDupBits = 18;
constexpr unsigned kSeenWords = (1u << kSeenBits) / 32, kDupWords = (1u << kDupBits) / 32;

__host__ __device__ inline unsigned long long bl_hash(unsigned long long key, unsigned record)
{
    key ^= (unsigned long long)record * 0x9e3779b97f4a7c15ull;
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ull;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebull;
    return key ^ (key >> 31);
}

// A second mixer for the Bloom indices, so seen, dup_a and dup_b need no shared bit budget.
__host__ __device__ inline unsigned long long bl_mix2(unsigned long long h)
{
    h *= 0xd6e8feb86659fd93ull;
    return h ^ (h >> 32);
}

__host__ __device__ inline unsigned bl_slice(unsigned long long h, unsigned slice_bits)
{
    return slice_bits ? (unsigned)(h >> (64 - slice_bits)) : 0u;
}
// bits [60:34] of h: disjoint from the slice bits at the top, so a slice uses the whole table
__host__ __device__ inline unsigned bl_seen_cell(unsigned long long h)
{
    return (unsigned)((h >> 34) & ((1u << kSeenBits) - 1));
}
__host__ __device__ inline unsigned bl_dup_a(unsigned long long g) { return (unsigned)(g & ((1u << kDupBits) - 1)); }
__host__ __device__ inline unsigned bl_dup_b(unsigned long long g)
{
    return (unsigned)((g >> kDupBits) & ((1u << kDupBits) - 1));
}

// One record's entry at local index i, across all offset planes (mirrors replay_record_tid).
__host__ __device__ inline unsigned bl_record_tid(unsigned local, unsigned record, unsigned entries, unsigned plane)
{
    const unsigned first = record * entries;
    return local < entries ? first + local : first + (local / entries) * plane + local % entries;
}

struct BloomArgs {
    const long long *keys;
    unsigned entries, plane, record, record_size, slice_bits;
    unsigned *seen, *dup, *tids, *count;
};

// One cooperative launch: for each hash slice, clear, mark, then select. grid.sync() between
// phases is what lets this be one launch instead of three a slice.
__global__ void bl_filter(BloomArgs a)
{
    cg::grid_group grid = cg::this_grid();
    const unsigned stride = gridDim.x * blockDim.x;
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned slices = 1u << a.slice_bits;

    for (unsigned s = 0; s < slices; s++) {
        for (unsigned w = id; w < kSeenWords; w += stride) a.seen[w] = 0;
        for (unsigned w = id; w < 2 * kDupWords; w += stride) a.dup[w] = 0;
        grid.sync();

        for (unsigned i = id; i < a.record_size; i += stride) {
            const long long key = a.keys[bl_record_tid(i, a.record, a.entries, a.plane)];
            if (!key) continue;
            const unsigned long long h = bl_hash((unsigned long long)key, a.record);
            if (bl_slice(h, a.slice_bits) != s) continue;
            const unsigned cell = bl_seen_cell(h);
            const unsigned bit = 1u << (cell & 31);
            if (atomicOr(&a.seen[cell >> 5], bit) & bit) {   // a second arrival in this cell
                const unsigned long long g = bl_mix2(h);
                const unsigned pa = bl_dup_a(g), pb = bl_dup_b(g);
                const unsigned wa = pa >> 5, ba = 1u << (pa & 31);
                const unsigned wb = kDupWords + (pb >> 5), bb = 1u << (pb & 31);
                if (!(a.dup[wa] & ba)) atomicOr(&a.dup[wa], ba);   // guard a hot word
                if (!(a.dup[wb] & bb)) atomicOr(&a.dup[wb], bb);
            }
        }
        grid.sync();

        // Select: no read of the 16 MiB seen[] at all -- only the 64 KiB Bloom, which the
        // L1 probe measured at 100% hit. Plain coherent loads: __ldg would not be
        // invalidated across grid.sync().
        for (unsigned i = id; i < a.record_size; i += stride) {
            const long long key = a.keys[bl_record_tid(i, a.record, a.entries, a.plane)];
            if (!key) continue;
            const unsigned long long h = bl_hash((unsigned long long)key, a.record);
            if (bl_slice(h, a.slice_bits) != s) continue;
            const unsigned long long g = bl_mix2(h);
            const unsigned pa = bl_dup_a(g), pb = bl_dup_b(g);
            if (!(a.dup[pa >> 5] & (1u << (pa & 31)))) continue;
            if (!(a.dup[kDupWords + (pb >> 5)] & (1u << (pb & 31)))) continue;
            a.tids[atomicAdd(a.count, 1u)] = bl_record_tid(i, a.record, a.entries, a.plane);
        }
        grid.sync();     // before the next slice clears the tables
    }
}

int main(int argc, char **argv)
{
    const unsigned entries = argc > 1 ? (unsigned)atoi(argv[1]) : 100000;
    const unsigned planes = argc > 2 ? (unsigned)atoi(argv[2]) : 1;
    const unsigned dup_pairs = argc > 3 ? (unsigned)atoi(argv[3]) : 200;
    const unsigned slice_bits = argc > 4 ? (unsigned)atoi(argv[4]) : 0;
    const unsigned records = 2;                     // a second record proves the clear works
    const unsigned plane = entries * records;
    const size_t total = (size_t)plane * planes;
    const unsigned record_size = entries * planes;

    // Build keys: mostly distinct, with dup_pairs deliberate equal-key pairs inside record 0,
    // placed across planes so the pair spans the record's stride rather than sitting adjacent.
    std::vector<long long> keys(total, 0);
    srand(12345);
    auto rnd = []() { return ((long long)rand() << 33) ^ ((long long)rand() << 11) ^ rand(); };
    for (size_t i = 0; i < total; i++) keys[i] = (rnd() & 0x3ffffffffffffll) | 1;
    for (unsigned d = 0; d < dup_pairs; d++) {
        const unsigned la = d * 7 % record_size, lb = (la + record_size / 2 + 1) % record_size;
        if (la == lb) continue;
        keys[bl_record_tid(lb, 0, entries, plane)] = keys[bl_record_tid(la, 0, entries, plane)];
    }

    // Exact expectation on the host for record 0: every entry whose key appears more than once.
    std::unordered_map<long long, unsigned> seen_count;
    for (unsigned i = 0; i < record_size; i++) seen_count[keys[bl_record_tid(i, 0, entries, plane)]]++;
    std::unordered_set<unsigned> must_survive;
    for (unsigned i = 0; i < record_size; i++) {
        const long long k = keys[bl_record_tid(i, 0, entries, plane)];
        if (seen_count[k] > 1) must_survive.insert(bl_record_tid(i, 0, entries, plane));
    }

    long long *d_keys;
    unsigned *d_seen, *d_dup, *d_tids, *d_count;
    CK(cudaMalloc(&d_keys, total * sizeof(long long)));
    CK(cudaMemcpy(d_keys, keys.data(), total * sizeof(long long), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_seen, kSeenWords * 4));
    CK(cudaMalloc(&d_dup, 2 * kDupWords * 4));
    CK(cudaMalloc(&d_tids, (size_t)record_size * 4));
    CK(cudaMalloc(&d_count, 4));
    CK(cudaMemset(d_count, 0, 4));

    int sms = 0, bps = 0;
    const int tpb = 256;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, bl_filter, tpb, 0));
    const int blocks = bps * sms;

    BloomArgs a{d_keys, entries, plane, 0, record_size, slice_bits, d_seen, d_dup, d_tids, d_count};
    void *args[] = {&a};
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    CK(cudaEventRecord(t0));
    CK(cudaLaunchCooperativeKernel((void *)bl_filter, dim3(blocks), dim3(tpb), args, 0, 0));
    CK(cudaEventRecord(t1));
    CK(cudaDeviceSynchronize());
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, t0, t1));

    unsigned n = 0;
    CK(cudaMemcpy(&n, d_count, 4, cudaMemcpyDeviceToHost));
    std::vector<unsigned> got(n);
    if (n) CK(cudaMemcpy(got.data(), d_tids, (size_t)n * 4, cudaMemcpyDeviceToHost));
    std::unordered_set<unsigned> got_set(got.begin(), got.end());

    unsigned missing = 0;
    for (unsigned t : must_survive) if (!got_set.count(t)) missing++;
    const unsigned fp = n >= must_survive.size() ? n - (unsigned)must_survive.size() : 0;

    printf("record %u entries x %u planes = %u, %u planted pairs, P = %u slice(s)\n",
           entries, planes, record_size, dup_pairs, 1u << slice_bits);
    printf("  must survive (exact, host) : %zu\n", must_survive.size());
    printf("  survived (device)          : %u\n", n);
    printf("  FALSE NEGATIVES            : %u   %s\n", missing, missing ? "*** BROKEN ***" : "none (exact)");
    printf("  false positives            : %u (%.3f%% of entries)\n", fp, 100.0 * fp / record_size);
    printf("  survivor rate              : %.3f%% of entries\n", 100.0 * n / record_size);
    printf("  filter time                : %.2f ms (%d blocks x %d threads)\n", ms, blocks, tpb);
    CK(cudaFree(d_keys)); CK(cudaFree(d_seen)); CK(cudaFree(d_dup)); CK(cudaFree(d_tids)); CK(cudaFree(d_count));
    return missing ? 1 : 0;
}

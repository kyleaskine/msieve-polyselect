// A cooperative selection pass for the counting filter: one launch a batch instead of three
// kernels a record. Validated standalone first in measurements/20261219_cooperative_filter/.
//
// seen[] is the existing 16 MiB counts buffer read as 2^27 one-bit cells (4,194,304 words is
// exactly 2^27 bits). dup[] is two 2^18-bit halves, 64 KiB, which measurement
// 20261219_l1_bloom_probe showed stays 100% L1-resident and is 6.71x cheaper a random probe
// than the 16 MiB table that the old select pass probed once an entry.
//
// The invariant: one pass covers one complete q-root record, all its offset planes. Both
// members of a colliding pair share key and record, so they share the hash, so they land in
// the same slice and the same cells. That is why hash-range slicing is exact.
// <cstdlib> (getenv, strtoul) and <algorithm> (std::max) are included at the top of the
// generated file, outside ps::s1's anonymous namespace, by generate.py. Including them here
// would declare them inside it, which compiles only by accident of what cub pulled in first.

constexpr uint32 kBloomSeenBits = 27, kBloomDupBits = 18;
// REPLAY_BLOOM_SEEN_BITS overrides the seen[] size. 27 bits is 16 MiB, exactly the counts
// buffer the old select pass used; 28 is 32 MiB. Raising it cuts second arrivals in
// proportion and false positives as the square, at the price of a bigger clear.
inline uint32 replay_bloom_seen_bits()
{
    static uint32 bits = 0;
    if (!bits) {
        const char *env = getenv("REPLAY_BLOOM_SEEN_BITS");
        const unsigned long want = env ? strtoul(env, nullptr, 10) : 0;
        bits = (want >= 20 && want <= 30) ? (uint32)want : kBloomSeenBits;
    }
    return bits;
}
constexpr uint32 kBloomDupWords = (1u << kBloomDupBits) / 32;
constexpr uint32 kBloomThreads = 256;
// Keep a slice under the fill-squared cliff: survivors go 2.4% at 2.9M entries a slice,
// 5.5% at 4M and 58% at 10M (measurements/20261219_cooperative_filter/README.md).
//
// Raised from 3,000,000 on 2026-12-21. At 3,000,000 C217's 3,160,247-entry records ran at
// P = 2, which measured 1.256x slower than P = 1 over 8 of 8 interleaved rounds
// (measurements/20261221_bloom_pass2/README.md): P costs two extra full passes over a
// record's keys, and pass 2 absorbs the 4x worse false-positive rate cheaply now that it
// reads surv_h instead of re-gathering. 4,000,000 is the value that was measured, not a
// derived rule -- the cap still has a real job, since a 10,000,000-entry slice would survive
// at 57.8% and flood the sort, and fixing it wants a second window with a different record
// size. The old default is left reachable through REPLAY_BLOOM_SLICE_ENTRIES.
constexpr uint32 kBloomMaxSliceEntries = 4000000;
uint32 replay_bloom_slice_entries = kBloomMaxSliceEntries;   // a test knob

// Entries to put in one table fill when a record is small enough that several fit. This is a
// DIFFERENT quantity from kBloomMaxSliceEntries and must not be derived from it. The cap is an
// upper bound a record has no choice about: once a record exceeds it, P must rise, and the
// sweep in measurements/20261221_bloom_pass2 showed cost is linear in P with no interior
// optimum, so the cap should sit as high as fill allows. Grouping records is the opposite - a
// choice to raise fill in exchange for clearing less often - and it does have an interior
// optimum, because the clear saved goes as (1 - 1/R) while false positives go as fill squared,
// hence as R squared. Measured, the best R is 3 on C194 (worth 1.227x) and 7 on C172 (1.662x),
// both at about 2.05M entries a fill. A fill must also stay inside kBloomMaxSliceEntries,
// which nothing here enforces because bloom_slice_bits only sees record_size: select_bloom
// clamps the automatic value for that.
// 2,100,000 rather than 2,000,000: the trade depends only on entries a fill, not on record
// size, since total cost per entry is clear/N + c2*survivors(N)/N. Over the 147-351 ps a
// survivor back-solved from both sweeps that is minimised between 1.93M and 2.46M, and C194's measured
// best is R = 3 at 2,042,475 -- which a target of 2,000,000 just misses, picking R = 2 and
// 1,361,650 for 5% more filter time. 2,100,000 selects R = 3 on C194, R = 1 on C217.
constexpr uint32 kBloomChunkEntries = 2100000;
uint32 replay_bloom_chunk_force = 0;   // 0 = size it from kBloomChunkEntries; a test knob
inline uint32 replay_bloom_chunk_env()
{
    // Cached as a clamped uint32, not as an int with -1 meaning "not yet read":
    // REPLAY_BLOOM_CHUNK_RECORDS=-1 makes strtoul return ULONG_MAX, whose (int) cast is -1, so
    // the sentinel never latched and the knob silently meant "default".
    static uint32 env = 0;
    static bool read = false;
    if (!read) {
        read = true;
        const char *e = getenv("REPLAY_BLOOM_CHUNK_RECORDS");
        const unsigned long want = e && *e ? strtoul(e, nullptr, 10) : 0;
        env = (want > 0 && want <= 0xffffUL) ? (uint32)want : 0;
    }
    return env;
}
// True when a fill's size was asked for explicitly, so the cap clamp must not second-guess it.
inline bool replay_bloom_chunk_overridden()
{
    return replay_bloom_chunk_force != 0 || replay_bloom_chunk_env() != 0;
}
inline uint32 replay_bloom_chunk_records(uint32 record_size)
{
    // The in-process knob wins, as in replay_bloom_cap: the synthetic sets it directly.
    if (replay_bloom_chunk_force)
        return replay_bloom_chunk_force;
    if (const uint32 env = replay_bloom_chunk_env())
        return env;
    return record_size ? std::max(1u, kBloomChunkEntries / record_size) : 1u;
}
bool replay_bloom_pass2 = true;                              // the in-kernel second pass
// An independent salt for pass 2, so its aliases are uncorrelated with pass 1's. Both members
// of a pair still share it, because they share the key.
constexpr uint64 kBloomPass2Salt = 0x2545f4914f6cdd1dull;

// A second mixer, so the slice, the seen cell and the two Bloom indices need no shared bit
// budget: h gives the slice and the cell, g gives both Bloom bits.
__host__ __device__ inline uint64 bloom_mix2(uint64 h)
{
    h *= 0xd6e8feb86659fd93ull;
    return h ^ (h >> 32);
}

// Pass 2's mixer. A distinct odd multiplier rather than bloom_mix2's, so that pass 2's cell and
// its two Bloom positions are not a second application of the same multiply-xorshift to a value
// that has just been through it: the XOR with the salt already breaks linearity, and this costs
// nothing on top.
__host__ __device__ inline uint64 bloom_mix_pass2(uint64 h)
{
    h *= 0xbf58476d1ce4e5b9ull;
    return h ^ (h >> 32);
}
// The slice comes from bits [33:26], below the cell's range, not from the top of h. Taking it
// from the top overlapped: the cell is bits [60:34], so a slice field of 4 bits or more
// reached bit 60 and every entry in a slice then shared it, halving the cells reachable
// within a slice for each overlapping bit. That cost selectivity silently -- measured as
// exactly the predicted 2x excess in pass 1's survivors at P = 16, against a fill-squared
// model that matched to 3% at P = 1 through 8 -- and bloom_slice_bits allows up to 8 bits,
// which would have cut the reachable table 32x. It was never a correctness problem, because
// both members of a pair share the whole of h and so agree on every field of it.
__host__ __device__ inline uint32 bloom_slice(uint64 h, uint32 bits)
{
    return bits ? (uint32)((h >> 26) & ((1u << bits) - 1)) : 0u;
}
// bits [60:34]: disjoint from bloom_slice's [33:26], so each slice still spans the whole table
__host__ __device__ inline uint32 bloom_cell(uint64 h, uint32 seen_bits)
{
    return (uint32)((h >> 34) & ((1u << seen_bits) - 1));
}
__host__ __device__ inline uint32 bloom_a(uint64 g) { return (uint32)(g & ((1u << kBloomDupBits) - 1)); }
__host__ __device__ inline uint32 bloom_b(uint64 g)
{
    return (uint32)((g >> kBloomDupBits) & ((1u << kBloomDupBits) - 1));
}
__host__ __device__ inline uint32 bloom_slice_bits(uint32 record_entries, uint32 max_slice)
{
    uint32 bits = 0;
    while ((record_entries >> bits) > max_slice && bits < 8)
        bits++;
    return bits;
}

struct BloomArgs {
    ReplayInput in;
    uint32 num_records, record_size, slice_bits, seen_bits, chunk_records;
    uint32 *seen, *dup, *tids, *count, *tids2, *count2;
    uint64 *surv_h;          // pass 1's hash for each survivor, read by pass 2
    bool pass2, no_clear, gather;
};

// A timing ablation only: REPLAY_BLOOM_NOCLEAR skips the table clears. It does NOT corrupt the
// output -- stale marks only ever add second arrivals, so pass 1 emits a strict superset and
// replay_emit rejects every false pair by exact key -- which is precisely why no compare-bloom
// run would flag a measurement accidentally taken with it set. What it really does is stop the
// filter filtering: the tables saturate and the run came out 9x slower
// (measurements/20261219_cooperative_filter). It prices nothing and is kept only as a record.
inline bool replay_bloom_no_clear()
{
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("REPLAY_BLOOM_NOCLEAR");
        on = env && *env && *env != '0';
    }
    return on != 0;
}

// A timing control, not an ablation: REPLAY_BLOOM_GATHER makes pass 2 recover its hash the
// way it did before surv_h existed, by re-reading the key through a random gather into
// root_array and recomputing replay_hash from scratch. The output stays correct either way,
// because the two paths compute the same h; only the memory traffic differs. It exists to
// price the gather that surv_h removed.
inline bool replay_bloom_gather()
{
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("REPLAY_BLOOM_GATHER");
        on = env && *env && *env != '0';
    }
    return on != 0;
}

// 16-byte stores clear at 1340 GB/s against 1172 for 32-bit ones
// (20261219_cooperative_filter/clear_bench.cu), a free 1.14x on what is 34% of C194's filter
// time. cudaMalloc is 256-byte aligned and both tables are a whole number of uint4s, so the
// vector path always applies here; the scalar tail only guards a future size that is not.
__device__ __forceinline__ void bloom_clear(uint32 *p, uint32 words, uint32 id, uint32 stride)
{
    uint4 *v = reinterpret_cast<uint4 *>(p);
    const uint32 n4 = words / 4;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (uint32 w = id; w < n4; w += stride)
        v[w] = zero;
    for (uint32 w = 4 * n4 + id; w < words; w += stride)
        p[w] = 0u;
}

// The compaction every select phase uses: one atomicAdd a warp, no __shared__, so the kernel
// keeps 6 blocks an SM and the whole 128 KiB L1 for the Bloom.
__device__ __forceinline__ void bloom_append(uint32 *out, uint32 *count, uint32 tid, bool survived,
                                            uint64 *out_h = nullptr, uint64 h = 0)
{
    const uint32 lane = threadIdx.x & 31;
    const uint32 mask = __ballot_sync(0xffffffffu, survived);
    // Only the lanes named in mask may execute __shfl_sync(mask, ...): a lane outside it
    // taking part is undefined, and traps with "an illegal instruction was encountered".
    if (survived) {
        const uint32 leader = (uint32)__ffs((int)mask) - 1;
        uint32 base = 0;
        if (lane == leader)
            base = atomicAdd(count, (uint32)__popc(mask));
        base = __shfl_sync(mask, base, (int)leader);
        const uint32 pos = base + __popc(mask & ((1u << lane) - 1));
        out[pos] = tid;
        if (out_h)
            out_h[pos] = h;
    }
}

// Pass 2's hash for survivor i. The two paths agree bit for bit: h is a 64-bit function of
// (key, record), surv_h holds exactly what pass 1 computed, and replay_group recomputes it from
// the key and the record that tid decodes to. Only the traffic differs, which is the point.
__device__ __forceinline__ uint64 bloom_pass2_hash(const BloomArgs &a, uint32 i, uint32 tid)
{
    if (a.gather) {
        const uint64 key = load_key(a.in.keys, a.in.key_bytes, tid);
        return bloom_mix_pass2(replay_group(a.in, tid, key) ^ kBloomPass2Salt);
    }
    return bloom_mix_pass2(a.surv_h[i] ^ kBloomPass2Salt);
}

__global__ void replay_bloom_select(BloomArgs a)
{
    cg::grid_group grid = cg::this_grid();
    const uint32 stride = gridDim.x * blockDim.x;
    const uint32 id = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32 seen_words = (1u << a.seen_bits) / 32;
    const uint32 slices = 1u << a.slice_bits;

    // One table fill covers a chunk of whole records, or one slice of a record too big for a
    // fill. The two never combine: chunk_records is 1 whenever slice_bits is non-zero. With
    // chunk_records = 1 this is the same work in the same order as before the chunking, so the
    // default path is unchanged.
    //
    // Grouping records is safe for the same reason slicing is. The hash is
    // replay_hash(key, record), so two entries with the same key in *different* records get
    // different hashes and different cells: they cannot be mistaken for a pair, only alias,
    // which adds a false positive and never loses one. A true pair shares key and record, so
    // it shares the hash, so it is in the same chunk and the same cells.
    for (uint32 r0 = 0; r0 < a.num_records; r0 += a.chunk_records) {
        const uint32 rend = min(r0 + a.chunk_records, a.num_records);
        for (uint32 s = 0; s < slices; s++) {
            if (!a.no_clear) {
                bloom_clear(a.seen, seen_words, id, stride);
                bloom_clear(a.dup, 2 * kBloomDupWords, id, stride);
            }
            grid.sync();

            for (uint32 record = r0; record < rend; record++)
            for (uint32 i = id; i < a.record_size; i += stride) {
                const uint32 tid = replay_record_tid(i, record, a.in.entries, a.in.plane);
                const uint64 key = load_key(a.in.keys, a.in.key_bytes, tid);
                if (!key) continue;
                const uint64 h = replay_hash(key, record);
                if (bloom_slice(h, a.slice_bits) != s) continue;
                const uint32 cell = bloom_cell(h, a.seen_bits), bit = 1u << (cell & 31);
                if (atomicOr(&a.seen[cell >> 5], bit) & bit) {
                    const uint64 g = bloom_mix2(h);
                    const uint32 pa = bloom_a(g), pb = bloom_b(g);
                    const uint32 wa = pa >> 5, ba = 1u << (pa & 31);
                    const uint32 wb = kBloomDupWords + (pb >> 5), bb = 1u << (pb & 31);
                    if (!(a.dup[wa] & ba)) atomicOr(&a.dup[wa], ba);
                    if (!(a.dup[wb] & bb)) atomicOr(&a.dup[wb], bb);
                }
            }
            grid.sync();

            // Reads only the 64 KiB Bloom, never seen[]. Plain coherent loads: __ldg promises
            // read-only for the kernel's life and is not invalidated at a grid.sync().
            //
            // Survivors are compacted per warp, not per entry: one atomicAdd a warp instead of
            // one a survivor. With 69.3M survivors on a C217 slice the per-entry form put that
            // many contended atomics on one address and cost more than it saved. The loop is
            // rounded up to a multiple of 32 so every lane of a warp reaches each
            // __ballot_sync; the grid stride is a multiple of 32, so a warp's lanes stay in
            // step. No __shared__, which keeps 6 blocks an SM and the whole 128 KiB L1 for the
            // Bloom.
            const uint32 rounded = (a.record_size + 31u) & ~31u;
            for (uint32 record = r0; record < rend; record++)
            for (uint32 i = id; i < rounded; i += stride) {
                uint32 tid = 0;
                bool survived = false;
                uint64 hh = 0;
                if (i < a.record_size) {
                    tid = replay_record_tid(i, record, a.in.entries, a.in.plane);
                    const uint64 key = load_key(a.in.keys, a.in.key_bytes, tid);
                    if (key) {
                        const uint64 h = replay_hash(key, record);
                        if (bloom_slice(h, a.slice_bits) == s) {
                            const uint64 g = bloom_mix2(h);
                            const uint32 pa = bloom_a(g), pb = bloom_b(g);
                            survived = (a.dup[pa >> 5] & (1u << (pa & 31))) &&
                                       (a.dup[kBloomDupWords + (pb >> 5)] & (1u << (pb & 31)));
                            hh = h;
                        }
                    }
                }
                // Carrying h is what lets pass 2 avoid re-reading root_array: see the note
                // on a.surv_h above.
                bloom_append(a.tids, a.count, tid, survived, a.gather ? nullptr : a.surv_h, hh);
            }
            grid.sync();     // before the next slice or record clears the tables
        }
    }
    if (!a.pass2)
        return;

    // Pass 2: the same filter over pass 1's survivors with an independent salt and mixer,
    // inside the same launch. Records are mixed here, which costs nothing: a pair shares key
    // and record, so it shares pass 1's hash and therefore the cells, and an alias across
    // records can only add a false positive, never lose a pair.
    const uint32 n = *a.count;
    if (n < 2)       // nothing can pair, so skip the clear and both scans
        return;
    if (!a.no_clear) {      // pass 2's clear is part of the ablation too
        bloom_clear(a.seen, seen_words, id, stride);
        bloom_clear(a.dup, 2 * kBloomDupWords, id, stride);
    }
    grid.sync();

    for (uint32 i = id; i < n; i += stride) {
        // Pass 1 already computed replay_hash(key, record) for this survivor and stored it, so
        // pass 2 reads it sequentially out of L2: no random gather into root_array, no
        // (tid % plane) / entries, and one mix instead of four multiplies. It loses nothing,
        // because h is a 64-bit function of (key, record): a true pair shares it exactly, and
        // two entries with different keys shared only the 27-bit cell, never h itself.
        // a.gather is grid-uniform, so the untaken side costs no load.
        const uint64 h = bloom_pass2_hash(a, i, a.gather ? a.tids[i] : 0u);
        const uint32 cell = bloom_cell(h, a.seen_bits), bit = 1u << (cell & 31);
        if (atomicOr(&a.seen[cell >> 5], bit) & bit) {
            const uint64 g = bloom_mix2(h);
            const uint32 pa = bloom_a(g), pb = bloom_b(g);
            const uint32 wa = pa >> 5, ba = 1u << (pa & 31);
            const uint32 wb = kBloomDupWords + (pb >> 5), bb = 1u << (pb & 31);
            if (!(a.dup[wa] & ba)) atomicOr(&a.dup[wa], ba);
            if (!(a.dup[wb] & bb)) atomicOr(&a.dup[wb], bb);
        }
    }
    grid.sync();

    const uint32 rounded2 = (n + 31u) & ~31u;
    for (uint32 i = id; i < rounded2; i += stride) {
        uint32 tid = 0;
        bool survived = false;
        if (i < n) {
            tid = a.tids[i];
            const uint64 h = bloom_pass2_hash(a, i, tid);
            const uint64 g = bloom_mix2(h);
            const uint32 pa = bloom_a(g), pb = bloom_b(g);
            survived = (a.dup[pa >> 5] & (1u << (pa & 31))) &&
                       (a.dup[kBloomDupWords + (pb >> 5)] & (1u << (pb & 31)));
        }
        bloom_append(a.tids2, a.count2, tid, survived);
    }
}

// The cooperative grid: every block must be co-resident, so it is capped by warps, not by
// cudaDevAttrMaxBlocksPerMultiprocessor (measurements/20261219_stage1_record_step/README.md).
// The slice cap decides P, and P doubles the work per step: each slice clears the table and
// scans the record twice, to mark and to select. C217's records are 3,160,247 entries, so a
// cap of 3,000,000 silently ran P = 2 on every one of them.
inline uint32 replay_bloom_cap()
{
    // Only the environment lookup is cached: replay_bloom_slice_entries is a mutable test knob
    // that the synthetic case sets to force P = 4, so it must be read afresh each call.
    static int env_cap = -1;
    if (env_cap < 0) {
        const char *env = getenv("REPLAY_BLOOM_SLICE_ENTRIES");
        const unsigned long want = env ? strtoul(env, nullptr, 10) : 0;
        env_cap = (int)(want > 0 && want <= 0x7fffffffUL ? want : 0);
    }
    // The in-process knob wins, matching replay_bloom_chunk_records. The other order let an
    // exported REPLAY_BLOOM_SLICE_ENTRIES override the synthetic's P = 4 setting, which would
    // have silently turned the only exact-multiset test of hash-range slicing into a duplicate
    // of the chunking arm while still printing "synthetic exact match".
    if (replay_bloom_slice_entries != kBloomMaxSliceEntries)
        return replay_bloom_slice_entries;
    return env_cap ? (uint32)env_cap : replay_bloom_slice_entries;
}

inline uint32 replay_bloom_blocks()
{
    // Computed into a local and published once: the old form stored the full width and only
    // then applied the REPLAY_BLOOM_BLOCKS clamp, so with --lanes 2 the second lane could read
    // 288 between those two steps and defeat the half-grid arm it was set up to measure.
    static uint32 cached = 0;
    if (!cached) {
        int sms = 0, bps = 0;
        S1_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        S1_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, replay_bloom_select, kBloomThreads, 0));
        uint32 blocks = (uint32)(bps * sms);
        // A cooperative launch needs every block co-resident, and the full grid is the whole
        // GPU, so two lanes cannot overlap: the second launch waits for the first to drain.
        // REPLAY_BLOOM_BLOCKS sets the grid explicitly (e.g. half of it, so both lanes fit at
        // once); it is clamped to what the occupancy query allows, since a larger cooperative
        // grid simply fails to launch. Measured: the half grid lost all six rounds at a median
        // of 0.738 (measurements/20261219_cooperative_filter), so the full grid is right.
        if (const char *env = getenv("REPLAY_BLOOM_BLOCKS")) {
            const unsigned long want = strtoul(env, nullptr, 10);
            if (want && want <= blocks)
                blocks = (uint32)want;
        }
        if (!blocks)
            throw std::runtime_error("replay bloom: the filter cannot be launched cooperatively");
        cached = blocks;      // published only once it is final
    }
    return cached;
}

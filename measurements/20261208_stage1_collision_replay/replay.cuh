// Experiment-only CUDA kernels. Included beside the production collision engine.
constexpr uint32 kReplayBucketBits = 16;
constexpr uint32 kReplayBuckets = 1u << kReplayBucketBits;
constexpr uint32 kBucketThreads = 128, kSlotsPerThread = 8;
constexpr uint32 kSortedSlots = kBucketThreads * kSlotsPerThread;
constexpr uint32 kCountWords = (16u << 20) / sizeof(uint32);
constexpr uint32 kCountRecordThreads = 256;
constexpr uint32 kScatterChunk = 1u << 23;

enum class ReplayMode { Packed, Buckets, Counting, CountingFull, CountingBloom, Compare, CompareFull,
                        CompareBloom };
ReplayMode replay_mode = ReplayMode::Packed;
bool replay_tiny = false;

struct ReplayInput {
    const void *keys;
    uint32 key_bytes, entries, plane, size;
    const uint32 *p_of_e;
    const SpecialQ *q;
    const SpecialQHi *q_hi;
};

__host__ __device__ inline uint64 replay_hash(uint64 key, uint32 record)
{
    // Reversible on the key for a fixed q-root record.
    key ^= (uint64)record * 0x9e3779b97f4a7c15ull;
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ull;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebull;
    return key ^ (key >> 31);
}

__device__ inline uint64 replay_group(ReplayInput in, uint32 tid, uint64 key)
{
    return replay_hash(key, (tid % in.plane) / in.entries);
}

__host__ __device__ inline uint32 replay_partition(uint32 hash, uint32 slots)
{
    return (uint32)(((uint64)hash * slots) >> 32);
}

__device__ inline uint32 replay_cell(ReplayInput in, uint32 tid, uint64 key, uint32 cells_per_record)
{
    const uint32 record = (tid % in.plane) / in.entries;
    return record * cells_per_record + replay_partition((uint32)replay_hash(key, record), cells_per_record);
}

__host__ __device__ inline uint32 replay_record_tid(uint32 local, uint32 record, uint32 entries, uint32 plane)
{
    const uint32 first = record * entries;
    return local < entries ? first + local : first + (local / entries) * plane + local % entries;
}

__host__ __device__ inline uint32 replay_full_cell(uint64 key, uint32 record)
{
    return replay_partition((uint32)replay_hash(key, record), kCountWords * 16);
}

__device__ void replay_emit(ReplayInput in, uint32 a, uint32 b, Found *found, uint32 capacity)
{
    const uint64 key = load_key(in.keys, in.key_bytes, a);
    if (key != load_key(in.keys, in.key_bytes, b))
        return;
    uint32 qa, qb, pa, pb;
    entry_q_p(a, in.entries, in.plane, in.p_of_e, qa, pa);
    entry_q_p(b, in.entries, in.plane, in.p_of_e, qb, pb);
    if (qa == qb && gcd32_generic(pa, pb) == 1)
        store_hit_collision(found, capacity, min(pa, pb), max(pa, pb), key_root(key, in.key_bytes),
                            in.q, in.q_hi, qa);
}

__global__ void replay_scatter(ReplayInput in, uint32 first, uint32 end, uint32 cap, uint32 buckets_per_record,
                               uint32 *counts, uint32 *slots)
{
    const uint32 tid = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= end)
        return;
    const uint64 key = load_key(in.keys, in.key_bytes, tid);
    if (!key)
        return;
    const uint32 record = (tid % in.plane) / in.entries;
    const uint32 hash = (uint32)(replay_hash(key, record) >> 32);
    const uint32 bucket = record * buckets_per_record + replay_partition(hash, buckets_per_record);
    const uint32 slot = atomicAdd(counts + bucket, 1);
    if (slot < cap)
        slots[(size_t)bucket * cap + slot] = tid;
}

__global__ void replay_verify_buckets(ReplayInput in, const uint32 *counts, const uint32 *slots,
                                      uint32 cap, Found *found, uint32 found_cap)
{
    const uint32 count = counts[blockIdx.x];
    if (count < 2)
        return;
    slots += (size_t)blockIdx.x * cap;

    if (count > kSortedSlots) {
        // A hot bucket can exceed the block sort's fixed storage. Partition its
        // comparisons by the first member, preserving pairs across all chunks.
        for (uint32 a = threadIdx.x; a < count - 1; a += blockDim.x)
            for (uint32 b = a + 1; b < count; b++)
                replay_emit(in, slots[a], slots[b], found, found_cap);
        return;
    }

    using Sort = cub::BlockRadixSort<uint64, kBucketThreads, kSlotsPerThread, uint32>;
    __shared__ union {
        typename Sort::TempStorage sort;
        struct {
            uint64 groups[kSortedSlots];
            uint32 tids[kSortedSlots];
        } sorted;
    } shared;
    uint64 groups[kSlotsPerThread];
    uint32 tids[kSlotsPerThread];
    for (uint32 i = 0; i < kSlotsPerThread; i++) {
        const uint32 index = threadIdx.x * kSlotsPerThread + i;
        tids[i] = index < count ? slots[index] : UINT32_MAX;
        // Truncating the fingerprint can add comparisons; replay_emit verifies the full key.
        groups[i] = index < count ? replay_group(in, tids[i], load_key(in.keys, in.key_bytes, tids[i])) &
                                    ((1ull << 48) - 1) : (1ull << 48);
    }
    Sort(shared.sort).SortBlockedToStriped(groups, tids, 0, 49);
    __syncthreads();
    for (uint32 i = 0; i < kSlotsPerThread; i++) {
        const uint32 index = threadIdx.x + i * kBucketThreads;
        shared.sorted.groups[index] = groups[i];
        shared.sorted.tids[index] = tids[i];
    }
    __syncthreads();
    for (uint32 a = threadIdx.x; a < count - 1; a += blockDim.x) {
        const uint64 group = shared.sorted.groups[a];
        for (uint32 b = a + 1; b < count && shared.sorted.groups[b] == group; b++)
            replay_emit(in, shared.sorted.tids[a], shared.sorted.tids[b], found, found_cap);
    }
}

__device__ inline void replay_mark(uint32 *words, uint32 cell)
{
    const uint32 seen = 1u << (2 * (cell % 16));
    uint32 *word = words + cell / 16;
    if (atomicOr(word, seen) & seen)
        atomicOr(word, seen << 1);
}

__device__ inline bool replay_repeated(const uint32 *words, uint32 cell)
{
    return words[cell / 16] & (2u << (2 * (cell % 16)));
}

__global__ void replay_count(ReplayInput in, uint32 *words, uint32 cells_per_record)
{
    const uint32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= in.size)
        return;
    const uint64 key = load_key(in.keys, in.key_bytes, tid);
    if (!key)
        return;
    replay_mark(words, replay_cell(in, tid, key, cells_per_record));
}

struct ReplaySurvives {
    ReplayInput in;
    const uint32 *words;
    uint32 cells_per_record;

    __device__ bool operator()(uint32 tid) const
    {
        const uint64 key = load_key(in.keys, in.key_bytes, tid);
        if (!key)
            return false;
        return replay_repeated(words, replay_cell(in, tid, key, cells_per_record));
    }
};

__global__ void replay_count_record(ReplayInput in, uint32 record, uint32 record_size, uint32 *words)
{
    const uint32 local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= record_size)
        return;
    const uint32 tid = replay_record_tid(local, record, in.entries, in.plane);
    const uint64 key = load_key(in.keys, in.key_bytes, tid);
    if (key)
        replay_mark(words, replay_full_cell(key, record));
}

__global__ void replay_select_record(ReplayInput in, uint32 record, uint32 record_size, const uint32 *words,
                                     uint32 *tids, uint32 *count)
{
    const uint32 local = blockIdx.x * blockDim.x + threadIdx.x;
    uint32 tid = 0, selected = 0;
    if (local < record_size) {
        tid = replay_record_tid(local, record, in.entries, in.plane);
        const uint64 key = load_key(in.keys, in.key_bytes, tid);
        selected = key && replay_repeated(words, replay_full_cell(key, record));
    }

    using Scan = cub::BlockScan<uint32, kCountRecordThreads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ uint32 base;
    uint32 rank, total;
    Scan(scan).ExclusiveSum(selected, rank, total);
    if (!total)
        return;
    if (threadIdx.x == 0)
        base = atomicAdd(count, total);
    __syncthreads();
    if (selected)
        tids[base + rank] = tid;
}

__global__ void replay_candidate_groups(ReplayInput in, const uint32 *tids, uint32 count, uint64 *groups)
{
    const uint32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        groups[i] = replay_group(in, tids[i], load_key(in.keys, in.key_bytes, tids[i]));
}

__global__ void replay_emit_grouped(ReplayInput in, const uint64 *groups, const uint32 *tids, uint32 count,
                                    Found *found, uint32 found_cap)
{
    const uint32 a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= count)
        return;
    for (uint32 b = a + 1; b < count && groups[b] == groups[a]; b++)
        replay_emit(in, tids[a], tids[b], found, found_cap);
}

bool found_less(const Found &a, const Found &b)
{
    return std::tie(a.q, a.qroot_hi, a.qroot, a.offset, a.p1, a.p2) <
           std::tie(b.q, b.qroot_hi, b.qroot, b.offset, b.p1, b.p2);
}

void require_same(std::vector<Found> a, std::vector<Found> b, const char *which)
{
    std::sort(a.begin(), a.end(), found_less);
    std::sort(b.begin(), b.end(), found_less);
    if (a.size() != b.size() || !std::equal(a.begin(), a.end(), b.begin(), [](const Found &x, const Found &y) {
            return !found_less(x, y) && !found_less(y, x);
        }))
        throw std::runtime_error(std::string(which) + ": differs from the packed collision multiset (" +
                                 std::to_string(a.size()) + " versus " + std::to_string(b.size()) + ")");
}

#include "bloom.cuh"

struct ReplayScratch {
    DevBuf<uint32> counts, slots, tids, sorted_tids, count, dup, tids2, count2;
    DevBuf<uint64> surv_h;        // pass 1's hash a survivor, 8 bytes an element
    DevBuf<uint64> groups, sorted_groups;
    DevBuf<unsigned char> select, sort, reduce;
    DevBuf<Found> found;
    uint32 bucket_cap = 0;
    uint32 found_cap = 0;
    uint64 bucket_grows = 0, found_grows = 0, survivors = 0;
    uint32 peak_survivors = 0;
    // Pass 1's survivor count. select_bloom swaps the buffer handles so the shared tail sees
    // pass 2's output, which leaves pass 1's counter reachable only through count2; without
    // this it is invisible, and it is the number that sizes tids and surv_h.
    const uint32 *pass1_count_dev = nullptr;
    uint64 pass1_survivors = 0;
    uint32 pass1_peak = 0;
    size_t peak_bytes = 0;

    size_t bytes() const
    {
        return 4 * (counts.n + slots.n + tids.n + sorted_tids.n + count.n + dup.n + tids2.n +
                    count2.n) + 8 * surv_h.n +
               8 * (groups.n + sorted_groups.n) + select.n + sort.n + reduce.n + sizeof(Found) * found.n;
    }

    uint32 buckets(ReplayInput in, Engine &waiter, cudaStream_t stream)
    {
        const uint32 records = in.plane / in.entries;
        const uint32 bins_per_record = (kReplayBuckets + records - 1) / records;
        const uint32 bins = bins_per_record * records;
        counts.reserve(bins);
        count.reserve(1);
        size_t reduce_bytes = 0;
        S1_CHECK(cub::DeviceReduce::Max(nullptr, reduce_bytes, counts.p, count.p, bins, stream));
        reduce.reserve(reduce_bytes);
        if (!bucket_cap) {
            const uint32 mean = (in.size + bins - 1) / bins;
            bucket_cap = replay_tiny ? 1 : mean + 6 * (uint32)sqrt(mean + 1.0) + 32;
        }
        for (;;) {
            slots.reserve((size_t)bins * bucket_cap);
            S1_CHECK(cudaMemsetAsync(counts.p, 0, bins * sizeof(uint32), stream));
            const uint32 chunk = replay_tiny ? 3 : kScatterChunk;
            for (uint32 first = 0; first < in.size; first += chunk) {
                const uint32 end = std::min(first + chunk, in.size);
                replay_scatter<<<(end - first + 255) / 256, 256, 0, stream>>>(
                    in, first, end, bucket_cap, bins_per_record, counts.p, slots.p);
            }
            S1_CHECK(cudaGetLastError());
            S1_CHECK(cub::DeviceReduce::Max(reduce.p, reduce_bytes, counts.p, count.p, bins, stream));
            S1_CHECK(cudaMemcpyAsync(waiter.h, count.p, sizeof(uint32), cudaMemcpyDeviceToHost, stream));
            waiter.wait(stream);
            const uint32 maximum = waiter.h[0];
            if (maximum <= bucket_cap)
                return bins;
            bucket_grows++;
            bucket_cap = maximum + maximum / 8 + 16;
        }
    }

    void select_split(ReplayInput in, cudaStream_t stream)
    {
        const uint32 cells_per_record = (kCountWords / (in.plane / in.entries)) * 16;
        S1_CHECK(cudaMemsetAsync(counts.p, 0, kCountWords * sizeof(uint32), stream));
        replay_count<<<(in.size + 255) / 256, 256, 0, stream>>>(in, counts.p, cells_per_record);
        S1_CHECK(cudaGetLastError());
        const auto start = thrust::counting_iterator<uint32>(0);
        const ReplaySurvives survivor{in, counts.p, cells_per_record};
        size_t select_bytes = 0;
        S1_CHECK(cub::DeviceSelect::If(nullptr, select_bytes, start, tids.p, count.p, in.size, survivor, stream));
        select.reserve(select_bytes);
        S1_CHECK(cub::DeviceSelect::If(select.p, select_bytes, start, tids.p, count.p, in.size, survivor, stream));
    }

    void select_full(ReplayInput in, cudaStream_t stream)
    {
        S1_CHECK(cudaMemsetAsync(count.p, 0, sizeof(uint32), stream));
        const uint32 num_records = in.plane / in.entries;
        const uint32 record_size = in.size / num_records;
        const uint32 blocks = (record_size + kCountRecordThreads - 1) / kCountRecordThreads;
        // Every lane reuses one table. Stream order keeps each selection ahead of
        // the next record's clear. All planes of the record share the cleared table.
        for (uint32 record = 0; record < num_records; record++) {
            S1_CHECK(cudaMemsetAsync(counts.p, 0, kCountWords * sizeof(uint32), stream));
            replay_count_record<<<blocks, kCountRecordThreads, 0, stream>>>(in, record, record_size, counts.p);
            S1_CHECK(cudaGetLastError());
            replay_select_record<<<blocks, kCountRecordThreads, 0, stream>>>(
                in, record, record_size, counts.p, tids.p, count.p);
            S1_CHECK(cudaGetLastError());
        }
    }

    // One cooperative launch for the whole batch: the clear, mark and select of every
    // record and hash slice, with grid.sync() where select_full needs a kernel boundary.
    void select_bloom(ReplayInput in, cudaStream_t stream)
    {
        // counting() sized counts[] for the old 16 MiB select pass; a larger seen[] needs more.
        counts.reserve((1u << replay_bloom_seen_bits()) / 32);
        dup.reserve(2 * kBloomDupWords);
        count2.reserve(1);
        surv_h.reserve(in.size);
        if (replay_bloom_pass2)
            tids2.reserve(in.size);
        S1_CHECK(cudaMemsetAsync(count.p, 0, sizeof(uint32), stream));
        S1_CHECK(cudaMemsetAsync(count2.p, 0, sizeof(uint32), stream));
        const uint32 num_records = in.plane / in.entries;
        const uint32 record_size = in.size / num_records;
        const uint32 dbg_bits = bloom_slice_bits(record_size, replay_bloom_cap());
        // Chunking and slicing are exclusive: a record that needs more than one fill cannot
        // share one with its neighbours.
        //
        // The invariant the two numbers must satisfy together, which nothing else enforces:
        // a fill holds chunk * record_size entries, and that product is what the cap bounds,
        // but bloom_slice_bits only ever sees record_size. The automatic sizing cannot break
        // it, since kBloomChunkEntries is below kBloomMaxSliceEntries and so a fill is at most
        // max(record_size, kBloomChunkEntries); an explicit REPLAY_BLOOM_CHUNK_RECORDS can,
        // and the C172 sweep deliberately ran R = 14 at a 4,155,802 fill against a 4,000,000
        // cap. The clamp therefore applies to the automatic value only, and the override is
        // left alone so a sweep can still walk past the cap on purpose.
        uint32 chunk = dbg_bits ? 1u
                                : std::min(num_records, replay_bloom_chunk_records(record_size));
        if (!replay_bloom_chunk_overridden())
            while (chunk > 1 && (uint64)chunk * record_size > replay_bloom_cap())
                chunk--;
        if (getenv("REPLAY_BLOOM_DEBUG")) {
            static uint32 shown = 0;
            if (shown < 3) {
                shown++;
                fprintf(stderr, "bloom: entries=%u plane=%u size=%zu num_records=%u "
                                "record_size=%u cap=%u slice_bits=%u P=%u seen_bits=%u "
                                "chunk_records=%u fill_entries=%u\n",
                        in.entries, in.plane, (size_t)in.size, num_records, record_size,
                        replay_bloom_cap(), dbg_bits, 1u << dbg_bits, replay_bloom_seen_bits(),
                        chunk, chunk * (record_size >> dbg_bits));
            }
        }
        BloomArgs a{in, num_records, record_size, dbg_bits, replay_bloom_seen_bits(), chunk,
                    counts.p, dup.p, tids.p, count.p, tids2.p, count2.p, surv_h.p,
                    replay_bloom_pass2, replay_bloom_no_clear(), replay_bloom_gather()};
        void *args[] = {&a};
        S1_CHECK(cudaLaunchCooperativeKernel((void *)replay_bloom_select, dim3(replay_bloom_blocks()),
                                            dim3(kBloomThreads), args, 0, stream));
        // Pass 2 wrote its survivors to the second pair of buffers; swapping the handles hands
        // them to the shared sort-and-emit tail without copying up to 277 MB of indices.
        if (replay_bloom_pass2) {
            std::swap(tids.p, tids2.p);
            std::swap(tids.n, tids2.n);
            std::swap(count.p, count2.p);
            std::swap(count.n, count2.n);
            pass1_count_dev = count2.p;   // after the swap this is pass 1's counter
        } else {
            // Must be cleared, not left stale: without pass 2 there is no swap, count.p
            // already holds pass 1's number, and a pointer left over from an earlier
            // pass-2 batch would make bloom_pass1_survivors read a buffer nobody wrote.
            pass1_count_dev = nullptr;
        }
    }

    uint32 counting(ReplayInput in, Engine &waiter, cudaStream_t stream, ReplayMode mode)
    {
        counts.reserve(kCountWords);
        count.reserve(1);
        tids.reserve(in.size); // Every entry can survive, and is appended at most once.
        if (mode == ReplayMode::CountingBloom)
            select_bloom(in, stream);
        else if (mode == ReplayMode::CountingFull)
            select_full(in, stream);
        else
            select_split(in, stream);

        S1_CHECK(cudaMemcpyAsync(waiter.h, count.p, sizeof(uint32), cudaMemcpyDeviceToHost, stream));
        waiter.wait(stream);
        const uint32 n = waiter.h[0];
        survivors += n;
        peak_survivors = std::max(n, peak_survivors);
        if (pass1_count_dev) {
            // The stream is idle here, so a blocking 4-byte copy costs a few microseconds once
            // a batch. Instrumentation only.
            uint32 first_pass = 0;
            S1_CHECK(cudaMemcpy(&first_pass, pass1_count_dev, sizeof(uint32), cudaMemcpyDeviceToHost));
            pass1_survivors += first_pass;
            pass1_peak = std::max(first_pass, pass1_peak);
        }
        if (n < 2)
            return 0;
        sorted_tids.reserve(n);
        groups.reserve(n);
        sorted_groups.reserve(n);
        replay_candidate_groups<<<(n + 255) / 256, 256, 0, stream>>>(in, tids.p, n, groups.p);
        S1_CHECK(cudaGetLastError());
        size_t sort_bytes = 0;
        S1_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, groups.p, sorted_groups.p, tids.p,
                                                sorted_tids.p, n, 0, 64, stream));
        sort.reserve(sort_bytes);
        S1_CHECK(cub::DeviceRadixSort::SortPairs(sort.p, sort_bytes, groups.p, sorted_groups.p, tids.p,
                                                sorted_tids.p, n, 0, 64, stream));
        return n;
    }

    void run(ReplayMode mode, ReplayInput in, Engine &waiter, Found *stage, cudaStream_t stream,
             std::vector<Found> &out, BatchStats &stats)
    {
        S1_CHECK(cudaEventRecord(waiter.ev_start, stream));
        const uint32 n = mode == ReplayMode::Buckets ? buckets(in, waiter, stream) :
            counting(in, waiter, stream, mode);
        if (!found_cap)
            found_cap = replay_tiny ? 2 : 1000;
        found.reserve(found_cap);
        for (;;) {
            S1_CHECK(cudaMemsetAsync(found.p, 0, sizeof(Found), stream));
            if (mode == ReplayMode::Buckets)
                replay_verify_buckets<<<n, kBucketThreads, 0, stream>>>(
                    in, counts.p, slots.p, bucket_cap, found.p, found_cap);
            else if (n)
                replay_emit_grouped<<<(n + 255) / 256, 256, 0, stream>>>(
                    in, sorted_groups.p, sorted_tids.p, n, found.p, found_cap);
            S1_CHECK(cudaGetLastError());
            S1_CHECK(cudaEventRecord(waiter.ev_end, stream));
            const uint32 staged = std::min(63u, found_cap - 1);
            S1_CHECK(cudaMemcpyAsync(stage, found.p, (1 + staged) * sizeof(Found), cudaMemcpyDeviceToHost, stream));
            waiter.wait(stream);
            const uint32 hits = stage[0].p1;
            if (hits >= found_cap) {
                found_grows++;
                found_cap = hits + hits / 4 + 1;
                found.reserve(found_cap);
                continue;
            }
            const uint32 head = std::min(hits, staged);
            out.insert(out.end(), stage + 1, stage + 1 + head);
            if (hits > head) {
                const size_t at = out.size();
                out.resize(at + hits - head);
                S1_CHECK(cudaMemcpyAsync(out.data() + at, found.p + 1 + head, (hits - head) * sizeof(Found),
                                         cudaMemcpyDeviceToHost, stream));
                waiter.wait(stream);
            }
            float ms = 0;
            S1_CHECK(cudaEventElapsedTime(&ms, waiter.ev_start, waiter.ev_end));
            stats.engine_ms = ms;
            peak_bytes = std::max(peak_bytes, bytes());
            return;
        }
    }
};

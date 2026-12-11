#include <chrono>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <tuple>

#include <thrust/iterator/counting_iterator.h>

#include "core/sha256.h"
#include "stage1/coeff.h"
#include "stage1/factory.h"
#include "stage1/trans_short.h"
#include "generated_gpu.cuh"

namespace ps { namespace s1 { namespace {

#include "short_cases.cuh"

void Lane::replay_report()
{
    if (!batches)
        return;
    std::sort(raw_hits.begin(), raw_hits.end(), found_less);
    static_assert(sizeof(Found) == 40 && std::has_unique_object_representations_v<Found>);
    Sha256 hash;
    if (!raw_hits.empty())
        hash.update(raw_hits.data(), raw_hits.size() * sizeof(Found));
    const size_t packed_bytes =
        8 * (engine.arr_a.n + engine.arr_b.n + engine.candidate_keys.n + engine.sorted_keys.n) +
        4 * (engine.candidate_tids.n + engine.sorted_tids.n + engine.bucket_count.n + engine.flags.n +
             engine.max_bucket.n) + engine.cub_max.n + engine.cub_sort.n + sizeof(Found) * found.n;
    const size_t common_bytes = root_array.n + q.n * sizeof(SpecialQ) + qh.n * sizeof(SpecialQHi);
    printf("lane batches=%llu entries=%llu wide=%llu multi_plane=%llu repeated_q=%llu hits=%zu sha256=%s "
           "engine_ms=%.6f common_bytes=%zu packed_bytes=%zu bucket_bytes=%zu counting_bytes=%zu survivors=%llu "
           "peak_survivors=%u packed_grows=%llu,%llu,%llu packed_hash_cuts=%llu bucket_grows=%llu "
           "bucket_found_grows=%llu counting_found_grows=%llu "
           "full_count_bytes=%zu full_survivors=%llu full_peak_survivors=%u full_found_grows=%llu\n",
           (unsigned long long)batches, (unsigned long long)entries, (unsigned long long)wide,
           (unsigned long long)multi_plane, (unsigned long long)repeated_q, raw_hits.size(), hash.hex().c_str(),
           engine_ms, common_bytes, packed_bytes, buckets.peak_bytes, counting.peak_bytes,
           (unsigned long long)counting.survivors, counting.peak_survivors,
           (unsigned long long)packed_bucket_grows, (unsigned long long)packed_candidate_grows,
           (unsigned long long)packed_found_grows, (unsigned long long)packed_hash_cuts,
           (unsigned long long)buckets.bucket_grows, (unsigned long long)buckets.found_grows,
           (unsigned long long)counting.found_grows, counting_full.peak_bytes,
           (unsigned long long)counting_full.survivors, counting_full.peak_survivors,
           (unsigned long long)counting_full.found_grows);
    for (const auto &shape : q_groups)
        printf("q_groups count=%u batches=%llu\n", shape.first, (unsigned long long)shape.second);
    if (short_mode != ShortMode::Disabled)
        printf("short_batches count=%llu\n", (unsigned long long)short_batches);
}

void synthetic(bool host_only)
{
    constexpr uint32 entries = 9, records = 3, planes = 3, plane = entries * records;
    const SpecialQ q[] = {{4294967311ull, 128849019105ull, 123}, {4294967311ull, 128849019105ull, 456},
                          {4294967321ull, 214748365425ull, 789}};
    const SpecialQHi hi[] = {{1, 1}, {1, 0}, {1, 1}};
    const uint32 p[entries] = {5, 7, 5, 11, 13, 15, 19, 23, 29};
    int64_t keys[plane * planes] = {};
    // Same key across roots of one numerical q, across planes and across scatter chunks.
    for (uint32 i : {0u, 2u, 3u, 5u, 9u, 13u, plane + 1, 2 * plane + 2, 2 * plane + 4})
        keys[i] = -1234;
    keys[19] = keys[2 * plane + 21] = 73;
    // The split table aliases all three keys in record 2. With the full table
    // only 64881043 aliases 73, and record 1's singleton aliases record 0's
    // repeated key. Failing to clear between records would retain that singleton.
    constexpr uint32 cells_per_record = (kCountWords / records) * 16;
    keys[20] = 7316081;
    keys[22] = 64881043;
    keys[12] = 77599664;
    if (replay_partition((uint32)replay_hash(73, 2), cells_per_record) !=
            replay_partition((uint32)replay_hash(keys[20], 2), cells_per_record) ||
        replay_full_cell(73, 2) == replay_full_cell(keys[20], 2) ||
        replay_full_cell(73, 2) != replay_full_cell(keys[22], 2) ||
        replay_full_cell(keys[0], 0) != replay_full_cell(keys[12], 1))
        throw std::runtime_error("synthetic filter aliases changed");

    for (uint32 record = 0; record < records; record++)
        for (uint32 offset_plane = 0; offset_plane < planes; offset_plane++)
            for (uint32 entry = 0; entry < entries; entry++)
                if (replay_record_tid(offset_plane * entries + entry, record, entries, plane) !=
                    offset_plane * plane + record * entries + entry)
                    throw std::runtime_error("synthetic record indexing changed");

    std::vector<Found> expected;
    uint32 full_survivors = 0;
    for (uint32 a = 0; a < plane * planes; a++) {
        if (!keys[a])
            continue;
        bool survives = false;
        const uint32 qa = a % plane / entries;
        for (uint32 b = 0; b < plane * planes; b++) {
            if (a == b || !keys[b] || qa != b % plane / entries)
                continue;
            survives |= replay_full_cell(keys[a], qa) == replay_full_cell(keys[b], qa);
            const uint32 pa = p[a % entries], pb = p[b % entries];
            if (a < b && keys[a] == keys[b] && std::gcd(pa, pb) == 1)
                expected.push_back({std::min(pa, pb), std::max(pa, pb), q[qa].p,
                                    q[qa].root_lo, hi[qa].root_hi, keys[a]});
        }
        full_survivors += survives;
    }
    if (expected.size() != 17 || full_survivors != 12)
        throw std::runtime_error("synthetic CPU expectations changed");
    if (host_only) {
        printf("host synthetic: %zu exact pairs, %u full-table survivors\n", expected.size(), full_survivors);
        return;
    }

    replay_tiny = true;
    replay_mode = ReplayMode::Compare;
    Stage1GpuOptions options;
    options.max_entries32 = options.max_entries64 = plane * planes;
    options.caps = EngineCaps{2, 2, 1, 1, 6};
    Lane lane(options);
    lane.q.reserve(records);
    lane.qh.reserve(records);
    DevBuf<uint32> progressions;
    progressions.reserve(entries);
    S1_CHECK(cudaMemcpy(lane.q.p, q, sizeof(q), cudaMemcpyHostToDevice));
    S1_CHECK(cudaMemcpy(lane.qh.p, hi, sizeof(hi), cudaMemcpyHostToDevice));
    S1_CHECK(cudaMemcpy(progressions.p, p, sizeof(p), cudaMemcpyHostToDevice));
    S1_CHECK(cudaMemcpy(lane.root_array.p, keys, sizeof(keys), cudaMemcpyHostToDevice));
    Batch b;
    b.q_hi = hi;
    b.num_specialq = records;
    b.num_q = 2;
    b.num_aprog_vals = planes;
    b.key_bits = 50;
    const ReplayInput in{lane.root_array.p, sizeof(keys[0]), entries, plane, plane * planes, progressions.p,
                         lane.q.p, lane.qh.p};
    BatchStats stats;
    std::vector<Found> found;
    replay_dispatch(lane, in, b, found, stats);
    require_same(expected, found, "synthetic packed path");
    std::vector<Found> full;
    BatchStats full_stats;
    lane.counting_full.run(ReplayMode::CountingFull, in, lane.engine, lane.stage, lane.stream, full, full_stats);
    require_same(expected, full, "synthetic counting per record");
    if (!stats.bucket_grows || !stats.candidate_grows || !stats.found_grows || !stats.hash_cuts ||
        !lane.buckets.bucket_grows || !lane.buckets.found_grows || !lane.counting.found_grows ||
        lane.counting.survivors != 13 || !lane.counting_full.found_grows ||
        lane.counting_full.survivors != full_survivors)
        throw std::runtime_error("synthetic input did not exercise all expected capacity and filter paths");
    printf("synthetic exact match: %zu pairs, %u full-table survivors\n", found.size(), full_survivors);
}

struct ShapeSurvey : CollisionBackend {
    std::map<uint32, uint64> counts;
    void begin_coefficient(const std::vector<const PGroup *> &, bool, uint32) override {}
    void run_batch(unsigned, const Batch &batch, std::vector<Found> &, BatchStats &) override
    {
        counts[batch.num_q]++;
    }
    const char *name() const override { return "shape survey"; }
};

int run_replay(int argc, char **argv)
{
    if (argc == 2) {
        const std::string command = argv[1];
        if (command == "synthetic" || command == "host-synthetic") {
            synthetic(command == "host-synthetic");
            return 0;
        }
        if (command == "short-gpu-test" || command == "short-host-test") {
            check_short_transform(command == "short-gpu-test");
            return 0;
        }
    }
    if (argc != 8 && argc != 9)
        throw std::runtime_error("usage: replay MODE LANES N COEFFICIENT NORM QMIN QMAX [APROG]");
    const std::string mode = argv[1];
    if (mode == "packed") replay_mode = ReplayMode::Packed;
    else if (mode == "bucket") replay_mode = ReplayMode::Buckets;
    else if (mode == "count") replay_mode = ReplayMode::Counting;
    else if (mode == "count-full") replay_mode = ReplayMode::CountingFull;
    else if (mode == "compare") replay_mode = ReplayMode::Compare;
    else if (mode == "compare-full") replay_mode = ReplayMode::CompareFull;
    else if (mode == "short") short_mode = ShortMode::Enabled;
    else if (mode == "short-check") short_mode = ShortMode::Verify;
    else if (mode != "survey") throw std::runtime_error("unknown replay mode: " + mode);
    Stage1GpuOptions options;
    options.lanes = std::stoul(argv[2]);
    Mpz n;
    Coeff coefficient;
    if (!n.set_str(argv[3]) || !coefficient.high_coeff.set_str(argv[4]))
        throw std::runtime_error("invalid N or coefficient");
    SearchOptions search;
    search.stage1_norm = std::stod(argv[5]);
    if (search.stage1_norm == 0)
        search.stage1_norm = default_stage1_norm(n);
    search.qmin = std::stoull(argv[6]);
    search.qmax = std::stoull(argv[7]);
    if (argc == 9)
        search.aprog = std::stoul(argv[8]);
    coeff_bounds(coefficient, n, search.stage1_norm);
    CoeffResult result;
    if (mode == "survey") {
        ShapeSurvey survey;
        search_coefficient(n, coefficient, survey, search, result, stderr);
        for (const auto &shape : survey.counts)
            printf("q_groups count=%u batches=%llu\n", shape.first, (unsigned long long)shape.second);
        printf("survey q_roots=%llu batches=%llu\n", (unsigned long long)result.qroots_done,
               (unsigned long long)result.batches);
        return 0;
    }
    const auto start = std::chrono::system_clock::now();
    auto gpu = open_stage1_gpu(options);
    if (!gpu.backend || gpu.lanes != options.lanes)
        throw std::runtime_error("GPU lanes unavailable: " + gpu.why);
    printf("mode=%s lanes=%u device=%s\n", mode.c_str(), gpu.lanes, gpu.device.c_str());
    search_coefficient(n, coefficient, *gpu.backend, search, result, stderr);
    gpu.backend.reset();
    std::sort(result.records.begin(), result.records.end());
    Sha256 hash;
    for (const auto &record : result.records)
        hash.update(record);
    printf("result q_roots=%llu collisions=%llu polys=%zu hit_sha256=%s wall=%.6f\n",
           (unsigned long long)result.qroots_done, (unsigned long long)result.found, result.records.size(),
           hash.hex().c_str(), std::chrono::duration<double>(std::chrono::system_clock::now() - start).count());
    return 0;
}

}}} // namespace ps::s1

int main(int argc, char **argv)
{
    try {
        return ps::s1::run_replay(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}

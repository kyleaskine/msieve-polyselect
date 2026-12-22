#!/usr/bin/env python3
"""Build an instrumented copy of stage1_gpu.cu for the experiment."""
import sys
from pathlib import Path


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"could not locate the unique stage 1 anchor {old!r}")
    return source.replace(old, new)


def main():
    source = Path("src/stage1/stage1_gpu.cu").read_text()
    # The measured packed arm uses the general transform. Let the harness
    # select the short kernel explicitly even after production enables it.
    # Production dropped the `wide &&` gate on 2026-12-19 (commit a52c481, the narrow-q short
    # instances), so accept either spelling rather than breaking on the older one.
    use_short = "const bool use_short_q = pp_is_64_ && b.num_q >= 1 && b.num_q <= kShortQGroups;"
    if use_short not in source:
        use_short = "const bool use_short_q = wide && pp_is_64_ && b.num_q >= 1 && b.num_q <= kShortQGroups;"
    source = once(source, use_short, "const bool use_short_q = false;")
    start = source.index("        Engine &engine = L.engine;")
    end = source.index('\n    }\n\n    const char *name()', start)
    packed = source[start:end]
    for old, new in (
        ("b.num_specialq * num_entries_", "input.plane"),
        ("num_entries_", "input.entries"),
        ("p_of_e_.p", "input.p_of_e"),
        ("L.root_array.p", "input.keys"),
        ("L.q.p, qh", "input.q, input.q_hi"),
    ):
        packed = packed.replace(old, new)
    source = source[:start] + """        const ReplayInput input{L.root_array.p, root_bytes, num_entries_,
                                b.num_specialq * num_entries_, n, p_of_e_.p, L.q.p, qh};
        replay_dispatch(L, input, b, out, st);""" + source[end:]
    # The system headers go in at the top of the file, before `namespace ps { namespace s1 {`
    # and the anonymous namespace inside it. Injected at the `struct Lane {` anchor instead,
    # the whole of Cooperative Groups is declared as ps::s1::{anonymous}::cooperative_groups,
    # which compiles today only because thrust and cub have already satisfied its libcu++
    # dependencies at global scope. The project headers below stay at the Lane anchor: they
    # are the harness's own code and belong in that namespace.
    source = once(source, "#include <cub/cub.cuh>",
        '#include <cub/cub.cuh>\n#include <cooperative_groups.h>\n#include <cstdlib>\n#include <algorithm>')
    source = once(source, "struct Lane {", 'namespace cg = cooperative_groups;\n'
        '#include "replay.cuh"\n#include "short_transform.cuh"\n\nstruct Lane {')
    source = once(source, "    Engine engine;", """    Engine engine;
    ReplayScratch buckets, counting, counting_full, counting_bloom;
    DevBuf<unsigned char> short_check;
    DevBuf<uint32> short_bad;
    std::map<uint32, uint64> q_groups;
    uint64 short_batches = 0;
    std::vector<Found> raw_hits;
    uint64_t batches = 0, entries = 0, wide = 0, multi_plane = 0, repeated_q = 0;
    uint64_t packed_bucket_grows = 0, packed_candidate_grows = 0, packed_found_grows = 0;
    uint64_t packed_hash_cuts = 0;
    double engine_ms = 0;""")
    source = once(source, "    ~Lane() { release(); }", """    ~Lane() { replay_report(); release(); }
    void replay_report();""")
    source = once(source, "        uint32_t j = 0;\n        for (DevGroup &g : dev_groups_) {", """
        L.q_groups[b.num_q]++;
        const bool use_short = short_mode != ShortMode::Disabled && pp_is_64_ && b.num_q >= 1 && b.num_q <= 3;
        const bool verify_short = use_short && short_mode == ShortMode::Verify;
        ShortQGroups groups{};
        if (use_short) {
            L.short_batches++;
            groups = short_groups(b);
        }
        if (verify_short) {
            L.short_check.reserve((size_t)n * root_bytes);
            if (b.num_aprog_vals > 1)
                S1_CHECK(cudaMemsetAsync(L.short_check.p, 0, (size_t)n * root_bytes, stream));
        }
        uint32_t j = 0;
        for (DevGroup &g : dev_groups_) {""")
    source = once(source, "            /* the wide instances only for a batch with high words */", """
            if (use_short) {
                const auto kernel = b.num_q == 1 ? (wide ? k_trans_pp64_short<1, true> : k_trans_pp64_short<1, false>) :
                                    b.num_q == 2 ? (wide ? k_trans_pp64_short<2, true> : k_trans_pp64_short<2, false>) :
                                                   (wide ? k_trans_pp64_short<3, true> : k_trans_pp64_short<3, false>);
                auto *output = (int64_t *)(verify_short ? L.short_check.p : L.root_array.p);
                kernel<<<grid, block, 0, stream>>>(g.p.p, g.num_p, (const uint64_t *)g.roots.p, g.num_roots,
                    output + j, L.q.p, qh, groups, b.num_specialq, size_y, num_entries_,
                    b.num_aprog_vals, b.quarter_offset);
                S1_CHECK(cudaGetLastError());
                if (!verify_short) {
                    j += g.num_p * g.num_roots;
                    continue;
                }
            }
            /* the wide instances only for a batch with high words */""")
    source = once(source, "        const ReplayInput input{L.root_array.p", """
        if (verify_short) {
            L.short_bad.reserve(1);
            S1_CHECK(cudaMemsetAsync(L.short_bad.p, 0xff, sizeof(uint32), stream));
            compare_short_keys<<<(n + 255) / 256, 256, 0, stream>>>(
                (const uint64 *)L.root_array.p, (const uint64 *)L.short_check.p, n, L.short_bad.p);
            S1_CHECK(cudaGetLastError());
            S1_CHECK(cudaMemcpyAsync(L.engine.h, L.short_bad.p, sizeof(uint32), cudaMemcpyDeviceToHost, stream));
            L.engine.wait(stream);
            if (L.engine.h[0] != UINT32_MAX)
                throw std::runtime_error("short transform differs at entry " + std::to_string(L.engine.h[0]));
        }
        const ReplayInput input{L.root_array.p""")
    dispatch = """
void replay_packed(Lane &L, ReplayInput input, const Batch &b, std::vector<Found> &out, BatchStats &st)
{
    const uint32 n = input.size, root_bytes = input.key_bytes;
    const cudaStream_t stream = L.stream;
""" + "\n".join(line[4:] for line in packed.splitlines()) + """
}

void replay_dispatch(Lane &L, ReplayInput input, const Batch &b, std::vector<Found> &out, BatchStats &st)
{
    const size_t first = out.size();
    if (replay_mode == ReplayMode::Buckets)
        L.buckets.run(replay_mode, input, L.engine, L.stage, L.stream, out, st);
    else if (replay_mode == ReplayMode::Counting)
        L.counting.run(replay_mode, input, L.engine, L.stage, L.stream, out, st);
    else if (replay_mode == ReplayMode::CountingFull)
        L.counting_full.run(replay_mode, input, L.engine, L.stage, L.stream, out, st);
    else if (replay_mode == ReplayMode::CountingBloom)
        L.counting_bloom.run(replay_mode, input, L.engine, L.stage, L.stream, out, st);
    else
        replay_packed(L, input, b, out, st);
    if (replay_mode == ReplayMode::Compare || replay_mode == ReplayMode::CompareFull ||
        replay_mode == ReplayMode::CompareBloom) {
        const std::vector<Found> packed(out.begin() + first, out.end());
        std::vector<Found> other;
        BatchStats ignored;
        if (replay_mode == ReplayMode::CompareBloom) {
            L.counting_bloom.run(ReplayMode::CountingBloom, input, L.engine, L.stage, L.stream, other,
                                 ignored);
            require_same(packed, other, "cooperative bloom");
        } else if (replay_mode == ReplayMode::CompareFull) {
            L.counting_full.run(ReplayMode::CountingFull, input, L.engine, L.stage, L.stream, other, ignored);
            require_same(packed, other, "counting per record");
        } else {
            L.buckets.run(ReplayMode::Buckets, input, L.engine, L.stage, L.stream, other, ignored);
            require_same(packed, other, "buckets");
            other.clear();
            L.counting.run(ReplayMode::Counting, input, L.engine, L.stage, L.stream, other, ignored);
            require_same(packed, other, "counting");
        }
    }
    L.raw_hits.insert(L.raw_hits.end(), out.begin() + first, out.end());
    L.batches++;
    L.entries += input.size;
    L.wide += b.q_hi != nullptr;
    L.multi_plane += b.num_aprog_vals > 1;
    L.repeated_q += b.num_q < b.num_specialq;
    L.packed_bucket_grows += st.bucket_grows;
    L.packed_candidate_grows += st.candidate_grows;
    L.packed_found_grows += st.found_grows;
    L.packed_hash_cuts += st.hash_cuts;
    L.engine_ms += st.engine_ms;
}

"""
    source = once(source, "class GpuBackend :", dispatch + "class GpuBackend :")
    Path(sys.argv[1]).write_text(source)


if __name__ == "__main__":
    main()

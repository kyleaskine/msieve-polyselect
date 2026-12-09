/* Short pp64/r64 batches, with the prefix products kept in scalar registers.
 * The GPU selects these transforms for batches with high q words and up to
 * three consecutive q groups. See trans.h for the root-buffer layout. */
#pragma once

#include <stdexcept>

#include "stage1/trans.h"

namespace ps { namespace s1 {

inline constexpr uint32_t kShortQGroups = 3;

struct ShortQGroups {
    uint32_t end[kShortQGroups];
};

inline ShortQGroups short_q_groups(const SpecialQ *q, uint32_t records, uint32_t distinct)
{
    ShortQGroups groups{};
    uint32_t n = 0;
    for (uint32_t i = 1; i <= records; i++) {
        if (i == records || q[i - 1].p != q[i].p) {
            if (n == kShortQGroups)
                throw std::logic_error("too many q groups in a short transform batch");
            groups.end[n++] = i;
        }
    }
    if (n != distinct)
        throw std::logic_error("wrong q group count in a short transform batch");
    return groups;
}

struct ShortQRange {
    uint32_t first, end;
};

PS_HD ShortQRange short_q_range(uint32_t first, uint32_t end, uint32_t tile_first, uint32_t tile_end)
{
    return {first < tile_first ? tile_first : first, end < tile_end ? end : tile_end};
}

template <bool Wide>
PS_HD uint64_t short_q_factor(ShortQRange range, uint32_t p, uint64_t pp, const SpecialQ *q,
                              const SpecialQHi *hi, uint64_t &two64)
{
    if (range.first >= range.end || s1_gcd_q<Wide>(p, q[range.first].p) != 1)
        return 0;
    return s1_q_pp<Wide>(q[range.first], hi, range.first, pp, two64);
}

template <bool Wide>
PS_HD void short_q_write(ShortQRange range, uint64_t inverse, uint32_t p_index, uint32_t num_p,
                         const uint64_t *starts, uint32_t num_roots, int64_t *out, const SpecialQ *q,
                         const SpecialQHi *hi, uint64_t pp, uint32_t w, uint64_t &two64,
                         uint64_t positive_end, uint32_t entries, uint32_t planes, uint32_t stride)
{
    if (!inverse) {
        // The caller has cleared every plane when there are multiple planes.
        if (planes == 1)
            for (uint32_t r = range.first; r < range.end; r++)
                for (uint32_t i = 0; i < num_roots; i++)
                    out[r * entries + p_index + i * num_p] = 0;
        return;
    }
    for (uint32_t r = range.first; r < range.end; r++) {
        const uint64_t qroot = s1_q_root<Wide>(q[r], hi, r, pp, two64);
        for (uint32_t i = 0; i < num_roots; i++) {
            const uint32_t p_entry = p_index + i * num_p;
            const uint32_t at = r * entries + p_entry;
            uint64_t value = montmul64(modsub64(starts[p_entry], qroot, pp), inverse, pp, w);
            if (planes == 1) {
                if (value >= positive_end)
                    value -= pp;
                out[at] = (int64_t)value;
            } else {
                value -= pp * (planes / 2);
                for (uint32_t plane = 0; plane < planes; plane++, value += pp)
                    out[at + plane * stride] = (int64_t)value;
            }
        }
    }
}

template <unsigned Groups, bool Wide>
PS_HD void trans_pp64_r64_short(uint32_t p_index, uint32_t tile, const uint32_t *p_list, uint32_t num_p,
                                const uint64_t *starts, uint32_t num_roots, int64_t *out, const SpecialQ *q,
                                const SpecialQHi *hi, ShortQGroups groups, uint32_t records, uint32_t tile_size,
                                uint32_t entries, uint32_t planes, bool quarter)
{
    static_assert(Groups >= 1 && Groups <= kShortQGroups);
    if (p_index >= num_p)
        return;
    const uint32_t first = tile * tile_size;
    if (first >= records)
        return;
    const uint32_t end = first + tile_size < records ? first + tile_size : records;
    const uint32_t p = p_list[p_index];
    const uint64_t pp = (uint64_t)p * p;
    const uint32_t w = montmul32_w((uint32_t)pp);
    uint64_t two64 = ~0ull;

    const ShortQRange a = short_q_range(0, groups.end[0], first, end);
    const ShortQRange b = short_q_range(groups.end[0], groups.end[1], first, end);
    const ShortQRange c = short_q_range(groups.end[1], groups.end[2], first, end);
    const uint64_t qa = short_q_factor<Wide>(a, p, pp, q, hi, two64);
    uint64_t qb = 0, qc = 0, ab = qa, product;
    if constexpr (Groups >= 2) {
        qb = short_q_factor<Wide>(b, p, pp, q, hi, two64);
        if (qb)
            ab = qa ? montmul64(qa, qb, pp, w) : qb;
    }
    product = ab;
    if constexpr (Groups == 3) {
        qc = short_q_factor<Wide>(c, p, pp, q, hi, two64);
        if (qc)
            product = ab ? montmul64(ab, qc, pp, w) : qc;
    }

    // The prefix of k valid factors is scaled by R^(1-k). Scaling the
    // inverse by R and removing factors backward gives R/q² for each group.
    uint64_t inverse = product ? montmul64(modinv64(product, pp), montmul64_r(pp, w), pp, w) : 0;
    uint64_t inv_c = 0, inv_b = 0;
    if constexpr (Groups == 3) {
        if (qc) {
            inv_c = ab ? montmul64(ab, inverse, pp, w) : inverse;
            if (ab)
                inverse = montmul64(inverse, qc, pp, w);
        }
    }
    if constexpr (Groups >= 2) {
        if (qb) {
            inv_b = qa ? montmul64(qa, inverse, pp, w) : inverse;
            if (qa)
                inverse = montmul64(inverse, qb, pp, w);
        }
    }
    const uint64_t positive_end = quarter ? pp - pp / 4 : pp / 2 + 1;
    const uint32_t stride = entries * records;
    short_q_write<Wide>(a, qa ? inverse : 0, p_index, num_p, starts, num_roots, out, q, hi, pp, w, two64,
                        positive_end, entries, planes, stride);
    if constexpr (Groups >= 2)
        short_q_write<Wide>(b, inv_b, p_index, num_p, starts, num_roots, out, q, hi, pp, w, two64,
                            positive_end, entries, planes, stride);
    if constexpr (Groups == 3)
        short_q_write<Wide>(c, inv_c, p_index, num_p, starts, num_roots, out, q, hi, pp, w, two64,
                            positive_end, entries, planes, stride);
}

}} // namespace ps::s1

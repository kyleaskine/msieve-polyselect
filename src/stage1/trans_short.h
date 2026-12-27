/* Short pp64/r64 batches, with the prefix products kept in scalar registers.
 * The GPU selects these transforms for a pp64 batch with up to three
 * consecutive q groups, whether or not it has high q words (the shape is as
 * common below 2^32: measurements/20261209_stage1_short_transform/).
 * See trans.h for the root-buffer layout and the record step. */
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
                              const SpecialQHi *hi, uint32_t w, uint64_t r1, bool coprime, uint64_t &two64)
{
    if (range.first >= range.end || (!coprime && s1_gcd_q<Wide>(p, q[range.first].p) != 1))
        return 0;
#if PS_TRANS_R2
    (void)two64;
    return s1_q_pp_mont<Wide>(q[range.first], hi, range.first, pp, w, r1);
#else
    (void)w;
    (void)r1;
    return s1_q_pp<Wide>(q[range.first], hi, range.first, pp, two64);
#endif
}

/* One q group's records. The group's inverse is fixed, so the record step is trans.h's
   distributed form: one scaled special-q root per record, shared by p's roots, and the
   starts scaled out of the loop when p has a single root or, for NR == 5, when the
   caller has picked the five-root instance. */
template <bool Wide, bool OnePlane, unsigned NR>
PS_HD void short_q_write(ShortQRange range, uint64_t inverse, uint32_t p_index, uint32_t num_p,
                         const uint64_t *starts, uint32_t num_roots, int64_t *out, const SpecialQ *q,
                         const SpecialQHi *hi, uint64_t pp, uint32_t w,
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
    uint64_t ss[NR ? NR : 1] = {0};
    s1_hoist_starts<NR>(ss, starts, p_index, num_p, num_roots, inverse, pp, w);
    for (uint32_t r = range.first; r < range.end; r++) {
        const uint64_t qscaled = s1_q_root_scaled<Wide>(q[r], hi, r, pp, w, inverse);
        if constexpr (NR != 0) {
            PS_UNROLL
            for (uint32_t i = 0; i < NR; i++)
                s1_write_entry<false, OnePlane>(out, nullptr, r * entries + p_index + i * num_p,
                                                modsub64(ss[i], qscaled, pp), 0, pp, positive_end, planes, stride);
        } else if (num_roots == 1) {
            s1_write_entry<false, OnePlane>(out, nullptr, r * entries + p_index, modsub64(ss[0], qscaled, pp), 0, pp,
                                            positive_end, planes, stride);
        } else {
            for (uint32_t i = 0; i < num_roots; i++) {
                const uint32_t p_entry = p_index + i * num_p;
                s1_write_entry<false, OnePlane>(out, nullptr, r * entries + p_entry,
                                                modsub64(montmul64(starts[p_entry], inverse, pp, w), qscaled, pp), 0,
                                                pp, positive_end, planes, stride);
            }
        }
    }
}

template <unsigned Groups, bool Wide, bool OnePlane = false, unsigned NR = 0>
PS_HD void trans_pp64_r64_short(uint32_t p_index, uint32_t tile, const uint32_t *p_list, uint32_t num_p, PpInfo pp_info,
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
    /* dead under PS_TRANS_R2, where short_q_factor does (void)two64: unlike trans.h's,
       this declaration stays unguarded because it is passed by reference to three call
       sites, so guarding it means changing the signature and all of them -- device code,
       for a local __forceinline__ already removes. Arm 1 has no lazy 2^64 cache. */
    uint64_t two64 = ~0ull;
#if PS_TRANS_R2
    /* R^2 mod p^2 for the inversion, and 2^64 mod p^2 for each group's q^2: with at most
       three groups a tile, this per-p setup is what the kernel spends its time on, which
       is why loading R2 rather than computing it matters more here than in trans.h.
       R^2 is read again at the inversion rather than kept in a named local. That was
       tried to save a register and does not: ptxas common-subexpressions the two reads
       back into one live value, and the instances' register counts are identical either
       way (measured 2026-12-26). It is written this way because r1 is the only value the
       q loops need, not because the second read is free. The +8 registers the Wide
       instances pay for this change come from r1 itself, which the first group factor
       needs and so cannot be computed lazily the way arm 0's two64 was. */
    const uint64_t r1 = montmul64(pp_info.r2[p_index], 1u, pp, w);
#else
    const uint64_t r1 = 0;
#endif
    /* see PpInfo: from this index on, p is coprime to every special-q by construction */
    const bool coprime = p_index >= pp_info.coprime_from;

    const ShortQRange a = short_q_range(0, groups.end[0], first, end);
    const ShortQRange b = short_q_range(groups.end[0], groups.end[1], first, end);
    const ShortQRange c = short_q_range(groups.end[1], groups.end[2], first, end);
    const uint64_t qa = short_q_factor<Wide>(a, p, pp, q, hi, w, r1, coprime, two64);
    uint64_t qb = 0, qc = 0, ab = qa, product;
    if constexpr (Groups >= 2) {
        qb = short_q_factor<Wide>(b, p, pp, q, hi, w, r1, coprime, two64);
        if (qb)
            ab = qa ? montmul64(qa, qb, pp, w) : qb;
    }
    product = ab;
    if constexpr (Groups == 3) {
        qc = short_q_factor<Wide>(c, p, pp, q, hi, w, r1, coprime, two64);
        if (qc)
            product = ab ? montmul64(ab, qc, pp, w) : qc;
    }

    // The prefix of k valid factors is scaled by R^(1-k). Scaling the
    // inverse by R and removing factors backward gives R/q² for each group.
/* nested, so that arm 0 keeps montmul64_r inside the ternary exactly as it was: hoisting
   it would make the arm this change is measured against do work it never did */
#if PS_TRANS_HENSEL
#if PS_TRANS_R2
    uint64_t inverse = product ? modinv_pp_mont(product, p, pp, w, pp_info.r2[p_index]) : 0;
#else
    uint64_t inverse = product ? modinv_pp_mont(product, p, pp, w, montmul64_r(pp, w)) : 0;
#endif
#else
#if PS_TRANS_R2
    uint64_t inverse = product ? montmul64(modinv64(product, pp), pp_info.r2[p_index], pp, w) : 0;
#else
    uint64_t inverse = product ? montmul64(modinv64(product, pp), montmul64_r(pp, w), pp, w) : 0;
#endif
#endif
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
    short_q_write<Wide, OnePlane, NR>(a, qa ? inverse : 0, p_index, num_p, starts, num_roots, out, q, hi, pp, w,
                        positive_end, entries, planes, stride);
    if constexpr (Groups >= 2)
        short_q_write<Wide, OnePlane, NR>(b, inv_b, p_index, num_p, starts, num_roots, out, q, hi, pp, w,
                            positive_end, entries, planes, stride);
    if constexpr (Groups == 3)
        short_q_write<Wide, OnePlane, NR>(c, inv_c, p_index, num_p, starts, num_roots, out, q, hi, pp, w,
                            positive_end, entries, planes, stride);
}

}} // namespace ps::s1

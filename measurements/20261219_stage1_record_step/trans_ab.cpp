/* HEAD's pp64 transforms (namespace oldv::s1) against the working tree's (ps::s1) on the
   same inputs: every output slot must be byte-identical. Host only. */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "stage1/trans.h"
#include "stage1/trans_short.h"
#include "trans_old.h"
#include "trans_short_old.h"

using ps::s1::SpecialQ;
using ps::s1::SpecialQHi;
typedef unsigned __int128 u128;

static long cases = 0, slots = 0, nonzero = 0, wide_hi = 0, big_hi = 0, short_runs = 0;
static long one_plane_slots = 0, hoist_slots = 0;

static void fail(const char *what, unsigned long long a, unsigned long long b, uint32_t at)
{
    printf("MISMATCH (%s) at slot %u: old %llu new %llu\n", what, at, a, b);
    exit(1);
}

/* one configuration: num_p progressions, a batch of q records, planes offset planes */
static void one(std::mt19937_64 &rng, bool wide_batch, uint32_t num_roots, uint32_t num_p, uint32_t num_q,
                uint32_t planes, bool quarter, uint32_t tile_size, bool force_noncoprime)
{
    /* p: odd, above 2^16 so p^2 needs 64 bits (and one below, where p^2 < 2^32) */
    std::vector<uint32_t> p(num_p);
    for (uint32_t i = 0; i < num_p; i++) {
        uint32_t v = (uint32_t)(60000 + (rng() % 4000000)) | 1u;
        if (i == 0)
            v = 65535; /* p^2 < 2^32 */
        p[i] = v;
    }
    /* q records: num_q distinct q, consecutive roots per q */
    std::vector<SpecialQ> q;
    std::vector<SpecialQHi> hi;
    for (uint32_t g = 0; g < num_q; g++) {
        uint64_t qv;
        if (force_noncoprime && g == 1)
            qv = p[rng() % num_p]; /* shares a factor with one p */
        else if (wide_batch && (g % 2) == 0)
            /* above 2^32 (high words), and sometimes far above, where the root's high
               word passes 3 and takes the doubling ladder */
            qv = (rng() % 4) == 0 ? (1ull << 32) + (rng() % (1ull << 40))
                                  : (1ull << 32) + (rng() % 4000000000ull);
        else
            qv = 3 + (rng() % 4000000000ull);
        const u128 sq = (u128)qv * qv;
        const uint32_t roots = 1 + (uint32_t)(rng() % 3);
        for (uint32_t r = 0; r < roots; r++) {
            const u128 root = ((u128)rng() << 64 | rng()) % sq;
            q.push_back({qv, (uint64_t)sq, (uint64_t)root});
            hi.push_back({(uint64_t)(sq >> 64), (uint64_t)(root >> 64)});
            if ((uint64_t)(root >> 64)) {
                wide_hi++;
                if ((uint64_t)(root >> 64) > 3)
                    big_hi++;
            }
        }
    }
    const uint32_t records = (uint32_t)q.size();
    const uint32_t entries = num_p * num_roots + 2; /* two slots an adjacent group owns */
    std::vector<uint64_t> start(num_p * num_roots);
    for (auto &s : start)
        s = rng();
    const bool wide = wide_batch;
    const uint32_t stride = records * entries;

    std::vector<int64_t> a(stride * planes, planes == 1 ? 99 : 0), b = a;
    /* the kOnePlane instances, which the GPU launches for every single-plane batch,
       against the general ones the host reference keeps using */
    const bool one_plane = planes == 1;
    /* and the kNR = 5 instances, which hoist the scaled starts, for the five-root group */
    const bool hoist = one_plane && num_roots == 5;
    std::vector<int64_t> o = a, h = a;
    const uint32_t tiles = (records + tile_size - 1) / tile_size;
    for (uint32_t tile = 0; tile < tiles; tile++)
        for (uint32_t pi = 0; pi < num_p; pi++) {
            /* the starts are reduced mod p^2 by the factory; do the same here */
            std::vector<uint64_t> st(start.size());
            const uint64_t pp = (uint64_t)p[pi] * p[pi];
            for (uint32_t m = 0; m < num_roots; m++)
                st[pi + m * num_p] = start[pi + m * num_p] % pp;
            if (wide) {
                oldv::s1::trans_pp64_r64<false, true>(pi, tile, p.data(), num_p, st.data(), num_roots, nullptr,
                                                     a.data(), (const oldv::s1::SpecialQ *)q.data(),
                                                     (const oldv::s1::SpecialQHi *)hi.data(), records, tile_size,
                                                     entries, 0, planes, quarter);
                ps::s1::trans_pp64_r64<false, true>(pi, tile, p.data(), num_p, st.data(), num_roots, nullptr,
                                                    b.data(), q.data(), hi.data(), records, tile_size, entries, 0,
                                                    planes, quarter);
                if (hoist)
                    ps::s1::trans_pp64_r64<false, true, true, 5>(pi, tile, p.data(), num_p, st.data(), num_roots,
                                                               nullptr, h.data(), q.data(), hi.data(), records,
                                                               tile_size, entries, 0, planes, quarter);
                if (one_plane)
                    ps::s1::trans_pp64_r64<false, true, true>(pi, tile, p.data(), num_p, st.data(), num_roots,
                                                              nullptr, o.data(), q.data(), hi.data(), records,
                                                              tile_size, entries, 0, planes, quarter);
            } else {
                oldv::s1::trans_pp64_r64<false, false>(pi, tile, p.data(), num_p, st.data(), num_roots, nullptr,
                                                      a.data(), (const oldv::s1::SpecialQ *)q.data(),
                                                      (const oldv::s1::SpecialQHi *)hi.data(), records, tile_size,
                                                      entries, 0, planes, quarter);
                ps::s1::trans_pp64_r64<false, false>(pi, tile, p.data(), num_p, st.data(), num_roots, nullptr,
                                                     b.data(), q.data(), hi.data(), records, tile_size, entries, 0,
                                                     planes, quarter);
                if (hoist)
                    ps::s1::trans_pp64_r64<false, false, true, 5>(pi, tile, p.data(), num_p, st.data(), num_roots,
                                                               nullptr, h.data(), q.data(), hi.data(), records,
                                                               tile_size, entries, 0, planes, quarter);
                if (one_plane)
                    ps::s1::trans_pp64_r64<false, false, true>(pi, tile, p.data(), num_p, st.data(), num_roots,
                                                               nullptr, o.data(), q.data(), hi.data(), records,
                                                               tile_size, entries, 0, planes, quarter);
            }
        }
    for (uint32_t i = 0; i < a.size(); i++) {
        slots++;
        if (a[i] != b[i])
            fail("general", (unsigned long long)a[i], (unsigned long long)b[i], i);
        if (one_plane) {
            one_plane_slots++;
            if (o[i] != b[i])
                fail("one plane", (unsigned long long)o[i], (unsigned long long)b[i], i);
        }
        if (hoist) {
            hoist_slots++;
            if (h[i] != b[i])
                fail("hoisted starts", (unsigned long long)h[i], (unsigned long long)b[i], i);
        }
        if (a[i] && a[i] != 99)
            nonzero++;
    }

    /* the short transform too, where the batch's shape allows it */
    if (num_q >= 1 && num_q <= ps::s1::kShortQGroups) {
        std::vector<int64_t> c(stride * planes, planes == 1 ? 99 : 0), d = c, e = c, f = c;
        const ps::s1::ShortQGroups gn = ps::s1::short_q_groups(q.data(), records, num_q);
        oldv::s1::ShortQGroups go{};
        for (uint32_t i = 0; i < ps::s1::kShortQGroups; i++)
            go.end[i] = gn.end[i];
        for (uint32_t tile = 0; tile < tiles; tile++)
            for (uint32_t pi = 0; pi < num_p; pi++) {
                std::vector<uint64_t> st(start.size());
                const uint64_t pp = (uint64_t)p[pi] * p[pi];
                for (uint32_t m = 0; m < num_roots; m++)
                    st[pi + m * num_p] = start[pi + m * num_p] % pp;
#define SHORT_PAIR(G, W)                                                                                        \
    oldv::s1::trans_pp64_r64_short<G, W>(pi, tile, p.data(), num_p, st.data(), num_roots, c.data(),              \
                                        (const oldv::s1::SpecialQ *)q.data(),                                   \
                                        (const oldv::s1::SpecialQHi *)hi.data(), go, records, tile_size,         \
                                        entries, planes, quarter);                                              \
    ps::s1::trans_pp64_r64_short<G, W>(pi, tile, p.data(), num_p, st.data(), num_roots, d.data(), q.data(),      \
                                      hi.data(), gn, records, tile_size, entries, planes, quarter);              \
    if (one_plane)                                                                                               \
        ps::s1::trans_pp64_r64_short<G, W, true>(pi, tile, p.data(), num_p, st.data(), num_roots, e.data(),       \
                                                 q.data(), hi.data(), gn, records, tile_size, entries, planes,   \
                                                 quarter);                                                       \
    if (hoist)                                                                                                   \
        ps::s1::trans_pp64_r64_short<G, W, true, 5>(pi, tile, p.data(), num_p, st.data(), num_roots, f.data(),    \
                                                    q.data(), hi.data(), gn, records, tile_size, entries, planes,\
                                                    quarter);
                if (wide) {
                    if (num_q == 1) { SHORT_PAIR(1, true) }
                    else if (num_q == 2) { SHORT_PAIR(2, true) }
                    else { SHORT_PAIR(3, true) }
                } else {
                    if (num_q == 1) { SHORT_PAIR(1, false) }
                    else if (num_q == 2) { SHORT_PAIR(2, false) }
                    else { SHORT_PAIR(3, false) }
                }
            }
        short_runs++;
        for (uint32_t i = 0; i < c.size(); i++)
            if (c[i] != d[i])
                fail("short", (unsigned long long)c[i], (unsigned long long)d[i], i);
        /* and the new short kernel against the new general one */
        for (uint32_t i = 0; i < c.size(); i++)
            if (d[i] != b[i])
                fail("short vs general", (unsigned long long)b[i], (unsigned long long)d[i], i);
        if (one_plane)
            for (uint32_t i = 0; i < c.size(); i++)
                if (e[i] != d[i])
                    fail("short, one plane", (unsigned long long)e[i], (unsigned long long)d[i], i);
        if (hoist)
            for (uint32_t i = 0; i < c.size(); i++)
                if (f[i] != d[i])
                    fail("short, hoisted starts", (unsigned long long)f[i], (unsigned long long)d[i], i);
    }
    cases++;
}

int main(int argc, char **argv)
{
    const int rounds = argc > 1 ? atoi(argv[1]) : 300;
    std::mt19937_64 rng(20261219);
    for (int it = 0; it < rounds; it++)
        for (bool wide : {false, true})
            for (uint32_t num_roots : {1u, 2u, 5u})
                for (uint32_t num_q : {1u, 2u, 3u, 5u, 9u})
                    for (uint32_t planes : {1u, 2u, 3u})
                        for (uint32_t tile_size : {1u, 3u, 64u}) {
                            const bool quarter = planes == 1 && (rng() & 1);
                            one(rng, wide, num_roots, 1 + (uint32_t)(rng() % 6), num_q, planes, quarter, tile_size,
                                (rng() % 3) == 0);
                        }
    printf("trans A/B: %ld configurations, %ld slots (%ld nonzero), %ld with a root past 64 bits "
           "(%ld with a high word above 3), %ld short-transform runs, %ld slots also through the one-plane "
           "instances and %ld through the hoisted-start ones: every slot identical to HEAD\n",
           cases, slots, nonzero, wide_hi, big_hi, short_runs, one_plane_slots, hoist_slots);
    return 0;
}

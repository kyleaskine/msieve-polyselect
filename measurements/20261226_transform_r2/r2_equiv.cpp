/* s1_q_pp_mont against s1_q_pp, over the narrow and wide paths, including the high-word
   ladder. Calls the shipped functions, not copies, so it cannot drift from them.
   Build: g++ -O2 -std=c++17 -Isrc -o /tmp/r2_equiv measurements/20261226_transform_r2/r2_equiv.cpp */
#include "stage1/trans.h"

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace ps::s1;

int main()
{
    std::mt19937_64 rng(20261226);
    uint64_t cases = 0, bad = 0, wide_cases = 0, ladder_cases = 0;

    /* p odd, as the sieve returns; pp = p^2 spans the pp64 range stage 1 runs */
    std::vector<uint32_t> ps = {3, 5, 7, 65521, 65537, 304453, 2497447, 6094489, 38113529, 91472447, 268435399};
    for (int i = 0; i < 400; i++) {
        uint32_t v = (uint32_t)(rng() % 90000000ull) + 65537u;
        ps.push_back(v | 1u);
    }

    for (uint32_t p : ps) {
        if (p % 2 == 0)
            continue;
        const uint64_t pp = (uint64_t)p * p;
        const uint32_t w = montmul32_w((uint32_t)pp);
        const uint64_t r2 = montmul64_r(pp, w);
        const uint64_t r1 = montmul64(r2, 1u, pp, w);
        /* r1 must be 2^64 mod pp, which is what the old lazy two64 computed */
        if (r1 != s1_two64(pp)) {
            printf("r1 != 2^64 mod pp for p=%u: %llu vs %llu\n", p, (unsigned long long)r1,
                   (unsigned long long)s1_two64(pp));
            bad++;
        }

        std::vector<uint64_t> los = {0, 1, 2, pp - 1, pp, pp + 1, ~0ull, ~0ull - 1, 1ull << 63, (1ull << 32)};
        for (int k = 0; k < 300; k++)
            los.push_back(rng());

        for (uint64_t lo : los) {
            SpecialQ q{};
            q.pp_lo = lo;
            /* narrow: no high word */
            {
                uint64_t two64 = ~0ull;
                const uint64_t want = s1_q_pp<false>(q, nullptr, 0, pp, two64);
                const uint64_t got = s1_q_pp_mont<false>(q, nullptr, 0, pp, w, r1);
                cases++;
                if (want != got) {
                    if (bad++ < 10)
                        printf("narrow p=%u lo=%llu: want %llu got %llu\n", p, (unsigned long long)lo,
                               (unsigned long long)want, (unsigned long long)got);
                }
            }
            /* wide: hi in {0,1,2,3} takes the addition path, larger takes the ladder */
            const uint64_t his[] = {0, 1, 2, 3, 4, 17, rng() | 1ull};
            for (uint64_t hi : his) {
                SpecialQHi h{};
                h.pp_hi = hi;
                uint64_t two64 = ~0ull;
                const uint64_t want = s1_q_pp<true>(q, &h, 0, pp, two64);
                const uint64_t got = s1_q_pp_mont<true>(q, &h, 0, pp, w, r1);
                cases++;
                wide_cases++;
                if (hi > 3)
                    ladder_cases++;
                if (want != got) {
                    if (bad++ < 10)
                        printf("wide p=%u lo=%llu hi=%llu: want %llu got %llu\n", p, (unsigned long long)lo,
                               (unsigned long long)hi, (unsigned long long)want, (unsigned long long)got);
                }
            }
        }
    }
    printf("cases %llu (wide %llu, of them ladder %llu), mismatches %llu\n", (unsigned long long)cases,
           (unsigned long long)wide_cases, (unsigned long long)ladder_cases, (unsigned long long)bad);
    return bad ? 1 : 0;
}

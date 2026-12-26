/* Item 4, step 1: replace modinv64(qq_prod, pp) + the Montgomery conversion in trans.h's
 * pp64 transform with a Hensel lift from the 32-bit inverse.
 *
 * Correctness first, on the host, against the exact sequence it would replace. The seed
 * is the division-free one verified on 324,332 pairs in 20261219_stage1_record_step/
 * (hensel_seed.cpp); what is new here is the lift to mod p^2 and the claim that it lands
 * in Montgomery form, so the call site's second line disappears.
 */
#include "stage1/trans.h"

#include <cstdio>
#include <cstdint>
#include <numeric>
#include <random>

using namespace ps::s1;

/* What trans.h:900-901 computes today: (u^-1 mod pp) * R mod pp. */
static uint64_t reference(uint64_t u, uint64_t pp, uint32_t pp_w)
{
    const uint64_t inv = modinv64(u, pp);
    return montmul64(inv, montmul64_r(pp, pp_w), pp, pp_w);
}

/* The replacement is not copied here: the probe calls the shipped modinv_pp_mont, so a
   later change to it cannot drift away from what this verified. */

int main()
{
    std::mt19937_64 rng(20261225);
    long n = 0, bad = 0, bad_hi = 0;
    uint64_t first_bad_p = 0, first_bad_u = 0;

    auto check = [&](uint32_t p, uint64_t u) {
        const uint64_t pp = (uint64_t)p * p;
        if (u == 0 || u >= pp || std::gcd(u, pp) != 1ull)
            return;
        n++;
        if ((uint32_t)(u >> 32) >= p)
            bad_hi++;
        /* exactly as trans.h:852 derives it: the Montgomery word inverse depends only
           on the modulus's low 32 bits */
        const uint32_t pp_w = montmul32_w((uint32_t)pp);
        const uint64_t pp_r = montmul64_r(pp, pp_w);
        const uint64_t want = reference(u, pp, pp_w);
        const uint64_t got = modinv_pp_mont(u, p, pp, pp_w, pp_r);
        if (want != got) {
            if (!bad) { first_bad_p = p; first_bad_u = u; }
            bad++;
        }
    };

    /* the production range: p from 2^16 to 2^27, odd (the sieve yields odd primes) */
    for (int t = 0; t < 400000; t++) {
        const uint32_t bits = 17 + (uint32_t)(rng() % 11);
        const uint32_t p = (uint32_t)((1u << (bits - 1)) + (rng() % (1u << (bits - 1)))) | 1u;
        if (p < 3)
            continue;
        const uint64_t pp = (uint64_t)p * p;
        check(p, (rng() % (pp - 2)) + 1);
    }
    /* edges: the smallest and largest p the sieve can produce, and u at the ends */
    for (uint32_t p : {3u, 5u, 7u, 65521u, 65537u, 134217689u, 134217727u, 268435399u}) {
        const uint64_t pp = (uint64_t)p * p;
        const uint64_t edges[] = {1ull, 2ull, pp - 1, pp - 2, (uint64_t)p + 1, pp / 2,
                                  pp / 2 + 1, 1ull << 32, (1ull << 32) + 1};
        for (uint64_t u : edges)
            if (u < pp)
                check(p, u);
        for (int t = 0; t < 20000; t++)
            check(p, (rng() % (pp - 2)) + 1);
    }

    printf("cases=%ld  mismatches=%ld  u_hi>=p=%ld\n", n, bad, bad_hi);
    if (bad)
        printf("  first mismatch at p=%llu u=%llu\n",
               (unsigned long long)first_bad_p, (unsigned long long)first_bad_u);
    return bad || bad_hi ? 1 : 0;
}

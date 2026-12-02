/* Single-word modular arithmetic for stage 1's host code: msieve's mp_*_1 helpers
 * (include/mp.h, common/mp.c), in their portable C forms. msieve's x86 assembly
 * variants compute the same values. From msieve (public domain, Jason Papadopoulos). */
#pragma once

#include <cstdint>
#include <cstdlib>

#include "core/diagnostic.h"
#include "stage1/trans.h"

namespace ps { namespace s1 {

/* msieve's double -> uint32 conversions compile to a 64-bit truncation */
inline uint32_t to_u32(double x)
{
    return (uint32_t)(int64_t)x;
}

/* a mod n; the quotient must fit in 32 bits (it always does at the call sites) */
inline uint32_t mod64(uint64_t a, uint32_t n)
{
    return (uint32_t)(a % n);
}

inline uint32_t modmul(uint32_t a, uint32_t b, uint32_t n)
{
    return mod64((uint64_t)a * b, n);
}

/* msieve's mp_modsub_1; its device twin, trans.h's modsub32, computes the same values */
inline uint32_t modsub(uint32_t a, uint32_t b, uint32_t p)
{
    return modsub32(a, b, p);
}

inline uint32_t modadd(uint32_t a, uint32_t b, uint32_t p)
{
    return modsub(a, p - b, p);
}

inline uint32_t expo(uint32_t a, uint32_t b, uint32_t n)
{
    uint32_t res = 1;
    while (b) {
        if (b & 1)
            res = modmul(res, a, n);
        a = modmul(a, a, n);
        b >>= 1;
    }
    return res;
}

/* the inverse of a < p modulo p: msieve's mp_modinv_1, the same mersenneforum Euclid as
   its device modinv (trans.h's modinv32, used here) */
inline uint32_t modinv(uint32_t a, uint32_t p)
{
    return modinv32(a, p);
}

/* the Legendre symbol (a/p) for odd prime p */
inline int legendre(uint32_t a, uint32_t p)
{
    uint32_t x = a, y = p, tmp;
    int out = 1;
    while (x) {
        while ((x & 1) == 0) {
            x /= 2;
            if ((y & 7) == 3 || (y & 7) == 5)
                out = -out;
        }
        tmp = x;
        x = y;
        y = tmp;
        if ((x & 3) == 3 && (y & 3) == 3)
            out = -out;
        x = x % y;
    }
    return y == 1 ? out : 0;
}

/* a square root of a modulo odd prime p, a a square (msieve's mp_modsqrt_1, whose choice
   of root fixes the order of quadratic roots in roots_mod_p) */
inline uint32_t modsqrt(uint32_t a, uint32_t p)
{
    uint32_t a0 = a;
    if ((p & 7) == 3 || (p & 7) == 7)
        return expo(a0, (p + 1) / 4, p);
    if ((p & 7) == 5) {
        if (a0 >= p)
            a0 %= p;
        const uint32_t x = expo(a0, (p + 3) / 8, p);
        if (modmul(x, x, p) == a0)
            return x;
        return modmul(x, expo(2, (p - 1) / 4, p), p);
    }
    if (a0 == 1)
        return 1;
    for (uint32_t d0 = 2; d0 < p; d0++) {
        if (legendre(d0, p) != -1)
            continue;
        uint32_t t = p - 1, s = 0;
        while (!(t & 1)) {
            s++;
            t /= 2;
        }
        uint32_t a1 = expo(a0, t, p);
        uint32_t d1 = expo(d0, t, p);
        uint32_t m = 0;
        for (uint32_t i = 0; i < s; i++) {
            uint32_t ad = expo(d1, m, p);
            ad = modmul(ad, a1, p);
            ad = expo(ad, (uint32_t)1 << (s - 1 - i), p);
            if (ad == p - 1)
                m += 1u << i;
        }
        a1 = expo(a0, (t + 1) / 2, p);
        d1 = expo(d1, m / 2, p);
        return modmul(a1, d1, p);
    }
    diagnostic("stage 1: modular square root failed\n");
    abort();
}

}} // namespace ps::s1

/* Stage 1's transform step, msieve's stage1_core.cu (sieve_kernel_trans_pp32_r32,
 * _pp32_r64, _pp64_r64) and its arithmetic (cuda_intrinsics.h), as PS_HD code: the GPU
 * runs each "thread" as a CUDA thread, and the host reference path (search.cpp) runs the
 * same code in a loop. On the device the arithmetic uses msieve's PTX; on the host,
 * portable C with the same results (it is all exact integer arithmetic).
 *
 * For one p (thread x) and a tile of special-q (thread y), each progression r + k p^2
 * is rewritten in the special-q lattice: entry = (r - qroot) / q^2 mod p^2, centred,
 * keyed by its value with (q index << shift | p) as data. Two entries with the same key
 * and the same q are a collision. From msieve (public domain, Jason Papadopoulos).
 *
 * Special-q above 2^32 (this project's, not msieve's): q is 64-bit, and q^2 and q's
 * root mod q^2 take a high word, nonzero only for q >= 2^32. The high words live in
 * their own array (SpecialQHi), which only a wide batch has. The kernels read q^2 mod
 * p^2 through s1_q_pp and q only through its gcd with p (s1_gcd_q); in the pp32
 * transforms the root goes through s1_q_root as well, and there the kWide = false
 * instance, for a batch with every q below 2^32, is msieve's code (msieve's 24-byte
 * record read as `pp % p^2`, and msieve's gcd32).
 *
 * The pp64 transform's record step is this project's: it scales the root instead of
 * reducing it, which removes a 64-bit division per record and shares one multiply
 * across p's roots (s1_q_root_scaled below). The values are unchanged. */
#pragma once

#include <cstdint>

#include "core/hd.h"

namespace ps { namespace s1 {

/* msieve's specialq_t (24 bytes; q is 64-bit here, where msieve's is 32 and padded),
   with the low words of q^2 and the root. The _lo names are on purpose: device code
   reads them only through s1_q_pp and s1_q_root, which add the high words when a batch
   has them. The layouts are shared with the device. */
struct SpecialQ {
    uint64_t p;       /* the special-q */
    uint64_t pp_lo;   /* q^2 mod 2^64 */
    uint64_t root_lo; /* the root mod q^2, mod 2^64 */
};

/* the high words of q^2 and the root (this project's, for special-q above 2^32): zero
   for q below 2^32, and a batch with every q below 2^32 has no SpecialQHi array */
struct SpecialQHi {
    uint64_t pp_hi, root_hi;
};

/* What begin_coefficient works out once a coefficient about a progression group's p, for
   the pp64 transforms to read. A struct rather than loose arguments: `r2` would otherwise
   be a second `const uint64_t *` beside start_roots, and `coprime_from` a third uint32_t
   beside num_p and num_roots -- either transposition would compile silently and give
   wrong answers rather than an error.

   r2: R^2 mod p^2 for each p, in p_array's order.

   coprime_from: the first index whose p is coprime to every special-q of any batch, so
   the transform can skip gcd(p, q) from there on. Only a large prime qualifies: the p
   factory builds each p as either a product of small prime powers, every factor in
   [100, 5000], or a large prime (factory.h), and a composite p shares a factor with any q
   divisible by one of its own however large p is. The large primes are a contiguous
   suffix because AprogFactory drains kAlgoEnum before it starts kAlgoPrime; search.cpp
   checks that holds for the group it is describing rather than assuming it, and sets this
   to num_p -- disabling the skip entirely -- if it does not, or if p_min is not above the
   special-q factor base's ceiling. Measured coverage, 2026-12-26: 84-94% of the
   single-root group, growing with N (measurements/20261226_coprime_split/). */
struct PpInfo {
    const uint64_t *r2;
    uint32_t coprime_from;
};

/* msieve's found_t, with q 64-bit and the root's high word (40 bytes, msieve's 32) */
struct Found {
    uint32_t p1, p2; /* p1 of found[0] is the device's hit counter */
    uint64_t q;
    uint64_t qroot, qroot_hi;
    int64_t offset;
};

/* ---- arithmetic ---------------------------------------------------------------- */

PS_HD uint32_t s1_umulhi(uint32_t a, uint32_t b)
{
#if defined(__CUDA_ARCH__)
    return __umulhi(a, b);
#else
    return (uint32_t)(((uint64_t)a * b) >> 32);
#endif
}

/* (a2 a1 a0) += (b1 b0) */
PS_HD void accum3(uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__)
    asm("add.cc.u32 %0, %0, %3;\n\t"
        "addc.cc.u32 %1, %1, %4;\n\t"
        "addc.u32 %2, %2, %5;\n\t"
        : "+r"(a0), "+r"(a1), "+r"(a2)
        : "r"(b0), "r"(b1), "r"(0));
#else
    uint64_t s = (uint64_t)a0 + b0;
    a0 = (uint32_t)s;
    s = (uint64_t)a1 + b1 + (s >> 32);
    a1 = (uint32_t)s;
    a2 += (uint32_t)(s >> 32);
#endif
}

/* (a2 a1 a0) = (a2 a1) + (b1 b0): shift down a word, then add */
PS_HD void accum3_shift(uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__)
    asm("add.cc.u32 %0, %1, %3;\n\t"
        "addc.cc.u32 %1, %2, %4;\n\t"
        "addc.u32 %2, %5, %5;\n\t"
        : "=r"(a0), "+r"(a1), "+r"(a2)
        : "r"(b0), "r"(b1), "r"(0));
#else
    uint64_t s = (uint64_t)a1 + b0;
    a0 = (uint32_t)s;
    s = (uint64_t)a2 + b1 + (s >> 32);
    a1 = (uint32_t)s;
    a2 = (uint32_t)(s >> 32);
#endif
}

PS_HD uint32_t modsub32(uint32_t a, uint32_t b, uint32_t p)
{
#if defined(__CUDA_ARCH__)
    uint32_t r;
    asm("{\n\t"
        ".reg .pred %pborrow;\n\t"
        ".reg .u32 %borrow;\n\t"
        "mov.b32 %borrow, 0;\n\t"
        "sub.cc.u32 %0, %1, %2;\n\t"
        "subc.u32 %borrow, %borrow, 0;\n\t"
        "setp.ne.u32 %pborrow, %borrow, 0;\n\t"
        "@%pborrow add.u32 %0, %0, %3;\n\t"
        "}\n\t"
        : "=r"(r)
        : "r"(a), "r"(b), "r"(p));
    return r;
#else
    return a - b + (a < b ? p : 0);
#endif
}

PS_HD uint64_t modsub64(uint64_t a, uint64_t b, uint64_t p)
{
#if defined(__CUDA_ARCH__)
    uint32_t r0, r1;
    const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    const uint32_t p0 = (uint32_t)p, p1 = (uint32_t)(p >> 32);
    asm("{\n\t"
        ".reg .pred %pborrow;\n\t"
        ".reg .u32 %borrow;\n\t"
        "mov.b32 %borrow, 0;\n\t"
        "sub.cc.u32 %0, %2, %4;\n\t"
        "subc.cc.u32 %1, %3, %5;\n\t"
        "subc.u32 %borrow, %borrow, 0;\n\t"
        "setp.ne.u32 %pborrow, %borrow, 0;\n\t"
        "@%pborrow add.cc.u32 %0, %0, %6;\n\t"
        "@%pborrow addc.u32 %1, %1, %7;\n\t"
        "}\n\t"
        : "=r"(r0), "=r"(r1)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "r"(p0), "r"(p1));
    return (uint64_t)r1 << 32 | r0;
#else
    return a - b + (a < b ? p : 0);
#endif
}

/* gcd of odd, nonzero x and y (binary) */
PS_HD uint32_t gcd32(uint32_t x, uint32_t y)
{
    uint32_t u = x, v = y;
    do {
#if defined(__CUDA_ARCH__)
        const uint32_t shift = 31 - __clz(v & (0u - v));
#else
        const uint32_t shift = 31 - __builtin_clz(v & (0u - v));
#endif
        v = v >> shift;
        x = u < v ? u : v;
        y = u < v ? v : u;
        u = x;
        v = y - x;
    } while (v != 0);
    return u;
}

/* gcd(p, q) for odd p and the special-q. In a narrow batch (kWide false: every q below
   2^32) msieve's call, gcd32(p, q). In a wide one, gcd32 itself for q below 2^32, else
   gcd32 of p and q mod p, or p when p divides q (gcd32 needs y nonzero). */
template <bool kWide>
PS_HD uint32_t s1_gcd_q(uint32_t p, uint64_t q)
{
    if constexpr (kWide) {
        if (q >> 32) {
            const uint32_t r = (uint32_t)(q % p);
            return r ? gcd32(p, r) : p;
        }
    }
    return gcd32(p, (uint32_t)q);
}

/* (hi 2^64 + lo) mod m, for m > 1 odd (m is p^2): lo % m when hi is 0, exactly as
   msieve's code reads q^2 and q's root. Otherwise, out of line so that path keeps
   msieve's code: hi times 2^64 mod m, plus lo mod m. two64 caches 2^64 mod m for the
   thread's m (~0 until first needed: 2^64 mod m < m < 2^64). Exact for every m below
   2^64: below 2^32 the product fits 64 bits; above, it is formed by doubling and adding
   over hi's bits, and the sums never lose a carry. The loop runs once per bit of hi,
   and hi is below 2^10 for any q the formula allows (it caps q near 1e11 < 2^37, so
   q^2 < 2^74): 2 bits on 2^32..2^33. One Montgomery step (hi times 2^128 mod m) would
   cost more there. */
PS_HD uint64_t s1_addmod64(uint64_t a, uint64_t b, uint64_t m)
{
    /* a, b < m */
    const uint64_t s = a + b;
    return (s < a || s >= m) ? s - m : s;
}

PS_HD_CALL_INLINE uint64_t s1_two64(uint64_t m)
{
    return (0 - m) % m;
}

PS_HD_CALL_INLINE uint64_t s1_mod_wide_hi(uint64_t r, uint64_t hi, uint64_t m, uint64_t two64)
{
    if (!(m >> 32))
        return ((hi % m) * two64 + r) % m; /* < (2^32 - 1)^2 + 2^32: no overflow */
    uint64_t acc = 0;
    int b = 63;
    while (!((hi >> b) & 1))
        b--;
    for (; b >= 0; b--) {
        acc = s1_addmod64(acc, acc, m);
        if ((hi >> b) & 1)
            acc = s1_addmod64(acc, two64, m);
    }
    return s1_addmod64(acc, r, m);
}

PS_HD uint64_t s1_mod_wide(uint64_t lo, uint64_t hi, uint64_t m, uint64_t &two64)
{
    const uint64_t r = lo % m;
    if (!hi)
        return r;
    if (two64 == ~0ull)
        two64 = s1_two64(m);
    return s1_mod_wide_hi(r, hi, m, two64);
}

/* q^2 and the root of special-q i (record q, high words qh) mod m: in a narrow batch
   (kWide false) msieve's `q.pp % m` and `q.root % m`; in a wide one through
   s1_mod_wide, with the high words of entry i */
template <bool kWide>
PS_HD uint64_t s1_q_pp(const SpecialQ &q, const SpecialQHi *qh, uint32_t i, uint64_t m, uint64_t &two64)
{
    if constexpr (kWide)
        return s1_mod_wide(q.pp_lo, qh[i].pp_hi, m, two64);
    else
        return (void)qh, (void)i, (void)two64, q.pp_lo % m;
}

template <bool kWide>
PS_HD uint64_t s1_q_root(const SpecialQ &q, const SpecialQHi *qh, uint32_t i, uint64_t m, uint64_t &two64)
{
    if constexpr (kWide)
        return s1_mod_wide(q.root_lo, qh[i].root_hi, m, two64);
    else
        return (void)qh, (void)i, (void)two64, q.root_lo % m;
}

PS_HD uint32_t modinv32(uint32_t a, uint32_t p)
{
    uint32_t ps1 = 1, ps2 = 0, dividend = p, divisor = a, rem, q = 1, t, parity = 0;
    while (divisor > 1) {
        rem = dividend - divisor;
        t = rem - divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t;
        if (rem >= divisor) {
            q = dividend / divisor;
            rem = dividend - q * divisor;
            q *= ps1;
        } } } } } } } } }
        q += ps2;
        parity = ~parity;
        dividend = divisor;
        divisor = rem;
        ps2 = ps1;
        ps1 = q;
    }
    return parity == 0 ? ps1 : p - ps1;
}

PS_HD uint64_t modinv64(uint64_t a, uint64_t p)
{
    uint64_t ps1 = 1, ps2 = 0, dividend = p, divisor = a, rem, q = 1, t;
    uint32_t parity = 0;
    while (divisor > 1) {
        rem = dividend - divisor;
        t = rem - divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t; t -= divisor;
        if (rem >= divisor) { q += ps1; rem = t;
        if (rem >= divisor) {
            q = dividend / divisor;
            rem = dividend - q * divisor;
            q *= ps1;
        } } } } } } } } }
        q += ps2;
        parity = ~parity;
        dividend = divisor;
        divisor = rem;
        ps2 = ps1;
        ps1 = q;
    }
    return parity == 0 ? ps1 : p - ps1;
}

/* Montgomery multiplication a b / 2^32 mod n (w = -1/n mod 2^32) */
PS_HD uint32_t montmul32(uint32_t a, uint32_t b, uint32_t n, uint32_t w)
{
    uint32_t acc0 = a * b, acc1 = s1_umulhi(a, b), acc2 = 0;
    const uint32_t q = acc0 * w;
    accum3(acc0, acc1, acc2, q * n, s1_umulhi(q, n));
    if (acc2 || acc1 >= n)
        return acc1 - n;
    return acc1;
}

/* a b / 2^64 mod n */
PS_HD uint64_t montmul64(uint64_t a, uint64_t b, uint64_t n, uint32_t w)
{
    const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    const uint32_t n0 = (uint32_t)n, n1 = (uint32_t)(n >> 32);
    uint32_t acc0, acc1, acc2 = 0, q0, q1;

    acc0 = a0 * b0;
    acc1 = s1_umulhi(a0, b0);
    q0 = acc0 * w;
    accum3(acc0, acc1, acc2, q0 * n0, s1_umulhi(q0, n0));

    accum3_shift(acc0, acc1, acc2, a0 * b1, s1_umulhi(a0, b1));
    accum3(acc0, acc1, acc2, a1 * b0, s1_umulhi(a1, b0));
    accum3(acc0, acc1, acc2, q0 * n1, s1_umulhi(q0, n1));
    q1 = acc0 * w;
    accum3(acc0, acc1, acc2, q1 * n0, s1_umulhi(q1, n0));

    accum3_shift(acc0, acc1, acc2, a1 * b1, s1_umulhi(a1, b1));
    accum3(acc0, acc1, acc2, q1 * n1, s1_umulhi(q1, n1));

    const uint64_t r = (uint64_t)acc1 << 32 | acc0;
    if (acc2 || r >= n)
        return r - n;
    return r;
}

/* -1/n mod 2^32 (Newton) */
PS_HD uint32_t montmul32_w(uint32_t n)
{
    uint32_t res = 2 + n;
    res = res * (2 + n * res);
    res = res * (2 + n * res);
    res = res * (2 + n * res);
    return res * (2 + n * res);
}

/* 2^64 mod n */
PS_HD uint32_t montmul32_r(uint32_t n)
{
    const uint32_t r0 = (uint32_t)(((uint64_t)1 << 63) % n);
    uint32_t r1 = r0 + r0;
    if (r1 < r0)
        r1 -= n;
    return modsub32(r1, n, n);
}

/* 2^128 mod n, in Montgomery steps */
PS_HD uint64_t montmul64_r(uint64_t n, uint32_t w)
{
#if defined(__CUDA_ARCH__)
    const uint32_t shift = __clzll(n);
#else
    const uint32_t shift = __builtin_clzll(n);
#endif
    const uint64_t shifted_n = n << shift;
    uint64_t res = 0 - shifted_n;
    for (uint32_t i = 64 - shift; i < 72; i++) {
        if (res >> 63)
            res = res + res - shifted_n;
        else
            res = res + res;
        if (res >= shifted_n)
            res -= shifted_n;
    }
    res = res >> shift;
    res = montmul64(res, res, n, w);
    res = montmul64(res, res, n, w);
    return montmul64(res, res, n, w);
}

/* Item 4, step 1: the Hensel lift below in place of modinv64, at both call sites. On since
   2026-12-25, when it measured 1.24x of wall time on the C217 window, 1.05x on C193 and
   1.02x on C172, with hit sets identical to the goldens throughout
   (measurements/20261225_transform_item4/). The win tracks how little the inversion is
   amortized, so it grows with N: C217 runs the short-q path, which inverts once per q
   group of at most three, where C172 runs trans_pp64_r64, which inverts once per special-q
   tile. Building with -DPS_TRANS_HENSEL=0 restores the pre-12-25 arithmetic; that arm is
   kept only so the A/B can be rerun, and the define has to reach both compilers --
   CXXFLAGS *and* NVCCFLAGS -- because the host reference in search.cpp runs this same code,
   so a define passed to one alone builds a tree whose host and device transforms disagree.
   trans_short.h includes this header, so one definition serves both call sites. */
#ifndef PS_TRANS_HENSEL
#define PS_TRANS_HENSEL 1
#endif

/* R2: the pp64 transforms take R^2 mod p^2 per p from begin_coefficient instead of
   calling montmul64_r, and reduce a 64-bit q^2 with one montmul64 instead of a division.
   montmul64_r is a loop of 8 + clzll(p^2) iterations -- 21 to 35 over the p ranges stage
   1 actually runs -- plus three montmul64s, and it runs once per special-q tile per p in
   trans_pp64_r64 but once per q *group* per p in the short kernel, where a group holds at
   most three q. So, like the 12-25 Hensel lift, the saving is set by how little the
   per-p setup is amortized, and is largest on the short path that the biggest jobs run
   exclusively. The precomputation covers 100% of p, composites included, unlike
   kAlwaysCoprime (measurements/20261226_coprime_split/). Building with -DPS_TRANS_R2=0
   restores the division and montmul64_r; the define must reach both CXXFLAGS and
   NVCCFLAGS, since search.cpp's host reference runs the same code. */
#ifndef PS_TRANS_R2
#define PS_TRANS_R2 1
#endif

/* COPRIME: the pp64 transforms skip gcd(p, q) for the p that search.cpp has proved
   coprime to every special-q (PpInfo above). The switch is on that proof, in search.cpp,
   not on the kernels: with -DPS_TRANS_COPRIME=0 every group reports coprime_from =
   num_p, so both arms of an A/B run identical device code and differ only in the host
   value, and the measurement is of the skip itself rather than of any codegen it caused.
   Being host-side, this one needs to reach CXXFLAGS; it does nothing in NVCCFLAGS. */
#ifndef PS_TRANS_COPRIME
#define PS_TRANS_COPRIME 1
#endif

/* (a^-1 mod pp) * R mod pp for pp = p*p, by a Hensel lift from the 32-bit inverse, in
   place of modinv64 followed by a conversion to Montgomery form. Item 4, step 1.

   Why it should pay: modinv64 mod p^2 at p about 2^27 takes 30.5 Euclid steps and 72.4
   subtracts, modinv32 mod p takes 15.0 and 34.3 (measurements/20261219_stage1_record_step/
   euclid.cpp). The Euclid's trip count is data-dependent, so a warp pays its slowest lane;
   the multiplies that replace the other half are branch-free and uniform. pp_r is needed
   by the sequence this replaces as well, so it is not an added cost.

   The seed reduces a mod p without dividing: montmul32(a_lo, 1) is a_lo * R32^-1 mod p,
   and a / 2^32 = a_hi + a_lo / 2^32, so adding a_hi completes a * R32^-1 mod p; modinv32
   then inverts that and a second montmul32 removes the R32. a_hi < p holds for every
   a < pp. Verified exact on 324,332 pairs in that directory's hensel_seed.cpp, and the
   whole function against the sequence it replaces on 468,974 cases spanning p in
   2^16..2^27 plus edges (measurements/20261225_transform_item4/hensel_pp.cpp).

   One Newton step lifts an inverse mod p to one mod p^2: V = v(2 - a*v). Arranged so the
   result is already V * R, which is the form the callers wanted, so their second line goes. */
PS_HD uint64_t modinv_pp_mont(uint64_t a, uint32_t p, uint64_t pp, uint32_t pp_w, uint64_t pp_r)
{
    /* p's own word inverse is derived here rather than taken as an argument: next to pp_w
       it would be a second uint32_t Montgomery word differing only in modulus, and a caller
       that transposed the two would compile silently and return a wrong inverse. */
    const uint32_t p_w = montmul32_w(p);
    const uint32_t lo_inv = montmul32((uint32_t)a, 1u, p, p_w);
    const uint32_t a_hi = (uint32_t)(a >> 32);
    uint32_t seed = lo_inv + a_hi;
    /* the carry test also removes the p < 2^31 precondition the bare compare would need */
    if (seed < lo_inv || seed >= p)
        seed -= p;
    const uint64_t v = montmul32(modinv32(seed, p), 1u, p, p_w);

    const uint64_t vm = montmul64(v, pp_r, pp, pp_w);          /* v * R */
    const uint64_t av = montmul64(a, vm, pp, pp_w);            /* a * v, plain */
    const uint64_t t = modsub64(2, av, pp);                    /* 2 - a*v */
    const uint64_t V = montmul64(vm, t, pp, pp_w);             /* a^-1 mod pp, plain */
    return montmul64(V, pp_r, pp, pp_w);                       /* a^-1 * R */
}

/* ---- the pp64 record step ---------------------------------------------------------
   The transform's inner step is montmul64(start - (q's root mod p^2), inv) for each of
   p's roots. montmul64 distributes over the subtraction, so

       montmul64(start_m - root, inv) == montmul64(start_m, inv) - montmul64(root, inv)

   as residues mod p^2. That moves the start term out of the record loop (inv is one q
   group's) and leaves one scaled root per record for all of p's roots to share. It also
   removes the reduction of the root mod p^2: montmul64 takes any 64-bit multiplicand,
   so the record's low word goes in unreduced, and a high word (kWide) contributes
   root_hi * inv, with no 2^-64 of its own. Every value is the same residue the unscaled
   form produced, so the output is unchanged.
   This is not msieve's arithmetic; the pp32 transforms below still are. */

/* q^2 of special-q i mod p^2, without a division: with r1 = 2^64 mod p^2, derived from
   the coefficient's precomputed R2, montmul64(pp_lo, r1) is pp_lo * 2^64 * 2^-64, which
   is pp_lo mod p^2 for any 64-bit pp_lo -- REDC's result is below 2*p^2 whenever the
   second factor is below p^2, and montmul64's one conditional subtraction removes that.
   The same property lets s1_q_root_scaled below take an unreduced root_lo. The high word
   adds pp_hi * 2^64, so it costs one to three additions of r1 for every q below 2^33
   (q^2 < 2^66), and the doubling ladder above that, exactly as s1_q_root_scaled does
   with inv. What this replaces, s1_q_pp's `pp_lo % p^2`, is a 64-bit division that
   nvcc's inline fast path cannot take, since that needs both operands in 32 bits: it
   compiles to a 54-instruction subroutine call, once per distinct q in the short kernel
   and twice in trans_pp64_r64 (building the prefix product, then peeling it off). */
template <bool kWide>
PS_HD uint64_t s1_q_pp_mont(const SpecialQ &q, const SpecialQHi *qh, uint32_t i, uint64_t pp, uint32_t w,
                            uint64_t r1)
{
    const uint64_t t = montmul64(q.pp_lo, r1, pp, w);
    if constexpr (kWide) {
        const uint64_t hi = qh[i].pp_hi;
        if (hi == 0)
            return t;
        if (hi > 3)
            return s1_mod_wide_hi(t, hi, pp, r1);
        uint64_t acc = s1_addmod64(t, r1, pp);
        if (hi >= 2)
            acc = s1_addmod64(acc, r1, pp);
        if (hi == 3)
            acc = s1_addmod64(acc, r1, pp);
        return acc;
    } else {
        (void)qh;
        (void)i;
        return t;
    }
}

/* montmul64(the root of special-q i mod p^2, inv): s1_q_root's value, scaled. The high
   word is at most 3 for every q below 2^33 (q^2 < 2^66), so it costs one to three
   additions of inv; a larger one takes the doubling ladder s1_mod_wide uses, with inv
   in place of 2^64 mod p^2. */
template <bool kWide>
PS_HD uint64_t s1_q_root_scaled(const SpecialQ &q, const SpecialQHi *qh, uint32_t i, uint64_t pp, uint32_t w,
                                uint64_t inv)
{
    const uint64_t t = montmul64(q.root_lo, inv, pp, w);
    if constexpr (kWide) {
        const uint64_t hi = qh[i].root_hi;
        if (hi == 0)
            return t;
        if (hi > 3)
            return s1_mod_wide_hi(t, hi, pp, inv);
        uint64_t acc = s1_addmod64(t, inv, pp);
        if (hi >= 2)
            acc = s1_addmod64(acc, inv, pp);
        if (hi == 3)
            acc = s1_addmod64(acc, inv, pp);
        return acc;
    } else {
        (void)qh;
        (void)i;
        return t;
    }
}

/* one entry's slots: the centred value for a single offset plane, or num_aprog_vals
   planes aprog_stride apart, with val = (q index << shift) | p when the caller keeps
   the entries' values (the host reference; the GPU engine takes them from the position).
   kOnePlane drops the multi-plane loop, which is what costs the registers: leaving it in
   the record loop takes ptxas from 40 to 80. A batch gets more than one plane only when
   its special-q could not fill it (search.cpp), so every batch of a job big enough for
   stage 1 time to matter is single-plane; kOnePlane = false keeps the general form. */
template <bool kValues, bool kOnePlane>
PS_HD void s1_write_entry(int64_t *roots_out, uint32_t *p_out, uint32_t at, uint64_t value, uint32_t val,
                          uint64_t pp, uint64_t positive_end, uint32_t num_aprog_vals, uint32_t aprog_stride)
{
    if (kOnePlane || num_aprog_vals == 1) {
        (void)aprog_stride;
        if (value >= positive_end)
            value -= pp;
        if constexpr (kValues) p_out[at] = val;
        roots_out[at] = (int64_t)value;
    } else if constexpr (!kOnePlane) {
        uint32_t r = at;
        value -= pp * (num_aprog_vals / 2);
        for (uint32_t n = 0; n < num_aprog_vals; n++) {
            if constexpr (kValues) p_out[r] = val;
            roots_out[r] = (int64_t)value;
            r += aprog_stride;
            value += pp;
        }
    }
}

/* a q group's scaled starts for one p: montmul64(start, inv) for each of p's roots.
   With kNR known they stay in registers and the record loop reuses them; with kNR == 0
   only the single-root case hoists, and the rest is recomputed per record. */
template <unsigned kNR>
PS_HD void s1_hoist_starts(uint64_t *ss, const uint64_t *start_roots, uint32_t p_offset, uint32_t num_p,
                           uint32_t num_roots, uint64_t inv, uint64_t pp, uint32_t w)
{
    if constexpr (kNR != 0) {
        (void)num_roots;
        PS_UNROLL
        for (uint32_t m = 0; m < kNR; m++)
            ss[m] = montmul64(start_roots[p_offset + m * num_p], inv, pp, w);
    } else {
        (void)num_p;
        if (num_roots == 1)
            ss[0] = montmul64(start_roots[p_offset], inv, pp, w);
    }
}

/* the signed root a key stands for: the engine reads 32-bit roots zero-extended, and
   this sign-extends them back */
PS_HD int64_t key_root(uint64_t k, uint32_t root_bytes)
{
    return root_bytes == 4 ? (int64_t)(int32_t)(uint32_t)k : (int64_t)k;
}

/* ---- the transform, one thread ----------------------------------------------------
   p_offset: blockIdx.x * blockDim.x + threadIdx.x; tile: blockIdx.y. The output
   pointers are the group's base in the batch arrays. As in msieve, the thread first
   writes each special-q's running product of q^2 mod p^2 into the root array (the p
   array for pp32_r64, when it writes values), as scratch it reads back while walking
   down. Both passes group consecutive roots by their special-q value. A new q
   whose square is the Montgomery identity modulo p^2 leaves the prefix unchanged.

   The entry for root m of the group's p_offset-th p, special-q i and offset plane n is
   at n * num_entries * num_specialq + i * num_entries + (the group's base) + m * num_p
   + p_offset. kValues: also write each entry's value, (i << shift) | p, into p_out. The
   host reference reads the values; the GPU engine leaves them out and takes i and p
   from the entry's position instead (stage1_gpu.cu), so it passes no p_out and no
   shift. */

template <bool kValues = true, bool kWide = false>
PS_HD void trans_pp32_r32(uint32_t p_offset, uint32_t tile, const uint32_t *p_array, uint32_t num_p,
                          const uint32_t *start_roots, uint32_t num_roots, uint32_t *p_out, uint32_t *roots_out,
                          const SpecialQ *q_batch, const SpecialQHi *q_hi, uint32_t num_specialq,
                          uint32_t specialq_block,
                          uint32_t num_entries, uint32_t shift, uint32_t num_aprog_vals,
                          bool quarter_offset = false)
{
    uint32_t p, pp, pp_w;
    uint32_t specialq_start, specialq_end;
    uint32_t q, qq_prod = 0, qq_prod_offset, curr_offset, q_count;
    uint32_t i, j, k, m, start_i, gcd, inv, curr_inv;
    uint32_t qroot, newroot;
    const SpecialQ *curr_q;
    uint64_t qv; /* the special-q value, as q is reused as an index below */
    uint64_t two64 = ~0ull; /* 2^64 mod p^2, once a wide q needs it (kWide only) */
    uint32_t aprog_stride;

    if (p_offset >= num_p)
        return;
    p = p_array[p_offset];
    pp = p * p;
    pp_w = montmul32_w(pp);
    const uint32_t positive_end = quarter_offset ? pp - pp / 4 : pp / 2 + 1;

    specialq_start = tile * specialq_block;
    specialq_end = specialq_start + specialq_block < num_specialq ? specialq_start + specialq_block : num_specialq;
    aprog_stride = num_entries * num_specialq;

    qq_prod_offset = specialq_start * num_entries + p_offset;
    curr_q = q_batch + specialq_start;

    qv = 0;
    j = 0;
    for (i = specialq_start; j == 0 && i < specialq_end; i++) {
        if (qv != curr_q->p) {
            qv = curr_q->p;
            gcd = s1_gcd_q<kWide>(p, qv);
            if (gcd == 1)
                j = qq_prod = (uint32_t)s1_q_pp<kWide>(*curr_q, q_hi, i, pp, two64);
        }
        roots_out[qq_prod_offset] = j;
        if (j == 0 && num_aprog_vals == 1) {
            for (uint32_t mm = 1; mm < num_roots; mm++)
                roots_out[qq_prod_offset + mm * num_p] = 0;
        }
        qq_prod_offset += num_entries;
        curr_q++;
    }
    if (j == 0)
        return;

    for (start_i = i - 1; i < specialq_end; i++) {
        if (qv != curr_q->p) {
            qv = curr_q->p;
            gcd = s1_gcd_q<kWide>(p, qv);
            if (gcd == 1)
                j = qq_prod = montmul32(qq_prod, (uint32_t)s1_q_pp<kWide>(*curr_q, q_hi, i, pp, two64), pp, pp_w);
            else
                j = 0;
        }
        roots_out[qq_prod_offset] = j;
        if (j == 0 && num_aprog_vals == 1) {
            for (uint32_t mm = 1; mm < num_roots; mm++)
                roots_out[qq_prod_offset + mm * num_p] = 0;
        }
        qq_prod_offset += num_entries;
        curr_q++;
    }

    inv = modinv32(qq_prod, pp);
    inv = montmul32(inv, montmul32_r(pp), pp, pp_w);
    qq_prod_offset -= num_entries;

    for (i--; i > start_i; i--) {
        const uint32_t curr_qq_prod = roots_out[qq_prod_offset];
        if (curr_qq_prod > 0)
            break;
        qq_prod_offset -= num_entries;
    }

    curr_offset = qq_prod_offset - num_entries;
    q = i;
    q_count = 1;

    for (i--; (int32_t)i >= (int32_t)start_i; i--, curr_offset -= num_entries) {
        const uint32_t curr_qq_prod = roots_out[curr_offset];
        if (curr_qq_prod == 0) {
            continue;
        } else if (q_batch[i].p == q_batch[i + 1].p) {
            q_count++;
            continue;
        }
        curr_inv = montmul32(curr_qq_prod, inv, pp, pp_w);
        inv = montmul32(inv, (uint32_t)s1_q_pp<kWide>(q_batch[q], q_hi, q, pp, two64), pp, pp_w);
        do {
            qroot = (uint32_t)s1_q_root<kWide>(q_batch[q], q_hi, q, pp, two64);
            for (j = qq_prod_offset, k = p_offset, m = 0; m < num_roots; j += num_p, k += num_p, m++) {
                newroot = modsub32(start_roots[k], qroot, pp);
                newroot = montmul32(newroot, curr_inv, pp, pp_w);
                if (num_aprog_vals == 1) {
                    if (newroot >= positive_end)
                        newroot -= pp;
                    if constexpr (kValues) p_out[j] = (q << shift) | p;
                    roots_out[j] = newroot;
                } else {
                    uint32_t r = j;
                    newroot -= pp * (num_aprog_vals / 2);
                    for (uint32_t n = 0; n < num_aprog_vals; n++) {
                        if constexpr (kValues) p_out[r] = (q << shift) | p;
                        roots_out[r] = newroot;
                        r += aprog_stride;
                        newroot += pp;
                    }
                }
            }
            q--;
            qq_prod_offset -= num_entries;
        } while (--q_count);
        q = i;
        q_count = 1;
        qq_prod_offset = curr_offset;
    }

    curr_inv = inv;
    while ((int32_t)q >= (int32_t)start_i) {
        qroot = (uint32_t)s1_q_root<kWide>(q_batch[q], q_hi, q, pp, two64);
        for (j = qq_prod_offset, k = p_offset, m = 0; m < num_roots; j += num_p, k += num_p, m++) {
            newroot = modsub32(start_roots[k], qroot, pp);
            newroot = montmul32(newroot, curr_inv, pp, pp_w);
            if (num_aprog_vals == 1) {
                if (newroot >= positive_end)
                    newroot -= pp;
                if constexpr (kValues) p_out[j] = (q << shift) | p;
                roots_out[j] = newroot;
            } else {
                uint32_t r = j;
                newroot -= pp * (num_aprog_vals / 2);
                for (uint32_t n = 0; n < num_aprog_vals; n++) {
                    if constexpr (kValues) p_out[r] = (q << shift) | p;
                    roots_out[r] = newroot;
                    r += aprog_stride;
                    newroot += pp;
                }
            }
        }
        q--;
        qq_prod_offset -= num_entries;
    }
}

/* pp32_r64's scratch for the running products: msieve's p_out; without the values, the
   root array's slot for the first root, where the other two kernels keep theirs (so the
   GPU's transform needs no p_out at all). Either way a row's scratch is read before the
   walk down writes that row's roots. */
#define S1_PP32R64_SCRATCH_SET(off, v)                                                                          \
    do {                                                                                                       \
        if constexpr (kValues)                                                                                 \
            p_out[off] = (v);                                                                                  \
        else                                                                                                   \
            roots_out[off] = (v);                                                                              \
    } while (0)
#define S1_PP32R64_SCRATCH(off) (kValues ? p_out[off] : (uint32_t)roots_out[off])

template <bool kValues = true, bool kWide = false>
PS_HD void trans_pp32_r64(uint32_t p_offset, uint32_t tile, const uint32_t *p_array, uint32_t num_p,
                          const uint32_t *start_roots, uint32_t num_roots, uint32_t *p_out, uint64_t *roots_out,
                          const SpecialQ *q_batch, const SpecialQHi *q_hi, uint32_t num_specialq,
                          uint32_t specialq_block,
                          uint32_t num_entries, uint32_t shift, uint32_t num_aprog_vals,
                          bool quarter_offset = false)
{
    uint32_t p, pp, pp_w;
    uint32_t specialq_start, specialq_end;
    uint32_t q, qq_prod = 0, qq_prod_offset, curr_offset, q_count;
    uint32_t i, j, k, m, start_i, gcd, inv, curr_inv;
    uint32_t qroot, newroot;
    const SpecialQ *curr_q;
    uint64_t qv; /* the special-q value, as q is reused as an index below */
    uint64_t two64 = ~0ull; /* 2^64 mod p^2, once a wide q needs it (kWide only) */
    uint32_t aprog_stride;

    if (p_offset >= num_p)
        return;
    p = p_array[p_offset];
    pp = p * p;
    pp_w = montmul32_w(pp);
    const uint32_t positive_end = quarter_offset ? pp - pp / 4 : pp / 2 + 1;

    specialq_start = tile * specialq_block;
    specialq_end = specialq_start + specialq_block < num_specialq ? specialq_start + specialq_block : num_specialq;
    aprog_stride = num_entries * num_specialq;

    qq_prod_offset = specialq_start * num_entries + p_offset;
    curr_q = q_batch + specialq_start;

    qv = 0;
    j = 0;
    for (i = specialq_start; j == 0 && i < specialq_end; i++) {
        if (qv != curr_q->p) {
            qv = curr_q->p;
            gcd = s1_gcd_q<kWide>(p, qv);
            if (gcd == 1)
                j = qq_prod = (uint32_t)s1_q_pp<kWide>(*curr_q, q_hi, i, pp, two64);
        }
        S1_PP32R64_SCRATCH_SET(qq_prod_offset, j);
        if (j == 0 && num_aprog_vals == 1) {
            for (uint32_t mm = 0; mm < num_roots; mm++)
                roots_out[qq_prod_offset + mm * num_p] = 0;
        }
        qq_prod_offset += num_entries;
        curr_q++;
    }
    if (j == 0)
        return;

    for (start_i = i - 1; i < specialq_end; i++) {
        if (qv != curr_q->p) {
            qv = curr_q->p;
            gcd = s1_gcd_q<kWide>(p, qv);
            if (gcd == 1)
                j = qq_prod = montmul32(qq_prod, (uint32_t)s1_q_pp<kWide>(*curr_q, q_hi, i, pp, two64), pp, pp_w);
            else
                j = 0;
        }
        S1_PP32R64_SCRATCH_SET(qq_prod_offset, j);
        if (j == 0 && num_aprog_vals == 1) {
            for (uint32_t mm = 0; mm < num_roots; mm++)
                roots_out[qq_prod_offset + mm * num_p] = 0;
        }
        qq_prod_offset += num_entries;
        curr_q++;
    }

    inv = modinv32(qq_prod, pp);
    inv = montmul32(inv, montmul32_r(pp), pp, pp_w);
    qq_prod_offset -= num_entries;

    for (i--; i > start_i; i--) {
        const uint32_t curr_qq_prod = S1_PP32R64_SCRATCH(qq_prod_offset);
        if (curr_qq_prod > 0)
            break;
        qq_prod_offset -= num_entries;
    }

    curr_offset = qq_prod_offset - num_entries;
    q = i;
    q_count = 1;

    for (i--; (int32_t)i >= (int32_t)start_i; i--, curr_offset -= num_entries) {
        const uint32_t curr_qq_prod = S1_PP32R64_SCRATCH(curr_offset);
        if (curr_qq_prod == 0) {
            continue;
        } else if (q_batch[i].p == q_batch[i + 1].p) {
            q_count++;
            continue;
        }
        curr_inv = montmul32(curr_qq_prod, inv, pp, pp_w);
        inv = montmul32(inv, (uint32_t)s1_q_pp<kWide>(q_batch[q], q_hi, q, pp, two64), pp, pp_w);
        do {
            qroot = (uint32_t)s1_q_root<kWide>(q_batch[q], q_hi, q, pp, two64);
            for (j = qq_prod_offset, k = p_offset, m = 0; m < num_roots; j += num_p, k += num_p, m++) {
                newroot = modsub32(start_roots[k], qroot, pp);
                newroot = montmul32(newroot, curr_inv, pp, pp_w);
                if (num_aprog_vals == 1) {
                    if constexpr (kValues) p_out[j] = (q << shift) | p;
                    roots_out[j] = (uint64_t)newroot - (newroot >= positive_end ? pp : 0);
                } else {
                    uint64_t newroot64 = newroot;
                    uint32_t r = j;
                    newroot64 -= (uint64_t)pp * (num_aprog_vals / 2);
                    for (uint32_t n = 0; n < num_aprog_vals; n++) {
                        if constexpr (kValues) p_out[r] = (q << shift) | p;
                        roots_out[r] = newroot64;
                        r += aprog_stride;
                        newroot64 += pp;
                    }
                }
            }
            q--;
            qq_prod_offset -= num_entries;
        } while (--q_count);
        q = i;
        q_count = 1;
        qq_prod_offset = curr_offset;
    }

    curr_inv = inv;
    while ((int32_t)q >= (int32_t)start_i) {
        qroot = (uint32_t)s1_q_root<kWide>(q_batch[q], q_hi, q, pp, two64);
        for (j = qq_prod_offset, k = p_offset, m = 0; m < num_roots; j += num_p, k += num_p, m++) {
            newroot = modsub32(start_roots[k], qroot, pp);
            newroot = montmul32(newroot, curr_inv, pp, pp_w);
            if (num_aprog_vals == 1) {
                if constexpr (kValues) p_out[j] = (q << shift) | p;
                roots_out[j] = (uint64_t)newroot - (newroot >= positive_end ? pp : 0);
            } else {
                uint64_t newroot64 = newroot;
                uint32_t r = j;
                newroot64 -= (uint64_t)pp * (num_aprog_vals / 2);
                for (uint32_t n = 0; n < num_aprog_vals; n++) {
                    if constexpr (kValues) p_out[r] = (q << shift) | p;
                    roots_out[r] = newroot64;
                    r += aprog_stride;
                    newroot64 += pp;
                }
            }
        }
        q--;
        qq_prod_offset -= num_entries;
    }
}

#undef S1_PP32R64_SCRATCH_SET
#undef S1_PP32R64_SCRATCH

/* kNR: the roots a progression has, when the caller knows it at compile time, so the
   scaled starts hoist into registers instead of one montmul64 per root per record. The
   progression groups carry 1, 5 or 25 roots (search.cpp); 5 is the one that pays, since
   1 already hoists through the runtime branch below and 25 would not fit in registers.
   kNR = 0 means num_roots is whatever the argument says. **The caller must pass
   num_roots == kNR when kNR is nonzero**: the hoisted loop writes kNR slots. */
template <bool kValues = true, bool kWide = false, bool kOnePlane = false, unsigned kNR = 0>
PS_HD void trans_pp64_r64(uint32_t p_offset, uint32_t tile, const uint32_t *p_array, uint32_t num_p, PpInfo pp_info,
                          const uint64_t *start_roots, uint32_t num_roots, uint32_t *p_out, int64_t *roots_out,
                          const SpecialQ *q_batch, const SpecialQHi *q_hi, uint32_t num_specialq,
                          uint32_t specialq_block,
                          uint32_t num_entries, uint32_t shift, uint32_t num_aprog_vals,
                          bool quarter_offset = false)
{
    uint32_t p, pp_w, p_offset_ = p_offset;
    uint64_t pp, qq_prod = 0, qscaled, write_val;
    uint32_t specialq_start, specialq_end;
    uint32_t q, qq_prod_offset, curr_offset, q_count;
    uint32_t i, j, k, m, start_i;
    uint64_t inv, curr_inv;
    uint64_t ss[kNR ? kNR : 1] = {0}; /* the group's scaled starts; ss[0] alone when kNR == 0 */
    uint32_t val = 0; /* (q index << shift) | p, kValues only */
    const SpecialQ *curr_q;
    uint64_t qv; /* the special-q value, as q is reused as an index below */
#if !PS_TRANS_R2
    uint64_t two64 = ~0ull; /* 2^64 mod p^2, once a wide q needs it (kWide only) */
#endif
    uint32_t aprog_stride;

    if (p_offset_ >= num_p)
        return;
    p = p_array[p_offset_];
    pp = (uint64_t)p * p;
    pp_w = montmul32_w((uint32_t)pp);
#if PS_TRANS_R2
    /* R^2 mod p^2, and from it 2^64 mod p^2: the inversion below needs the first and
       every q^2 reduction the second, so neither is an added cost */
    const uint64_t r1 = montmul64(pp_info.r2[p_offset_], 1u, pp, pp_w);
#endif
    /* this p is coprime to every special-q, so gcd(p, q) is a known 1 and the s1_gcd_q
       calls below are skipped (PpInfo). Only those: the zero-product bookkeeping around
       them stays compiled in and is simply never taken, this being a runtime flag rather
       than a template parameter. One launch per group was kept deliberately -- splitting
       each into a composite and a prime launch would about double the launch count, some
       54,330 to 109,000 on a C217 window, an estimated 0.3 s against the 1.12 s the skip
       itself turned out to be worth there (measurements/20261226_transform_coprime/).
       Holding the flag costs no registers: all 24 pp64 instances have the same counts
       with it as without (measured 2026-12-26). One warp a group straddles the boundary
       and diverges; the rest take one side of it, consecutive threads holding
       consecutive p. */
    const bool coprime = p_offset_ >= pp_info.coprime_from;
    const uint64_t positive_end = quarter_offset ? pp - pp / 4 : pp / 2 + 1;

    specialq_start = tile * specialq_block;
    specialq_end = specialq_start + specialq_block < num_specialq ? specialq_start + specialq_block : num_specialq;
    aprog_stride = num_entries * num_specialq;

    qq_prod_offset = specialq_start * num_entries + p_offset_;
    curr_q = q_batch + specialq_start;

    qv = 0;
    write_val = 0;
    for (i = specialq_start; write_val == 0 && i < specialq_end; i++) {
        if (qv != curr_q->p) {
            qv = curr_q->p;
            if (coprime || s1_gcd_q<kWide>(p, qv) == 1)
#if PS_TRANS_R2
                write_val = qq_prod = s1_q_pp_mont<kWide>(*curr_q, q_hi, i, pp, pp_w, r1);
#else
                write_val = qq_prod = s1_q_pp<kWide>(*curr_q, q_hi, i, pp, two64);
#endif
        }
        roots_out[qq_prod_offset] = (int64_t)write_val;
        if (write_val == 0 && num_aprog_vals == 1) {
            for (uint32_t mm = 1; mm < num_roots; mm++)
                roots_out[qq_prod_offset + mm * num_p] = 0;
        }
        qq_prod_offset += num_entries;
        curr_q++;
    }
    if (write_val == 0)
        return;

    for (start_i = i - 1; i < specialq_end; i++) {
        if (qv != curr_q->p) {
            qv = curr_q->p;
            if (coprime || s1_gcd_q<kWide>(p, qv) == 1)
#if PS_TRANS_R2
                write_val = qq_prod =
                    montmul64(qq_prod, s1_q_pp_mont<kWide>(*curr_q, q_hi, i, pp, pp_w, r1), pp, pp_w);
#else
                write_val = qq_prod = montmul64(qq_prod, s1_q_pp<kWide>(*curr_q, q_hi, i, pp, two64), pp, pp_w);
#endif
            else
                write_val = 0;
        }
        roots_out[qq_prod_offset] = (int64_t)write_val;
        if (write_val == 0 && num_aprog_vals == 1) {
            for (uint32_t mm = 1; mm < num_roots; mm++)
                roots_out[qq_prod_offset + mm * num_p] = 0;
        }
        qq_prod_offset += num_entries;
        curr_q++;
    }

#if PS_TRANS_R2
    /* Read again rather than kept live from the top. This is NOT free, and an earlier
       comment here wrongly said ptxas folds the two reads together: the loops above store
       through roots_out, an int64_t * that may legally alias this const uint64_t * (signed
       and unsigned variants of one type are allowed to alias), so CSE of this load is
       illegal and it is a real second global load. Equal register counts, which is what
       that claim rested on, cannot tell a folded load from a reloaded one. Measured
       2026-12-26 by building both ways: hoisting one named value to the top removes 6 LDG
       from the translation unit, one per r64 instance, and arm 0 is untouched either way.
       Left as is so the shipped code is the code the A/B measured, and because C217 runs
       the short path exclusively; worth taking with the next gate run.
       trans_short.h has no intervening store, so only there is the pair foldable. */
    const uint64_t pp_r = pp_info.r2[p_offset_];
#else
    const uint64_t pp_r = montmul64_r(pp, pp_w);
#endif
#if PS_TRANS_HENSEL
    inv = modinv_pp_mont(qq_prod, p, pp, pp_w, pp_r);
#else
    inv = modinv64(qq_prod, pp);
    inv = montmul64(inv, pp_r, pp, pp_w);
#endif
    qq_prod_offset -= num_entries;

    for (i--; i > start_i; i--) {
        /* a valid 64-bit prefix can have zero low 32 bits */
        const uint64_t curr_qq_prod = (uint64_t)roots_out[qq_prod_offset];
        if (curr_qq_prod > 0)
            break;
        qq_prod_offset -= num_entries;
    }

    curr_offset = qq_prod_offset - num_entries;
    q = i;
    q_count = 1;

    for (i--; (int32_t)i >= (int32_t)start_i; i--, curr_offset -= num_entries) {
        const uint64_t curr_qq_prod = (uint64_t)roots_out[curr_offset];
        if (curr_qq_prod == 0) {
            continue;
        } else if (q_batch[i].p == q_batch[i + 1].p) {
            q_count++;
            continue;
        }
        curr_inv = montmul64(curr_qq_prod, inv, pp, pp_w);
#if PS_TRANS_R2
        inv = montmul64(inv, s1_q_pp_mont<kWide>(q_batch[q], q_hi, q, pp, pp_w, r1), pp, pp_w);
#else
        inv = montmul64(inv, s1_q_pp<kWide>(q_batch[q], q_hi, q, pp, two64), pp, pp_w);
#endif
        /* the group's scaled starts: curr_inv is fixed here, so they are the record loop's */
        s1_hoist_starts<kNR>(ss, start_roots, p_offset_, num_p, num_roots, curr_inv, pp, pp_w);
        do {
            qscaled = s1_q_root_scaled<kWide>(q_batch[q], q_hi, q, pp, pp_w, curr_inv);
            if constexpr (kValues) val = (q << shift) | p;
            if constexpr (kNR != 0) {
                PS_UNROLL
                for (m = 0, j = qq_prod_offset; m < kNR; m++, j += num_p)
                    s1_write_entry<kValues, kOnePlane>(roots_out, p_out, j, modsub64(ss[m], qscaled, pp), val, pp,
                                                       positive_end, num_aprog_vals, aprog_stride);
            } else if (num_roots == 1) {
                s1_write_entry<kValues, kOnePlane>(roots_out, p_out, qq_prod_offset, modsub64(ss[0], qscaled, pp),
                                                   val, pp, positive_end, num_aprog_vals, aprog_stride);
            } else {
                for (j = qq_prod_offset, k = p_offset_, m = 0; m < num_roots; j += num_p, k += num_p, m++)
                    s1_write_entry<kValues, kOnePlane>(
                        roots_out, p_out, j,
                        modsub64(montmul64(start_roots[k], curr_inv, pp, pp_w), qscaled, pp), val, pp, positive_end,
                        num_aprog_vals, aprog_stride);
            }
            q--;
            qq_prod_offset -= num_entries;
        } while (--q_count);
        q = i;
        q_count = 1;
        qq_prod_offset = curr_offset;
    }

    curr_inv = inv;
    s1_hoist_starts<kNR>(ss, start_roots, p_offset_, num_p, num_roots, curr_inv, pp, pp_w);
    while ((int32_t)q >= (int32_t)start_i) {
        qscaled = s1_q_root_scaled<kWide>(q_batch[q], q_hi, q, pp, pp_w, curr_inv);
        if constexpr (kValues) val = (q << shift) | p;
        if constexpr (kNR != 0) {
            PS_UNROLL
            for (m = 0, j = qq_prod_offset; m < kNR; m++, j += num_p)
                s1_write_entry<kValues, kOnePlane>(roots_out, p_out, j, modsub64(ss[m], qscaled, pp), val, pp,
                                                   positive_end, num_aprog_vals, aprog_stride);
        } else if (num_roots == 1) {
            s1_write_entry<kValues, kOnePlane>(roots_out, p_out, qq_prod_offset, modsub64(ss[0], qscaled, pp), val,
                                               pp, positive_end, num_aprog_vals, aprog_stride);
        } else {
            for (j = qq_prod_offset, k = p_offset_, m = 0; m < num_roots; j += num_p, k += num_p, m++)
                s1_write_entry<kValues, kOnePlane>(roots_out, p_out, j,
                                                   modsub64(montmul64(start_roots[k], curr_inv, pp, pp_w), qscaled,
                                                            pp),
                                                   val, pp, positive_end, num_aprog_vals, aprog_stride);
        }
        q--;
        qq_prod_offset -= num_entries;
    }
}

}} // namespace ps::s1

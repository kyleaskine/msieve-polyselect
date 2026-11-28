/* Sign-and-size integers for the device LLL (sopt/lll_integral.h, through SzArith in
 * sopt/sopt_lll.h): GMP's representation in a fixed array. SzInt<L> keeps |value| in
 * limbs d[0..n-1] (32 bits each, d[n-1] != 0) and the sign in sz = +n or -n, so each
 * operation touches the limbs in use, not all L of them. On the GPU every integer lives
 * in local memory, and the LLL's values are mostly far narrower than the worst case its
 * width is sized for, so the two's-complement Int<L> (sopt/mpint.h), whose every
 * operation walks all L limbs, spent most of its time on zero limbs.
 *
 * Magnitudes up to 2^(32L) - 1; an operation whose result needs more returns false, and
 * its output is then undefined (the caller falls back to the exact host path). Limbs at
 * and above n are undefined.
 * Outputs may alias inputs except where noted (mul, div_exact, divmod_floor).
 *
 * Copyright 2026 the msieve-polyselect authors, LGPL-2.1+.
 */
#pragma once

#include "core/hd.h"
#include "sopt/mpint.h"

namespace ps { namespace dev {

template <int L> struct SzInt {
    int sz;        /* +-(limbs used); 0 for zero */
    uint32_t d[L]; /* magnitude, least significant limb first */
};

namespace sz {

PS_HD int iabs(int x)
{
    return x < 0 ? -x : x;
}

/* limbs of d[0..n-1] once leading zeros are dropped */
PS_HD int normalized(const uint32_t *d, int n)
{
    while (n > 0 && d[n - 1] == 0)
        n--;
    return n;
}

/* compare magnitudes of na and nb limbs (both normalized) */
PS_HD int ucmp_n(const uint32_t *a, int na, const uint32_t *b, int nb)
{
    if (na != nb)
        return na < nb ? -1 : 1;
    for (int i = na - 1; i >= 0; i--)
        if (a[i] != b[i])
            return a[i] < b[i] ? -1 : 1;
    return 0;
}

/* r = a + b on magnitudes with na >= nb; r may alias a or b (each limb is read before
 * it is written); the result's limbs, or -1 if it needs more than L */
template <int L> PS_HD int uadd(uint32_t *r, const uint32_t *a, int na, const uint32_t *b, int nb)
{
    uint64_t c = 0;
    int i = 0;
    for (; i < nb; i++) {
        c += (uint64_t)a[i] + b[i];
        r[i] = (uint32_t)c;
        c >>= 32;
    }
    for (; i < na; i++) {
        c += a[i];
        r[i] = (uint32_t)c;
        c >>= 32;
    }
    if (!c)
        return na;
    if (na >= L)
        return -1;
    r[na] = (uint32_t)c;
    return na + 1;
}

/* r = a - b on magnitudes with a >= b; r may alias a or b; the result's limbs */
PS_HD int usub(uint32_t *r, const uint32_t *a, int na, const uint32_t *b, int nb)
{
    int64_t c = 0; /* 0, or -1 for a borrow */
    int i = 0;
    for (; i < nb; i++) {
        c += (int64_t)a[i] - (int64_t)b[i];
        r[i] = (uint32_t)c;
        c >>= 32;
    }
    for (; i < na; i++) {
        c += a[i];
        r[i] = (uint32_t)c;
        c >>= 32;
    }
    return normalized(r, na);
}

/* d (n limbs) += 1; the result's limbs, or -1 if it needs more than L */
template <int L> PS_HD int uinc(uint32_t *d, int n)
{
    for (int i = 0; i < n; i++)
        if (++d[i] != 0)
            return n;
    if (n >= L)
        return -1;
    d[n] = 1;
    return n + 1;
}

/* d (n limbs, nonzero) -= 1; the result's limbs */
PS_HD int udec(uint32_t *d, int n)
{
    for (int i = 0; i < n; i++)
        if (d[i]-- != 0)
            break;
    return normalized(d, n);
}

template <int L> PS_HD void set_zero(SzInt<L> &r)
{
    r.sz = 0;
}

template <int L> PS_HD void set_one(SzInt<L> &r)
{
    r.sz = 1;
    r.d[0] = 1;
}

template <int L> PS_HD void set(SzInt<L> &r, const SzInt<L> &a)
{
    if (&r == &a)
        return;
    const int n = iabs(a.sz);
    for (int i = 0; i < n; i++)
        r.d[i] = a.d[i];
    r.sz = a.sz;
}

template <int L> PS_HD void exchange(SzInt<L> &a, SzInt<L> &b)
{
    const int na = iabs(a.sz), nb = iabs(b.sz), n = na > nb ? na : nb;
    for (int i = 0; i < n; i++) {
        const uint32_t t = a.d[i];
        a.d[i] = b.d[i];
        b.d[i] = t;
    }
    const int t = a.sz;
    a.sz = b.sz;
    b.sz = t;
}

template <int L> PS_HD int sgn(const SzInt<L> &a)
{
    return (a.sz > 0) - (a.sz < 0);
}

template <int L> PS_HD int cmp(const SzInt<L> &a, const SzInt<L> &b)
{
    /* a different size or sign decides: more limbs is larger if positive, smaller if negative */
    if (a.sz != b.sz)
        return a.sz < b.sz ? -1 : 1;
    const int c = ucmp_n(a.d, iabs(a.sz), b.d, iabs(b.sz));
    return a.sz < 0 ? -c : c;
}

/* r = a + b, or a - b if negate_b */
template <int L> PS_HD bool addsub(SzInt<L> &r, const SzInt<L> &a, const SzInt<L> &b, bool negate_b)
{
    const int sa = a.sz, sb = negate_b ? -b.sz : b.sz;
    const int na = iabs(sa), nb = iabs(sb);
    if (nb == 0) {
        set(r, a);
        return true;
    }
    if (na == 0) {
        set(r, b);
        r.sz = sb;
        return true;
    }
    if ((sa < 0) == (sb < 0)) {
        const int n = na >= nb ? uadd<L>(r.d, a.d, na, b.d, nb) : uadd<L>(r.d, b.d, nb, a.d, na);
        if (n < 0)
            return false;
        r.sz = sa < 0 ? -n : n;
        return true;
    }
    const int c = ucmp_n(a.d, na, b.d, nb);
    if (c == 0) {
        r.sz = 0;
    } else if (c > 0) {
        const int n = usub(r.d, a.d, na, b.d, nb);
        r.sz = sa < 0 ? -n : n;
    } else {
        const int n = usub(r.d, b.d, nb, a.d, na);
        r.sz = sb < 0 ? -n : n;
    }
    return true;
}

template <int L> PS_HD bool add(SzInt<L> &r, const SzInt<L> &a, const SzInt<L> &b)
{
    return addsub(r, a, b, false);
}

template <int L> PS_HD bool sub(SzInt<L> &r, const SzInt<L> &a, const SzInt<L> &b)
{
    return addsub(r, a, b, true);
}

template <int L> PS_HD bool neg(SzInt<L> &r, const SzInt<L> &a)
{
    set(r, a);
    r.sz = -a.sz;
    return true;
}

template <int L> PS_HD bool twice(SzInt<L> &r, const SzInt<L> &a)
{
    const int n = iabs(a.sz);
    uint32_t c = 0;
    for (int i = 0; i < n; i++) {
        const uint32_t x = a.d[i];
        r.d[i] = (x << 1) | c;
        c = x >> 31;
    }
    int m = n;
    if (c) {
        if (n >= L)
            return false;
        r.d[n] = c;
        m = n + 1;
    }
    r.sz = a.sz < 0 ? -m : m;
    return true;
}

/* r += 1 */
template <int L> PS_HD bool inc(SzInt<L> &r)
{
    if (r.sz >= 0) {
        const int n = uinc<L>(r.d, r.sz);
        if (n < 0)
            return false;
        r.sz = n;
    } else {
        r.sz = -udec(r.d, -r.sz);
    }
    return true;
}

/* r = a b; r aliases neither. Schoolbook: the first row is written, later rows add in,
 * so nothing needs clearing first. */
template <int L> PS_HD_CALL bool mul(SzInt<L> &r, const SzInt<L> &a, const SzInt<L> &b)
{
    const int na = iabs(a.sz), nb = iabs(b.sz);
    if (na == 0 || nb == 0) {
        r.sz = 0;
        return true;
    }
    if (na + nb - 1 > L)
        return false;
    for (int i = 0; i < na; i++) {
        const uint64_t ai = a.d[i];
        uint64_t c = 0;
        if (i == 0) {
            for (int j = 0; j < nb; j++) {
                c += ai * b.d[j];
                r.d[j] = (uint32_t)c;
                c >>= 32;
            }
        } else {
            for (int j = 0; j < nb; j++) {
                c += ai * b.d[j] + r.d[i + j];
                r.d[i + j] = (uint32_t)c;
                c >>= 32;
            }
        }
        /* limb i + nb; it exists only below L, and past L the carry must be 0 */
        if (i + nb < L)
            r.d[i + nb] = (uint32_t)c;
        else if (c)
            return false;
    }
    const int top = na + nb < L ? na + nb : L;
    const int n = normalized(r.d, top);
    r.sz = (a.sz < 0) != (b.sz < 0) ? -n : n;
    return true;
}

/* q = a / b, which must divide exactly (false otherwise, or if b = 0); q aliases neither */
template <int L> PS_HD_CALL bool div_exact(SzInt<L> &q, const SzInt<L> &a, const SzInt<L> &b)
{
    const int na = iabs(a.sz), nb = iabs(b.sz);
    if (nb == 0)
        return false;
    if (na == 0) {
        q.sz = 0;
        return true;
    }
    if (na < nb)
        return false; /* 0 < |a| < |b| */
    uint32_t rem[L];
    udivmod<L>(q.d, rem, a.d, na, b.d, nb);
    for (int i = 0; i < nb; i++)
        if (rem[i])
            return false;
    const int n = normalized(q.d, na - nb + 1);
    q.sz = (a.sz < 0) != (b.sz < 0) ? -n : n;
    return true;
}

/* q = floor(a / b), r = a - q b (the sign of b), as mpz_fdiv_qr; false if b = 0. q and r
 * are distinct and alias neither a nor b. */
template <int L>
PS_HD_CALL bool divmod_floor(SzInt<L> &q, SzInt<L> &r, const SzInt<L> &a, const SzInt<L> &b)
{
    const int na = iabs(a.sz), nb = iabs(b.sz);
    if (nb == 0)
        return false;
    const bool an = a.sz < 0, bn = b.sz < 0;
    int nq, nr;
    if (ucmp_n(a.d, na, b.d, nb) < 0) {
        nq = 0; /* |a| < |b| */
        for (int i = 0; i < na; i++)
            r.d[i] = a.d[i];
        nr = na;
    } else {
        udivmod<L>(q.d, r.d, a.d, na, b.d, nb);
        nq = normalized(q.d, na - nb + 1);
        nr = normalized(r.d, nb);
    }
    /* |a| = Q |b| + R with 0 <= R < |b| */
    if (an == bn || nr == 0) {
        q.sz = an != bn ? -nq : nq;
        r.sz = an ? -nr : nr;
        return true;
    }
    /* signs differ and R != 0: q = -(Q + 1), r = sign(b) (|b| - R) */
    nq = uinc<L>(q.d, nq);
    if (nq < 0)
        return false;
    q.sz = -nq;
    nr = usub(r.d, b.d, nb, r.d, nr);
    r.sz = bn ? -nr : nr;
    return true;
}

/* from the two's-complement Int<L> (whose magnitude always fits L limbs) */
template <int L, int N> PS_HD void from_int(SzInt<L> &r, const Int<N> &a)
{
    static_assert(L >= N, "the destination must hold the magnitude");
    const bool negative = is_neg(a);
    if (!negative) {
        for (int i = 0; i < N; i++)
            r.d[i] = a.w[i];
    } else {
        uint64_t c = 1;
        for (int i = 0; i < N; i++) {
            c += (uint64_t)(~a.w[i]);
            r.d[i] = (uint32_t)c;
            c >>= 32;
        }
    }
    const int n = normalized(r.d, N);
    r.sz = negative ? -n : n;
}

/* Truncating mantissa and binary exponent, as mpz_get_d_2exp. */
template <int L> PS_HD double fraction(const SzInt<L> &a, int &exponent)
{
    const int n = iabs(a.sz);
    if (!n) {
        exponent = 0;
        return 0.0;
    }
    exponent = 32 * n - clz32(a.d[n - 1]);
    const int shift = exponent > 53 ? exponent - 53 : 0;
    uint64_t top = 0;
    for (int i = n - 1; i >= shift / 32; --i) {
        if (i == shift / 32)
            top = (top << (32 - shift % 32)) | (a.d[i] >> (shift % 32));
        else
            top = (top << 32) | a.d[i];
    }
    const double value = ldexp((double)top, shift - exponent);
    return a.sz < 0 ? -value : value;
}

/* to the two's-complement Int<L>; false if it does not fit (|a| >= 2^(32L-1)) */
template <int L> PS_HD bool to_int(Int<L> &r, const SzInt<L> &a)
{
    const int n = iabs(a.sz);
    for (int i = 0; i < n; i++)
        r.w[i] = a.d[i];
    for (int i = n; i < L; i++)
        r.w[i] = 0;
    /* from_magnitude reads each limb before writing it, so it can work in place */
    return from_magnitude(r, r.w, a.sz < 0);
}

} // namespace sz

} } // namespace ps::dev

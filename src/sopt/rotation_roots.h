/* Add-only recovery for the quadratic in the ideal x^2*g rotation.
 * The double resultant and rational approximation are from CADO-NFS
 * polyselect/size_optimization.c, copyright the CADO-NFS authors, LGPL-2.1+.
 * Copyright 2026 the msieve-polyselect authors, LGPL-2.1+.
 */
#pragma once

#include "core/dpoly.h"

namespace ps {

constexpr double SOPT_MAX_VALUE_FOR_Q_ROOTS = 1e10;

namespace dev {

constexpr unsigned sopt_rationals_per_root = 16;

/* Take the first improving rational approximations with denominator at most 100,
 * as in CADO. Merge equal approximations across roots, since they give the same
 * translation equation. Close roots can straddle a rounding boundary. */
PS_HD void append_rotation_rationals(double *rationals, unsigned &count, double root)
{
    unsigned found = 0;
    double best_error = 2.0;
    for (double den = 1.0; found < sopt_rationals_per_root && den <= 100.0; den += 1.0) {
        const double rational = floor(den * root + 0.5) / den;
        const double error = fabs(root - rational);
        if (error >= best_error)
            continue;
        best_error = error;
        ++found;
        unsigned i = 0;
        while (i < count && rationals[i] != rational)
            ++i;
        if (i == count)
            rationals[count++] = rational;
    }
}

/* Keep the stock double solver and its root order, including near-solutions that
 * disappear when the resultant is computed exactly. */
PS_HD unsigned stock_rotation_roots(double *roots, double a5, double a4, double a3,
                                    double a2, double g1, double g0)
{
    DPoly res;
    res.c[2] = (5.0 * a5 * g0 - a4 * g1) * (5.0 * a5 * g0 - a4 * g1);
    res.c[1] = 8.0 * a4 * a4 * a4 * g0 - 30.0 * a3 * a4 * a5 * g0 + 50.0 * a2 * a5 * a5 * g0 -
               2.0 * a3 * a4 * a4 * g1 + 10.0 * a3 * a3 * a5 * g1 - 10.0 * a2 * a4 * a5 * g1;
    res.c[0] = -3.0 * a3 * a3 * a4 * a4 + 8.0 * a2 * a4 * a4 * a4 + 10.0 * a3 * a3 * a3 * a5 -
               30.0 * a2 * a3 * a4 * a5 + 25.0 * a2 * a2 * a5 * a5;
    res.deg = 2;
    dp_cleandeg(res, 2);
    if (res.deg < 0) {
        // Keep CADO's zero candidate without passing degree -1 to the root finder.
        roots[0] = 0.0;
        return 1;
    }
    return dp_compute_all_roots_with_bound(roots, res, SOPT_MAX_VALUE_FOR_Q_ROOTS);
}

/* Exact coefficients, factored to share products. With
 * u = 5*c5*g0 - c4*g1, s = 5*c5*c3 - 2*c4^2, t = 5*c5*c2 - c4*c3,
 * and b_k = 2*(g1*c3 - 2*g0*c4), the resultant is
 * u^2*r^2 + (s*b_k + 2*t*u)*r + t^2 + s*(2*c3^2 - 4*c2*c4).
 */
template <class A>
PS_HD bool rotation_resultant(typename A::T &a, typename A::T &b, typename A::T &c,
                              const typename A::T *f, const typename A::T *g)
{
    using T = typename A::T;
    T five, lead, u, s, t, bk, w, v;
    A::set_si(five, 5);
    if (!A::mul(lead, five, f[5]) ||
        !A::mul(w, lead, g[0]) || !A::mul(v, f[4], g[1]) || !A::sub(u, w, v) ||
        !A::mul(w, lead, f[3]) || !A::mul(v, f[4], f[4]) || !A::twice(v, v) || !A::sub(s, w, v) ||
        !A::mul(w, lead, f[2]) || !A::mul(v, f[4], f[3]) || !A::sub(t, w, v) ||
        !A::mul(w, g[1], f[3]) || !A::mul(v, g[0], f[4]) || !A::twice(v, v) ||
        !A::sub(bk, w, v) || !A::twice(bk, bk))
        return false;
    return A::mul(a, u, u) &&
           A::mul(w, s, bk) && A::mul(v, t, u) && A::twice(v, v) && A::add(b, w, v) &&
           A::mul(w, f[3], f[3]) && A::mul(v, f[2], f[4]) && A::twice(v, v) &&
           A::sub(w, w, v) && A::twice(w, w) &&
           A::mul(v, s, w) && A::mul(w, t, t) && A::add(c, w, v);
}

/* The stable floating formula below can round a root across a bound. For a nearby
 * root, evaluate p(x) and p'(x) exactly at that endpoint. On each side of the
 * vertex, the sign of p(x) tells whether the endpoint is inside the roots. */
template <class A>
PS_HD bool rotation_root_in_bound(bool &keep, double root, bool lower,
                                  const typename A::T &a, const typename A::T &b,
                                  const typename A::T &c)
{
    constexpr double bound = SOPT_MAX_VALUE_FOR_Q_ROOTS;
    /* Allow more than the binary64 rounding error of the scaled, cancellation-free formula. */
    if (fabs(fabs(root) - bound) > 64 * DBL_EPSILON * bound) {
        keep = fabs(root) <= bound;
        return true;
    }

    const bool left = root < 0;
    using T = typename A::T;
    T x, ax, slope, value, tmp;
    A::set_si(x, left ? -(int64_t)bound : (int64_t)bound);
    if (!A::mul(ax, a, x) || !A::add(tmp, ax, b) || !A::add(slope, tmp, ax) ||
        !A::mul(value, tmp, x) || !A::add(value, value, c))
        return false;
    const int p = A::sgn(value);
    const int dp = A::sgn(slope);
    if (A::sgn(a) == 0)
        keep = left ? p * dp <= 0 : p * dp >= 0;
    else if (left)
        keep = lower ? dp <= 0 && p >= 0 : dp <= 0 || p <= 0;
    else
        keep = lower ? dp >= 0 || p <= 0 : dp >= 0 && p >= 0;
    return true;
}

/* Append the bounded real roots. The integer arithmetic
 * decides the discriminant sign. Only the approximation passed to the stock
 * rational-approximation step uses binary64. The leading coefficient a is nonnegative. */
template <class A>
PS_HD bool append_rotation_roots(double *roots, unsigned &count, unsigned capacity,
                                 const typename A::T &a, const typename A::T &b, const typename A::T &c)
{
    using T = typename A::T;
    double exact[2];
    unsigned n = 1;
    int ea, eb, ec;
    if (A::sgn(a) == 0) {
        if (A::sgn(b) == 0)
            return true; /* a constant resultant has no isolated roots */
        const double fb = A::fraction(b, eb), fc = A::fraction(c, ec);
        exact[0] = ldexp(-fc / fb, ec - eb);
    } else {
        T disc, ac;
        if (!A::mul(disc, b, b) || !A::mul(ac, a, c) || !A::twice(ac, ac) ||
            !A::twice(ac, ac) || !A::sub(disc, disc, ac))
            return false;
        const int sign = A::sgn(disc);
        if (sign < 0)
            return true;
        const double fa = A::fraction(a, ea), fb = A::fraction(b, eb);
        if (sign == 0) {
            exact[0] = ldexp(-fb / fa, eb - ea - 1);
        } else {
            int ed;
            double fd = A::fraction(disc, ed);
            if (ed % 2) {
                fd *= 2.0;
                --ed;
            }
            const int es = ed / 2;
            const int scale = fb == 0.0 || es > eb ? es : eb;
            // q = -(b + copysign(sqrt(discriminant), b))/2, expressed at the common scale.
            const double q = -0.5 * (ldexp(fb, eb - scale) + copysign(ldexp(sqrt(fd), es - scale), fb));
            const double first = ldexp(q / fa, scale - ea);
            const double fc = A::fraction(c, ec);
            const double second = ldexp(fc / q, ec - scale);
            exact[0] = fb < 0.0 ? second : first;
            exact[1] = fb < 0.0 ? first : second;
            n = 2;
        }
    }

    for (unsigned j = 0; j < n; j++) {
        const double root = exact[j];
        bool keep;
        if (!rotation_root_in_bound<A>(keep, root, j == 0, a, b, c))
            return false;
        if (!keep)
            continue;
        constexpr double bound = SOPT_MAX_VALUE_FOR_Q_ROOTS;
        if (count == capacity)
            return false;
        roots[count++] = fmax(-bound, fmin(bound, root));
    }
    return true;
}

template <class A>
PS_HD_CALL bool recover_rotation_roots(double *roots, unsigned &count, unsigned capacity,
                                       const typename A::T *f, const typename A::T *g)
{
    typename A::T a, b, c;
    return rotation_resultant<A>(a, b, c, f, g) && append_rotation_roots<A>(roots, count, capacity, a, b, c);
}

} // namespace dev
} // namespace ps

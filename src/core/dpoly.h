/* Double-precision polynomials and real-root finding, ported from CADO-NFS
 * utils/double_poly.cpp expression for expression (the same Horner forms, bounds,
 * false-position and derivative-cascade root isolation), so the roots, and everything
 * derived from them, are the same doubles CADO gets. From msieve-s
 * stage23_gpu/include/dpoly.h, plus dp_mul and dp_add.
 *
 * Rounding: double_poly.cpp is C++ built with -O3 -march=native, and g++ contracts
 * multiply-adds even in ISO C++ mode. objdump of its object (CADO 0574bc39): every
 * Horner step of double_poly_eval is fused, false position computes a*pb fused with
 * -(b*pa), and double_poly_mul's h[i+j] += f[i]*g[j] is fused (34 FMAs, no separate
 * multiplies or adds). This project builds with automatic contraction disabled, so
 * exactly those operations are written as fma() here.
 *
 * Copyright 2008-2026 the CADO-NFS authors (utils/double_poly.cpp), LGPL-2.1+.
 */
#pragma once

#include <float.h>
#include <math.h>

#include "core/hd.h"

namespace ps {

enum { DP_MAX = 8 }; /* coefficients; enough for degree <= 7 */

struct DPoly {
    int deg;
    double c[DP_MAX];
};

/* double_poly_eval: acc = fma(acc, x, f[k]) for every Horner step */
PS_HD double dp_eval(const DPoly &p, const double x)
{
    if (p.deg < 0)
        return 0;
    double r = p.c[p.deg];
    for (int k = p.deg - 1; k >= 0; k--)
        r = fma(r, x, p.c[k]);
    return r;
}

PS_HD void dp_cleandeg(DPoly &f, int deg)
{
    for (; deg >= 0 && f.c[deg] == 0; deg--)
        ;
    f.deg = deg;
}

PS_HD void dp_derivative(DPoly &df, const DPoly &f)
{
    for (int n = 1; n <= f.deg; n++)
        df.c[n - 1] = f.c[n] * (double)n;
    df.deg = f.deg - 1;
}

/* double_poly_mul: h[i+j] = fma(f[i], g[j], h[i+j]), i outer, j inner, from zero.
 * The caller guarantees f.deg + g.deg < DP_MAX. */
PS_HD void dp_mul(DPoly &h, const DPoly &f, const DPoly &g)
{
    h.deg = f.deg + g.deg;
    for (int k = 0; k <= h.deg; k++)
        h.c[k] = 0;
    for (int i = 0; i <= f.deg; i++)
        for (int j = 0; j <= g.deg; j++)
            h.c[i + j] = fma(f.c[i], g.c[j], h.c[i + j]);
}

/* double_poly_add, cleaning leading zero coefficients */
PS_HD void dp_add(DPoly &h, const DPoly &f, const DPoly &g)
{
    const int d = f.deg > g.deg ? f.deg : g.deg;
    int i = 0;
    for (; i <= f.deg && i <= g.deg; ++i)
        h.c[i] = f.c[i] + g.c[i];
    for (; i <= f.deg; ++i)
        h.c[i] = f.c[i];
    for (; i <= g.deg; ++i)
        h.c[i] = g.c[i];
    dp_cleandeg(h, d);
}

PS_HD double dp_dichotomy(const DPoly &p, double a, double b, double sa)
{
    double s;
    for (;;) {
        s = (a + b) * 0.5;
        if (s == a || s == b)
            return s;
        if (dp_eval(p, s) * sa > 0)
            a = s;
        else
            b = s;
    }
}

/* weighted false position on [a, b], assuming a single sign change */
PS_HD double dp_falseposition(const DPoly &p, double a, double b, double pa)
{
    double pb;
    int side = 0;
    const double a0 = a, b0 = b, pa0 = pa;
    pb = dp_eval(p, b);
    for (;;) {
        /* as CADO's compiled code: b*pa rounded, a*pb fused (vmulsd + vfmsub231sd) */
        double s = fma(a, pb, -(b * pa)) / (pb - pa);
        double middle = (a + b) * 0.5;
        if (s < a || s > b || ((s == a || s == b) && !(middle == a || middle == b)))
            s = middle;
        if (s == a || s == b)
            return s;
        const double ps = dp_eval(p, s);
        if (ps * pa > 0) {
            a = s;
            pa = ps;
            if (side == 1)
                pb /= 2;
            side = 1;
        } else {
            b = s;
            pb = ps;
            if (side == -1)
                pa /= 2;
            side = -1;
        }
        if (isnan(b))
            return dp_dichotomy(p, a0, b0, pa0);
    }
}

PS_HD unsigned dp_recurse_roots(const DPoly &poly, double *roots, const unsigned sign_changes,
                                const double s)
{
    unsigned new_sign_changes = 0;
    if (poly.deg <= 0) {
    } else if (poly.deg == 1) {
        if (poly.c[0] * dp_eval(poly, s) < 0) {
            new_sign_changes = 1;
            roots[0] = -poly.c[0] / poly.c[1];
        }
    } else {
        double a = 0.0;
        double va = poly.c[0];
        for (unsigned l = 0; l <= sign_changes; l++) {
            const double b = (l < sign_changes) ? roots[l] : s;
            const double vb = dp_eval(poly, b);
            if (va * vb < 0)
                roots[new_sign_changes++] = dp_falseposition(poly, a, b, va);
            a = b;
            va = vb;
        }
    }
    return new_sign_changes;
}

/* bound on the positive roots (double_poly_bound_roots) */
PS_HD double dp_bound_roots(const DPoly &p)
{
    const int d = p.deg;
    /* dp_cleandeg gives deg = -1 for an all-zero polynomial, and p.c[d] would then read
       before the array: this is the uninitialized value g++ warns about at -O3.
       The test is d < 0 rather than d == -1 on purpose, because deg can be below -1.
       dp_mul sets h.deg = f.deg + g.deg and does not clean, so two empty operands give
       -2, which dp_add's cleandeg(h, -2) then leaves alone -- reachable at norms.h:161
       through L2_combined_skewness2_d when both skewness numerators clean to empty.
       The distinction matters: c is at offset 8 of DPoly, so c[-1] lands on deg itself
       and stays inside the object, while c[-2] is 8 bytes before it. Guarded the way
       dp_compute_roots below already guards d <= 0. Every caller feeds this bound into
       dp_compute_roots, which returns 0 roots for such a polynomial, and each of them
       treats 0 roots as the documented failure -- so the value here only has to be finite
       and cannot change a result that was previously well defined. */
    if (d < 0)
        return 1.0;
    DPoly q;
    double s = p.c[d] > 0 ? 1.0 : -1.0;
    for (int i = 0; i < d; i++)
        q.c[i] = (s * p.c[i] < 0) ? s * p.c[i] : 0.0;
    q.c[d] = fabs(p.c[d]);
    q.deg = d;
    dp_cleandeg(q, d);
    s = 1.0;
    while (dp_eval(q, s) < 0)
        s = s + s;
    return s;
}

/* all roots in (0, s] (double_poly_compute_roots) */
PS_HD unsigned dp_compute_roots(double *roots, const DPoly &poly, double s)
{
    const int d = poly.deg;
    if (d <= 0)
        return 0;
    DPoly dg[DP_MAX];
    dg[0] = poly;
    for (int k = 1; k < d; k++)
        dp_derivative(dg[k], dg[k - 1]);
    unsigned sign_changes = 0;
    for (int k = d; k > 0; k--)
        sign_changes = dp_recurse_roots(dg[k - 1], roots, sign_changes, s);
    return sign_changes;
}

PS_HD void dp_neg_x(DPoly &r, const DPoly &s)
{
    int i;
    r.deg = s.deg;
    for (i = 0; i < s.deg; i += 2) {
        r.c[i] = s.c[i];
        r.c[i + 1] = -s.c[i + 1];
    }
    if (i == s.deg)
        r.c[i] = s.c[i];
}

/* all real roots with |root| <= B (double_poly_compute_all_roots_with_bound) */
PS_HD unsigned dp_compute_all_roots_with_bound(double *roots, const DPoly &poly, double B)
{
    double bound = dp_bound_roots(poly);
    bound = (B < bound) ? B : bound; /* std::min(bound, B) */
    const unsigned nr_roots_pos = dp_compute_roots(roots, poly, bound);
    DPoly t;
    dp_neg_x(t, poly);
    bound = dp_bound_roots(t);
    bound = (B < bound) ? B : bound;
    unsigned nr_roots_neg = dp_compute_roots(roots + nr_roots_pos, t, bound);
    for (unsigned i = 0; i < nr_roots_neg; i++)
        roots[nr_roots_pos + i] *= -1.;
    if (poly.c[0] == 0.0)
        roots[nr_roots_pos + nr_roots_neg++] = 0.0;
    return nr_roots_pos + nr_roots_neg;
}

PS_HD unsigned dp_compute_all_roots(double *roots, const DPoly &poly)
{
    return dp_compute_all_roots_with_bound(roots, poly, DBL_MAX);
}

} // namespace ps

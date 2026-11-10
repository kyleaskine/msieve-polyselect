/* CADO's circular L2 lognorm, L2 skewness and combined skewness
 * (polyselect/polyselect_norms.c), ported expression for expression. That file is C99
 * and unfused; the polynomial products and root finding it calls are in
 * double_poly.cpp, which is fused, and core/dpoly.h reproduces that. Coefficients
 * enter as doubles converted from the exact integers with mpz_get_d semantics
 * (truncation), as CADO's double_poly_set_mpz_poly. L2_lognorm_d, the derivative
 * numerator and L2_skewness_d are from msieve-s stage23_gpu/include/norms.h.
 *
 * Copyright 2008-2026 the CADO-NFS authors (polyselect/polyselect_norms.c), LGPL-2.1+.
 */
#pragma once

#include <stdint.h>

#include "core/dpoly.h"
#include "core/host_log.h"

namespace ps {

/* coeffs_integral[d][k] from polyselect_norms.c, rows d = 0..8 */
#define PS_COEFFS_INTEGRAL                                                               \
    {                                                                                    \
        {1}, {2}, {1, 6}, {4, 20}, {3, 10, 70}, {12, 28, 252}, {10, 28, 84, 924},        \
            {40, 72, 264, 3432}, {35, 90, 198, 858, 12870},                              \
    }
#ifdef __CUDACC__
__constant__ uint32_t ps_coeffs_integral_dev[9][5] = PS_COEFFS_INTEGRAL;
#endif
static const uint32_t ps_coeffs_integral_host[9][5] = PS_COEFFS_INTEGRAL;

PS_HD uint32_t coeffs_integral(int d, int k)
{
#ifdef __CUDA_ARCH__
    return ps_coeffs_integral_dev[d][k];
#else
    return ps_coeffs_integral_host[d][k];
#endif
}

/* The host's own log on the host; on the device, the glibc port (core/host_log.h) that
 * check_device (core/host_log_check.h) selected, so device norms equal host norms. Each
 * .cu file whose kernels use these norms must run check_device itself: the selection is
 * per file, and an unchecked file's kernels trap. */
PS_HD double norms_log(double x)
{
    return matched_log::log(x);
}

PS_HD double L2_lognorm_d(const DPoly &p, double s)
{
    const double *a = p.c;
    const int d = p.deg;
    const double invs = 1.0 / s;
    const double s2 = s * s;
    const double is2 = invs * invs;
    double tt = 0;
    double u0 = (d & 1) ? invs : 1;
    double u1 = (d & 1) ? s : 1;
    const int p0 = d / 2;
    const int p1 = d - p0;
    for (int k = 0; k <= d / 2; k++) {
        double t0 = 0;
        double t1 = 0;
        for (int i = 1; i <= d / 2 - k; i++) {
            t0 += a[p0 - k - i] * a[p0 - k + i];
            t1 += a[p1 + k - i] * a[p1 + k + i];
        }
        t0 = (2 * t0 + a[p0 - k] * a[p0 - k]) * u0;
        t1 = (2 * t1 + a[p1 + k] * a[p1 + k]) * u1;
        u0 *= is2;
        u1 *= s2;
        tt += (coeffs_integral(d, k)) * (t0 + t1);
    }
    tt = ldexp(tt * 3.14159265358979323846 / (double)(d + 1), -2 * d);
    if (isnan(tt) || isinf(tt))
        tt = DBL_MAX;
    return norms_log(tt) / 2;
}

PS_HD void L2_skewness_derivative_numerator(DPoly &dP, const DPoly &p)
{
    const double *a = p.c;
    const int d = p.deg;
    for (int k = 0; k <= d; k++) {
        double t0 = 0;
        for (int i = 1; i <= k && i <= d - k; i++)
            t0 += a[k - i] * a[k + i];
        t0 = (2 * t0 + a[k] * a[k]);
        const int dk = d - 2 * k;
        const int j = ((dk < 0 ? -dk : dk) - (d & 1)) / 2;
        t0 = t0 * coeffs_integral(d, j) * (2 * k - d);
        dP.c[k] = t0;
    }
    dP.deg = d;
    dp_cleandeg(dP, d);
}

/* L2_skewness_numerator: the L2 norm itself as a polynomial in s^2 */
PS_HD void L2_skewness_numerator(DPoly &dP, const DPoly &p)
{
    const double *a = p.c;
    const int d = p.deg;
    for (int k = 0; k <= d; k++) {
        double t0 = 0;
        for (int i = 1; i <= k && i <= d - k; i++)
            t0 += a[k - i] * a[k + i];
        t0 = (2 * t0 + a[k] * a[k]);
        const int dk = d - 2 * k;
        const int j = ((dk < 0 ? -dk : dk) - (d & 1)) / 2;
        t0 = t0 * coeffs_integral(d, j);
        if (2 * k != d)
            t0 /= 2;
        dP.c[k] = t0;
    }
    dP.deg = d;
    dp_cleandeg(dP, d);
}

/* L2_skewness: the s minimizing the L2 lognorm, or 0 if no extremum was found (CADO
 * asserts there; callers must treat 0 as a failure) */
PS_HD double L2_skewness_d(const DPoly &P)
{
    DPoly dP;
    double roots[DP_MAX];
    L2_skewness_derivative_numerator(dP, P);
    const double B = dp_bound_roots(dP);
    const unsigned nroots = dp_compute_roots(roots, dP, B + 1);
    if (nroots < 1)
        return 0.0;
    double best_s = sqrt(roots[0]);
    if (nroots > 1) {
        double l = L2_lognorm_d(P, best_s);
        for (unsigned i = 1; i < nroots; i++) {
            const double s = sqrt(roots[i]);
            const double li = L2_lognorm_d(P, s);
            if (li < l) {
                best_s = s;
                l = li;
            }
        }
    }
    return best_s;
}

/* L2_combined_skewness2(F, G): the s minimizing lognorm(F, s) + lognorm(G, s), or 0 if
 * no extremum was found (CADO then reads an uninitialized root; callers must treat 0
 * as a failure). Note the argument order: cado_poly_set_skewness_if_undefined passes
 * the rational polynomial first. deg F + deg G must be below DP_MAX. */
PS_HD double L2_combined_skewness2_d(const DPoly &F, const DPoly &G)
{
    DPoly QF, dQF, QG, dQG, S, t;
    L2_skewness_numerator(QF, F);
    L2_skewness_derivative_numerator(dQF, F);
    L2_skewness_numerator(QG, G);
    L2_skewness_derivative_numerator(dQG, G);
    dp_mul(S, dQF, QG);
    dp_mul(t, QF, dQG);
    dp_add(S, S, t);

    double roots[DP_MAX];
    const double B = dp_bound_roots(S);
    const unsigned nroots = dp_compute_roots(roots, S, B + 1);
    if (nroots < 1)
        return 0.0;
    double best_s = sqrt(roots[0]);
    if (nroots > 1) {
        double l = L2_lognorm_d(F, best_s) + L2_lognorm_d(G, best_s);
        for (unsigned i = 1; i < nroots; i++) {
            const double s = sqrt(roots[i]);
            const double li = L2_lognorm_d(F, s) + L2_lognorm_d(G, s);
            if (li < l) {
                best_s = s;
                l = li;
            }
        }
    }
    return best_s;
}

} // namespace ps

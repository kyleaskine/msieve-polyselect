/* The L2 norms of src/score/norms.h on fixed-width integer coefficients, for the
 * device-capable size optimization (from msieve-s stage23_gpu/include/norms.h).
 * Coefficients become doubles with mpz_get_d semantics (get_d truncates). */
#pragma once

#include "score/norms.h"
#include "sopt/mpint.h"
#include "sopt/sopt_math.h"

namespace ps { namespace dev {

template <int L> PS_HD void dp_from_ints(DPoly &p, const Int<L> *f, int d)
{
    for (int i = 0; i <= d; i++)
        p.c[i] = get_d(f[i]);
    p.deg = d;
}

template <int L> PS_HD double L2_lognorm(const Int<L> *f, int d, double s)
{
    DPoly P;
    dp_from_ints(P, f, d);
    return L2_lognorm_d(P, s);
}

template <int L> PS_HD double L2_skewness(const Int<L> *f, int d)
{
    DPoly P;
    dp_from_ints(P, f, d);
    return L2_skewness_d(P);
}

template <int L> PS_HD double L2_skew_lognorm(const Int<L> *f, int d)
{
    DPoly P;
    dp_from_ints(P, f, d);
    return L2_lognorm_d(P, L2_skewness_d(P));
}

} } // namespace ps::dev

/* Ported from CADO-NFS polyselect/auxiliary.c (Copyright the CADO-NFS authors,
 * LGPL-2.1+). */
#include "score/stats.h"

#include <cmath>
#include <cstdio>

#include "score/alpha.h"
#include "score/norms.h"
#include "score/realroots.h"

namespace ps {

double L2_lognorm(const ZPoly &f, double s)
{
    return L2_lognorm_d(dpoly_from(f), s);
}

double L2_skewness(const ZPoly &f)
{
    const double s = L2_skewness_d(dpoly_from(f));
    if (!(s > 0))
        throw SkewnessError("L2_skewness: no extremum found");
    return s;
}

double combined_skewness(const PolyPair &p)
{
    if (p.f.deg() + p.g.deg() >= DP_MAX)
        throw SkewnessError("L2_combined_skewness2: degree too large for DPoly");
    const double s = L2_combined_skewness2_d(dpoly_from(p.g), dpoly_from(p.f));
    if (!(s > 0))
        throw SkewnessError("L2_combined_skewness2: no extremum found");
    return s;
}

void set_skewness_if_undefined(PolyPair &p)
{
    if (p.skew <= 0.0)
        p.skew = combined_skewness(p);
}

void expected_growth(RotationSpace &r, const ZPoly &f0, const ZPoly &g, int i,
                     double maxlognorm, double s)
{
    Mpz kmin, kmax, k;
    ZPoly f;
    double n2;

    /* negative side */
    mpz_set_si(kmin, -1);
    for (;;) {
        zpoly_rotate(f, f0, g, kmin, i);
        n2 = L2_lognorm(f, s);
        if (n2 > maxlognorm)
            break;
        mpz_mul_2exp(kmin, kmin, 1);
    }
    /* now kmin < k < kmin/2 */
    mpz_tdiv_q_2exp(kmax, kmin, 1);
    for (;;) {
        mpz_add(k, kmin, kmax);
        mpz_fdiv_q_2exp(k, k, 1); /* mpz_div_2exp */
        if (mpz_cmp(k, kmin) == 0 || mpz_cmp(k, kmax) == 0)
            break;
        zpoly_rotate(f, f0, g, k, i);
        n2 = L2_lognorm(f, s);
        if (n2 > maxlognorm)
            mpz_set(kmin, k);
        else
            mpz_set(kmax, k);
    }
    r.kmin = mpz_get_d(kmax);

    /* positive side */
    mpz_set_ui(kmax, 1);
    for (;;) {
        zpoly_rotate(f, f0, g, kmax, i);
        n2 = L2_lognorm(f, s);
        if (n2 > maxlognorm)
            break;
        mpz_mul_2exp(kmax, kmax, 1);
    }
    /* now kmax < k < kmax/2 */
    mpz_tdiv_q_2exp(kmin, kmax, 1);
    for (;;) {
        mpz_add(k, kmin, kmax);
        mpz_fdiv_q_2exp(k, k, 1);
        if (mpz_cmp(k, kmin) == 0 || mpz_cmp(k, kmax) == 0)
            break;
        zpoly_rotate(f, f0, g, k, i);
        n2 = L2_lognorm(f, s);
        if (n2 > maxlognorm)
            mpz_set(kmax, k);
        else
            mpz_set(kmin, k);
    }
    r.kmax = mpz_get_d(kmin);
}

double expected_rotation_gain(const ZPoly &f, const ZPoly &g)
{
    double S = 1.0, s, incr = 0.0;
    RotationSpace r;
    const double proj_alpha = get_alpha_projective(f, ALPHA_BOUND_SMALL);
    const double skew = L2_skewness(f);
    const double n = L2_lognorm(f, skew);

    for (int i = 0; 2 * i < f.deg(); i++) {
        expected_growth(r, f, g, i, n + NORM_MARGIN, skew);
        s = r.kmax - r.kmin + 1.0;
        S *= s;
        /* CADO: assume each non-zero rotation increases on average by NORM_MARGIN/2 */
        if (s >= 2.0)
            incr += NORM_MARGIN / 2.0;
    }
    return proj_alpha + expected_alpha(log(S)) + incr;
}

PolyStats compute_stats(const PolyPair &p)
{
    if (!(p.skew > 0))
        throw SkewnessError("compute_stats: skew must be positive");
    PolyStats s;
    s.nrroots = (unsigned)number_of_real_roots(p.f);
    s.lognorm = L2_lognorm(p.f, p.skew);
    s.alpha = get_alpha(p.f, ALPHA_BOUND);
    s.alpha_proj = get_alpha_projective(p.f, ALPHA_BOUND);
    s.exp_E = 0;
    return s;
}

PolyStats compute_expected_stats(const PolyPair &p)
{
    PolyStats s = compute_stats(p);
    s.exp_E = s.lognorm + expected_rotation_gain(p.f, p.g);
    return s;
}

std::string format_stats(const PolyStats &s, const char *prefix)
{
    char buf[256];
    const bool expected = !(s.exp_E <= 0);
    snprintf(buf, sizeof buf,
             "%s# side %d lognorm %1.2f, %s %1.2f, alpha %1.2f (proj %1.2f), %u real root%s\n",
             prefix ? prefix : "", 1, s.lognorm, expected ? "exp_E" : "E",
             expected ? s.exp_E : (s.lognorm + s.alpha), s.alpha, s.alpha_proj, s.nrroots,
             (s.nrroots <= 1) ? "" : "s");
    return buf;
}

} // namespace ps

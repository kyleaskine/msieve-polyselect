/* Ported from CADO-NFS polyselect/size_optimization.c (Copyright the CADO-NFS authors,
 * LGPL-2.1+), degree-5 path. C99 in CADO, so nothing here is fused; the root finding
 * it calls is double_poly.cpp's, reproduced by core/dpoly.h. */
#include "sopt/sopt_exact.h"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cmath>
#include <vector>

#include "score/stats.h"
#include "sopt/lll_integral.h"
#include "sopt/sopt_skew.h"

namespace ps {

namespace {

uint64_t gcd_uint64(uint64_t a, uint64_t b)
{
    while (b) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/* list_mpz_append_from_rounded_double: mpz_set_d truncates, so +/- 0.5 first */
void append_rounded(std::vector<Mpz> &l, double e)
{
    l.emplace_back();
    mpz_set_d(l.back(), e > 0 ? e + 0.5 : e - 0.5);
}

/* the (at most) nb_approx first best rational approximations of q with denominator
 * <= bound */
unsigned compute_rational_approximation(double *Q, double q, unsigned nb_approx, double bound)
{
    unsigned n = 0;
    double best_e = 2.0;
    for (double den = 1.0; n < nb_approx && den <= bound; den += 1.0) {
        double num = floor(den * q + 0.5);
        double e = fabs(q - num / den);
        if (e >= best_e)
            continue;
        best_e = e;
        Q[n++] = num / den;
    }
    return n;
}

/* the skewness used for LLL: (|g0/ad|)^(1/d), truncated to an integer, and at least 1
 * (sopt/sopt_skew.h, which the port uses too) */
void sopt_get_skewness(Mpz &skew, const ZPoly &f, const ZPoly &g)
{
    sopt_skew_mpz(skew, g.c[0], f.c[f.deg()], f.deg());
}

/* good values of k such that f(x+k) has small coefficients of degree 3 and 2 */
void find_translations_deg5(std::vector<Mpz> &list_k, const ZPoly &f, const ZPoly &g,
                            unsigned sopt_effort)
{
    const double a5 = mpz_get_d(f.c[5]), a4 = mpz_get_d(f.c[4]), a3 = mpz_get_d(f.c[3]),
                 a2 = mpz_get_d(f.c[2]), g1 = mpz_get_d(g.c[1]), g0 = mpz_get_d(g.c[0]);

    /* res = Res(c2(k,q2), c3(k,q2)) in k, degree 2 in q2 (see CADO's comment) */
    DPoly res;
    res.deg = 2;
    res.c[2] = (5.0 * a5 * g0 - a4 * g1) * (5.0 * a5 * g0 - a4 * g1);
    res.c[1] = 8.0 * a4 * a4 * a4 * g0 - 30.0 * a3 * a4 * a5 * g0 + 50.0 * a2 * a5 * a5 * g0 -
               2.0 * a3 * a4 * a4 * g1 + 10.0 * a3 * a3 * a5 * g1 - 10.0 * a2 * a4 * a5 * g1;
    res.c[0] = -3.0 * a3 * a3 * a4 * a4 + 8.0 * a2 * a4 * a4 * a4 + 10.0 * a3 * a3 * a3 * a5 -
               30.0 * a2 * a3 * a4 * a5 + 25.0 * a2 * a2 * a5 * a5;
    dp_cleandeg(res, 2);

    double roots_q2[DP_MAX];
    const unsigned nb_q2roots =
        dp_compute_all_roots_with_bound(roots_q2, res, SOPT_MAX_VALUE_FOR_Q_ROOTS);

    DPoly C;
    int a = 1, b = 1;
    for (unsigned i = 0; i < nb_q2roots + sopt_effort; i++) {
        unsigned t;
        double q2_rat_approx[SOPT_NB_RAT_APPROX_OF_Q_ROOTS] = {};
        if (i < nb_q2roots)
            t = compute_rational_approximation(q2_rat_approx, roots_q2[i],
                                               SOPT_NB_RAT_APPROX_OF_Q_ROOTS,
                                               SOPT_MAX_DEN_IN_RAT_APPROX_OF_Q_ROOTS);
        else
            t = SOPT_NB_RAT_APPROX_OF_Q_ROOTS;
        for (unsigned j = 0; j < t; j++) {
            double q2_rat = q2_rat_approx[j];
            double double_roots_k[DP_MAX];
            if (i >= nb_q2roots) {
                /* Farey fractions a/b: 1/1, -1/1, 1/2, -1/2, 2/1 ... as CADO steps them */
                q2_rat = (double)a / (double)b;
                if (a > 0)
                    a = -a;
                else {
                    a = (-a) + 1;
                    while (gcd_uint64((uint64_t)a, (uint64_t)b) != 1)
                        a++;
                    if (a > b) {
                        a = 1;
                        b = b + 1;
                    }
                }
            }
            C.deg = 2;
            C.c[2] = 10.0 * a5;
            C.c[1] = 4.0 * a4;
            C.c[0] = g1 * q2_rat + a3;
            dp_cleandeg(C, 2);
            const unsigned nb_k_roots = dp_compute_all_roots(double_roots_k, C);
            for (unsigned l = 0; l < nb_k_roots; l++)
                append_rounded(list_k, double_roots_k[l]);
        }
    }
}

/* GMP arithmetic for sopt/lll_integral.h (never overflows) */
struct MpzArith {
    using T = Mpz;
    static bool mul(T &r, const T &a, const T &b)
    {
        mpz_mul(r, a, b);
        return true;
    }
    static bool add(T &r, const T &a, const T &b)
    {
        mpz_add(r, a, b);
        return true;
    }
    static bool sub(T &r, const T &a, const T &b)
    {
        mpz_sub(r, a, b);
        return true;
    }
    static bool twice(T &r, const T &a)
    {
        mpz_mul_2exp(r, a, 1);
        return true;
    }
    static bool neg(T &r, const T &a)
    {
        mpz_neg(r, a);
        return true;
    }
    static bool div_exact(T &q, const T &a, const T &b)
    {
        mpz_divexact(q, a, b);
        return true;
    }
    static bool divmod_floor(T &q, T &r, const T &a, const T &b)
    {
        mpz_fdiv_qr(q, r, a, b);
        return true;
    }
    static bool inc(T &r)
    {
        mpz_add_ui(r, r, 1);
        return true;
    }
    static int cmp(const T &a, const T &b) { return mpz_cmp(a, b); }
    static int sgn(const T &a) { return mpz_sgn(a.get()); }
    static void one(T &r) { mpz_set_ui(r, 1); }
    static void set(T &r, const T &a) { mpz_set(r, a); }
    static void exchange(T &a, T &b) { mpz_swap(a, b); }
};

/* rows up to MAX_DEGREE_F (max_rot + 2 = d), columns up to d + 1 */
using HostLLL = dev::IntegralLLLState<MpzArith, MAX_DEGREE_F, MAX_DEGREE_F + 1>;

/* the lattice of best_norm: row 1 is ft with column k scaled by skew^k; row k+2 is
 * x^k gt scaled likewise (CADO's LLL_set_matrix_from_polys) */
void set_matrix(HostLLL &S, int rows, int cols, const ZPoly &ft, const ZPoly &gt, mpz_srcptr skew)
{
    for (int k = 1; k <= rows; k++)
        for (int l = 1; l <= cols; l++)
            mpz_set_ui(S.B[k][l], 0);
    Mpz tmp(1);
    for (int k = 0; k < cols; k++) {
        if (k > 0)
            mpz_mul(tmp, tmp, skew); /* skew^k */
        if (k <= rows - 2)
            mpz_set(S.B[k + 2][k + 1], tmp);
        if (k <= ft.deg())
            mpz_mul(S.B[1][k + 1], tmp, ft.c[k]);
    }
    for (int k = 0; k <= rows - 2; k++) {
        /* S.B[k+2][k+1] is already skew^k */
        mpz_mul(S.B[k + 2][k + 2], S.B[k + 2][k + 1], skew); /* skew^(k+1) */
        mpz_mul(S.B[k + 2][k + 1], S.B[k + 2][k + 1], gt.c[0]);
        mpz_mul(S.B[k + 2][k + 2], S.B[k + 2][k + 2], gt.c[1]);
    }
}

/* for given polynomials, skewness and translation k, the best norm found by LLL
 * reduction only, and the corresponding polynomials in fopt, gopt */
double best_norm(ZPoly &fopt, ZPoly &gopt, const ZPoly &f_raw, const ZPoly &g_raw,
                 mpz_srcptr skew, mpz_srcptr k, int max_rot)
{
    const int d = f_raw.deg(), rows = max_rot + 2, cols = d + 1;
    if (rows > MAX_DEGREE_F || cols > MAX_DEGREE_F + 1 || rows > cols)
        throw SoptError("best_norm: lattice larger than supported");
    double min_norm = DBL_MAX, norm;
    ZPoly ft, gt;
    zpoly_translate(ft, f_raw, k);
    zpoly_translate(gt, g_raw, k);
    static thread_local HostLLL S; /* about 100 integers; reused across calls */
    set_matrix(S, rows, cols, ft, gt, skew);
    const int st = dev::integral_lll(S, rows, cols);
    if (st != dev::LLL_OK) /* can't happen: with skew >= 1 the rows are independent */
        throw SoptError("best_norm: LLL found a dependent row (internal error)");
    Mpz tmp;
    for (int l = 1; l <= rows; l++)
        if (mpz_sgn(S.B[l][d + 1].get()) != 0) { /* degree is d */
            mpz_set_ui(tmp, 0);
            for (int j = 1; j <= cols; j++)
                mpz_addmul(tmp, S.B[l][j], S.B[l][j]);
            norm = mpz_get_d(tmp);
            if (norm < min_norm) {
                mpz_set_ui(tmp, 1);
                ft.c.resize((size_t)d + 1);
                for (int j = 0; j <= d; j++) {
                    /* invariant: tmp = skew^j */
                    mpz_divexact(ft.c[j], S.B[l][j + 1], tmp);
                    mpz_mul(tmp, tmp, skew);
                }
                min_norm = norm;
                fopt = ft;
                gopt = gt;
            }
        }
    return min_norm;
}

/* best_norm, then the roots of the degree-(d-2) coefficient's quadratic in k, until a
 * local minimum; k receives the best k */
double best_norm2(ZPoly &fopt, ZPoly &gopt, const ZPoly &f_raw, const ZPoly &g_raw,
                  mpz_srcptr skew, Mpz &k, int max_rot, double min_norm)
{
    const int d = f_raw.deg();
    ZPoly ft, gt;
    Mpz best_k(k.get());
    double norm = best_norm(ft, gt, f_raw, g_raw, skew, k, max_rot);
    if (norm >= min_norm)
        return min_norm;
    min_norm = norm;
    mpz_set(best_k, k);
    fopt = ft;
    gopt = gt;

    /* solve d*(d-1)/2*f[d]*k^2 + (d-1)*f[d-1]*k + f[d-2] = 0 */
    DPoly eq;
    eq.deg = 2;
    eq.c[2] = (double)(d * (d - 1)) / 2.0 * mpz_get_d(ft.c[d]);
    eq.c[1] = (double)(d - 1) * mpz_get_d(ft.c[d - 1]);
    eq.c[0] = mpz_get_d(ft.c[d - 2]);
    dp_cleandeg(eq, 2);
    double roots[DP_MAX];
    const unsigned nroots = dp_compute_all_roots(roots, eq);
    for (unsigned l = 0; l < nroots; l++) {
        /* mpz_set_d rounds towards zero, thus add or subtract 0.5 */
        mpz_set_d(k, roots[l] >= 0 ? roots[l] + 0.5 : roots[l] - 0.5);
        norm = best_norm2(ft, gt, f_raw, g_raw, skew, k, max_rot, min_norm);
        if (norm < min_norm) {
            min_norm = norm;
            mpz_set(best_k, k);
            fopt = ft;
            gopt = gt;
        }
    }
    mpz_set(k, best_k);
    return min_norm;
}

double size_optimization_aux(ZPoly &f_opt, ZPoly &g_opt, const ZPoly &f_raw, const ZPoly &g_raw,
                             unsigned sopt_effort, int max_rot)
{
    if (f_raw.deg() < 2 || g_raw.deg() != 1)
        throw SoptError("size_optimization: need deg f >= 2 and a linear g");
    const int d = f_raw.deg();
    double best_lognorm = L2_skew_lognorm(f_raw);
    best_lognorm += expected_rotation_gain(f_raw, g_raw);

    /* the translations to try */
    std::vector<Mpz> list_k;
    if (d == 6)
        throw SoptError("size_optimization: degree 6 is not ported");
    if (d == 5) {
        find_translations_deg5(list_k, f_raw, g_raw, sopt_effort);
        list_k.emplace_back(0L);
        std::sort(list_k.begin(), list_k.end(),
                  [](const Mpz &x, const Mpz &y) { return mpz_cmp(x, y) < 0; });
        list_k.erase(std::unique(list_k.begin(), list_k.end(),
                                 [](const Mpz &x, const Mpz &y) { return mpz_cmp(x, y) == 0; }),
                     list_k.end());
    } else {
        list_k.emplace_back(0L);
    }

    Mpz skew;
    sopt_get_skewness(skew, f_raw, g_raw);

    /* ft, gt persist across translations, as CADO's do: best_norm2 leaves them alone
     * when it finds nothing below DBL_MAX */
    ZPoly fbest = f_raw, gbest = g_raw, ft, gt, fld, gld;
    std::vector<Mpz> list_k_opt;
    Mpz ki;
    for (const Mpz &k0 : list_k) {
        mpz_set(ki, k0);
        best_norm2(ft, gt, f_raw, g_raw, skew, ki, max_rot, DBL_MAX);
        /* skip a final translation an earlier k already produced */
        bool is_new = true;
        for (const Mpz &k : list_k_opt)
            if (mpz_cmp(ki, k) == 0) {
                is_new = false;
                break;
            }
        if (!is_new)
            continue;
        list_k_opt.push_back(ki);
        if (ft.deg() < 1 || gt.deg() != 1)
            throw SoptError("size_optimization: LLL found no polynomial of degree d");
        double lognorm = sopt_local_descent(fld, gld, ft, gt, true, d - 2, SOPT_DEFAULT_MAX_STEPS);
        lognorm += expected_rotation_gain(fld, gld);
        if (lognorm < best_lognorm) {
            best_lognorm = lognorm;
            std::swap(fbest, fld);
            std::swap(gbest, gld);
        }
    }
    f_opt = fbest;
    g_opt = gbest;
    return best_lognorm;
}

} // namespace

double L2_skew_lognorm(const ZPoly &f)
{
    return L2_lognorm(f, L2_skewness(f));
}

double sopt_local_descent(ZPoly &f_opt, ZPoly &g_opt, const ZPoly &f_raw, const ZPoly &g_raw,
                          bool use_translation, int deg_rotation, unsigned max_iter)
{
    const int R = deg_rotation;
    std::vector<Mpz> k(R >= 0 ? (size_t)R + 1 : 0);
    Mpz kt, tmp;
    std::vector<int> changed(k.size());
    double logmu_opt = L2_skew_lognorm(f_raw), logmu;
    ZPoly ftmp;

    /* each k[i]: the smallest power of two that raises the lognorm by the guard in
     * both directions, to avoid being stuck in a very flat region */
    for (int i = 0; i <= R; i++) {
        mpz_set_ui(k[i], 1);
        for (;;) {
            zpoly_rotate(ftmp, f_raw, g_raw, k[i], i);
            logmu = L2_skew_lognorm(ftmp);
            if (logmu > logmu_opt + SOPT_LOCAL_DESCENT_GUARD) {
                mpz_neg(tmp, k[i]);
                zpoly_rotate(ftmp, f_raw, g_raw, tmp, i);
                logmu = L2_skew_lognorm(ftmp);
                if (logmu > logmu_opt + SOPT_LOCAL_DESCENT_GUARD)
                    break;
            }
            mpz_mul_2exp(k[i], k[i], 1);
        }
    }
    /* kt likewise */
    mpz_set_ui(kt, 1);
    for (;;) {
        zpoly_translate(ftmp, f_raw, kt);
        logmu = L2_skew_lognorm(ftmp);
        if (logmu > logmu_opt + SOPT_LOCAL_DESCENT_GUARD) {
            mpz_neg(tmp, kt);
            zpoly_translate(ftmp, f_raw, tmp);
            logmu = L2_skew_lognorm(ftmp);
            if (logmu > logmu_opt + SOPT_LOCAL_DESCENT_GUARD)
                break;
        }
        mpz_mul_2exp(kt, kt, 1);
    }

    f_opt = f_raw;
    g_opt = g_raw;
    unsigned iter = 0;
    while (iter < max_iter) {
        iter++;
        int changedt = 0;
        std::fill(changed.begin(), changed.end(), 0);
        if (use_translation) {
            zpoly_translate(ftmp, f_opt, kt); /* f(x+kt) */
            logmu = L2_skew_lognorm(ftmp);
            if (logmu < logmu_opt) {
                changedt = 1;
                logmu_opt = logmu;
                std::swap(f_opt, ftmp);
                ZPoly g;
                zpoly_translate(g, g_opt, kt);
                g_opt = g;
            } else {
                mpz_neg(tmp, kt);
                zpoly_translate(ftmp, f_opt, tmp); /* f(x-kt) */
                logmu = L2_skew_lognorm(ftmp);
                if (logmu < logmu_opt) {
                    changedt = 1;
                    logmu_opt = logmu;
                    std::swap(f_opt, ftmp);
                    ZPoly g;
                    zpoly_translate(g, g_opt, tmp);
                    g_opt = g;
                }
            }
        }
        for (int i = 0; i <= R; i++) {
            zpoly_rotate(ftmp, f_opt, g_opt, k[i], i); /* f + k[i]*x^i*g */
            logmu = L2_skew_lognorm(ftmp);
            if (logmu < logmu_opt) {
                changed[i] = 1;
                logmu_opt = logmu;
                std::swap(f_opt, ftmp);
            } else {
                mpz_neg(tmp, k[i]);
                zpoly_rotate(ftmp, f_opt, g_opt, tmp, i); /* f - k[i]*x^i*g */
                logmu = L2_skew_lognorm(ftmp);
                if (logmu < logmu_opt) {
                    changed[i] = 1;
                    logmu_opt = logmu;
                    std::swap(f_opt, ftmp);
                }
            }
        }
        bool is_finished = true;
        if (use_translation)
            is_finished = changedt == 0 && mpz_cmp_ui(kt.get(), 1) == 0;
        for (int i = 0; i <= R && is_finished; i++)
            is_finished = changed[i] == 0 && mpz_cmp_ui(k[i].get(), 1) == 0;
        if (is_finished)
            break;
        if (changedt == 1)
            mpz_mul_2exp(kt, kt, 1);
        else if (mpz_cmp_ui(kt.get(), 1) > 0)
            mpz_fdiv_q_2exp(kt, kt, 1); /* mpz_div_2exp */
        for (int i = 0; i <= R; i++) {
            if (changed[i] == 1)
                mpz_mul_2exp(k[i], k[i], 1);
            else if (mpz_cmp_ui(k[i].get(), 1) > 0)
                mpz_fdiv_q_2exp(k[i], k[i], 1);
        }
    }
    return logmu_opt;
}

double size_optimization(ZPoly &f_opt, ZPoly &g_opt, const ZPoly &f_raw, const ZPoly &g_raw,
                         unsigned effort)
{
    return size_optimization_aux(f_opt, g_opt, f_raw, g_raw, effort, f_raw.deg() - 2);
}

} // namespace ps

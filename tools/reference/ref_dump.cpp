/* ref_dump: CADO-NFS reference values as exact hex doubles (STANDALONE_PLAN.md, M0/M1).
 *
 * Tooling only. It links the CADO build the goldens came from, and nothing on this
 * project's build or test path uses it. Its outputs are committed under
 * fixtures/numeric/, and the M1 port must reproduce them bit for bit.
 *
 *   ref_dump [-keep-skew] [-Bf X -Bg Y -area A] [-K k1,k2,...] FILE...  per polynomial
 *   ref_dump -rho                                                       dickman_rho grid
 *   ref_dump -expected-alpha                                            expected_alpha grid
 *   ref_dump -dpoly-mul FILE...                                         double_poly_mul
 *
 * -dpoly-mul prints, per polynomial, CADO's double_poly_mul(t, t) and (f, g) on the
 * coefficients as doubles (columns ttK, fgK), t = c0 + c1 x + c2 x^2 + c3 x^3. double_poly.cpp is fused by g++, and
 * the skewness fixtures alone can't tell a fused product from an unfused one, because
 * every product there has a linear factor.
 *
 * Polynomial mode reads CADO-format blocks (n:, Y0:, Y1:, c0: ..., optional skew:),
 * like stage23_bench/tools/cado_expe.c. Without -keep-skew the skew is recomputed, as
 * s23_sopt's cio_print_pair does (cado_poly_set_skewness_if_undefined), so exp_E is
 * exactly what the e0 stats line printed before %.2f rounding. One row per polynomial,
 * doubles as %a, columns named in the '#' header:
 *
 *   index nrroots skew L2_skew lognorm lognorm_at_L2_skew
 *   alpha_f alpha_g alpha_proj_B alpha_proj_100 alpha_affine_B
 *   kmin0 kmax0 kmin1 kmax1 kmin2 kmax2 expected_alpha_logS rotation_gain exp_E
 *   [murphy_K... for each K, if -Bf/-Bg/-area are given]
 *
 * B is get_alpha_bound() (2000 unless the CADO build overrides it; printed in the
 * header). The stats line's "proj" is get_alpha_projective(f, B), while exp_E's
 * rotation gain uses get_alpha_projective(f, ALPHA_BOUND_SMALL = 100), so both appear.
 * kminI/kmaxI are expected_growth(f, g, I, lognorm_at_L2_skew + NORM_MARGIN, L2_skew),
 * the inputs of expected_rotation_gain.
 */
#include "cado.h" // IWYU pragma: keep

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <gmp.h>

#include "cado_poly.h"
#include "double_poly.h"
#include "gmp_aux.h"
#include "mpz_poly.h"
/* auxiliary.h declares cado_poly_stats_* outside its extern "C" block, but the library
 * (auxiliary.c) exports them with C linkage. Its own includes are already in, so only
 * its declarations are wrapped here. */
extern "C" {
#include "auxiliary.h"
}
#include "murphyE.h"
#include "params.h"
#include "polyselect_alpha.h"
#include "polyselect_norms.h"
#include "rho.h"

/* CADO's cado_poly_set_plist (utils/cado_poly.c; exported, not declared in a header) */
extern "C" int cado_poly_set_plist(cado_poly_ptr cpoly, param_list_ptr pl);

/* 1: a polynomial was read; 0: end of input; -1: a block that does not parse */
static int read_next(FILE *in, cado_poly cpoly)
{
    for (;;) {
        param_list pl;
        param_list_init(pl);
        int ok = param_list_read_stream(pl, in, 1);
        if (param_list_empty(pl)) {
            param_list_clear(pl);
            if (!ok || ferror(in))
                return -1;
            if (feof(in))
                return 0;
            continue; /* a blank line */
        }
        cado_poly_reset(cpoly);
        ok = ok && cado_poly_set_plist(cpoly, pl);
        param_list_clear(pl);
        return ok ? 1 : -1;
    }
}

struct Options {
    bool keep_skew = false;
    bool dpoly_mul = false;
    double Bf = 0, Bg = 0, area = 0;
    std::vector<int> K;
};

static void header(const Options &o)
{
    printf("# ref_dump: CADO reference values, doubles as %%a\n");
    printf("# alpha bound B = %lu, ALPHA_BOUND_SMALL = %d, NORM_MARGIN = %a\n", get_alpha_bound(),
           ALPHA_BOUND_SMALL, (double)NORM_MARGIN);
    printf("# skew %s\n", o.keep_skew ? "as given" : "recomputed (cado_poly_set_skewness_if_undefined)");
    if (!o.K.empty())
        printf("# MurphyE Bf %a Bg %a area %a\n", o.Bf, o.Bg, o.area);
    printf("#index\tnrroots\tskew\tL2_skew\tlognorm\tlognorm_at_L2_skew\talpha_f\talpha_g\t"
           "alpha_proj_B\talpha_proj_100\talpha_affine_B\tkmin0\tkmax0\tkmin1\tkmax1\tkmin2\tkmax2\t"
           "expected_alpha_logS\trotation_gain\texp_E");
    for (int k : o.K)
        printf("\tmurphy_K%d", k);
    printf("\n");
}

static void row(int index, cado_poly cpoly, const Options &o)
{
    if (!o.keep_skew)
        cpoly->skew = 0;
    cado_poly_set_skewness_if_undefined(cpoly);
    mpz_poly_srcptr f = cpoly->pols[ALG_SIDE], g = cpoly->pols[RAT_SIDE];
    const unsigned long B = get_alpha_bound();

    cado_poly_stats stats;
    cado_poly_stats_init(stats, 2);
    cado_poly_compute_expected_stats(stats, cpoly);

    const double L2_skew = L2_skewness(f);
    const double n = L2_lognorm(f, L2_skew);
    /* expected_rotation_gain's loop, keeping its inputs: S is the product of the
     * rotation-space sizes, whose log goes to expected_alpha. */
    double S = 1.0;
    double k[3][2] = {{0, 0}, {0, 0}, {0, 0}};
    for (int i = 0; 2 * i < f->deg && i < 3; i++) {
        rotation_space r;
        expected_growth(&r, f, g, i, n + NORM_MARGIN, L2_skew);
        k[i][0] = r.kmin;
        k[i][1] = r.kmax;
        S *= r.kmax - r.kmin + 1.0;
    }

    printf("%d\t%u\t%a\t%a\t%a\t%a\t%a\t%a\t%a\t%a\t%a", index, stats->pols[ALG_SIDE]->nrroots,
           cpoly->skew, L2_skew, stats->pols[ALG_SIDE]->lognorm, n, stats->pols[ALG_SIDE]->alpha,
           get_alpha(g, B), stats->pols[ALG_SIDE]->alpha_proj, get_alpha_projective(f, ALPHA_BOUND_SMALL),
           get_alpha_affine(f, B));
    for (auto &kk : k)
        printf("\t%a\t%a", kk[0], kk[1]);
    printf("\t%a\t%a\t%a", expected_alpha(log(S)), expected_rotation_gain(f, g),
           stats->pols[ALG_SIDE]->exp_E);
    for (int K : o.K)
        printf("\t%a", MurphyE(cpoly, o.Bf, o.Bg, o.area, K, B));
    printf("\n");
    cado_poly_stats_clear(stats);
}

/* double_poly_mul(t, t) and (f, g) on the coefficients as doubles, t = f mod x^4 */
static void mul_row(int index, cado_poly cpoly)
{
    double_poly F, G, h;
    double_poly_init(F, -1);
    double_poly_init(G, -1);
    double_poly_init(h, -1);
    double_poly_set_mpz_poly(F, cpoly->pols[ALG_SIDE]);
    double_poly_set_mpz_poly(G, cpoly->pols[RAT_SIDE]);
    printf("%d", index);
    /* t = c0 + c1 x + c2 x^2 + c3 x^3, so t*t (degree 6) fits the port's DPoly */
    double_poly T;
    double_poly_init(T, 3);
    for (int k = 0; k <= 3; k++)
        T->coeff[k] = F->coeff[k];
    double_poly_cleandeg(T, 3);
    double_poly_mul(h, T, T);
    for (int k = 0; k <= 6; k++)
        printf("\t%a", k <= h->deg ? h->coeff[k] : 0.0);
    double_poly_clear(T);
    double_poly_mul(h, F, G);
    for (int k = 0; k <= h->deg; k++)
        printf("\t%a", h->coeff[k]);
    printf("\n");
    double_poly_clear(F);
    double_poly_clear(G);
    double_poly_clear(h);
}

static int polys(FILE *in, const char *name, int &index, const Options &o)
{
    cado_poly cpoly;
    cado_poly_init(cpoly);
    int r;
    while ((r = read_next(in, cpoly)) > 0) {
        if (o.dpoly_mul)
            mul_row(index++, cpoly);
        else
            row(index++, cpoly, o);
    }
    cado_poly_clear(cpoly);
    if (r < 0)
        fprintf(stderr, "ref_dump: %s: bad polynomial block after %d polynomials\n", name, index);
    return r;
}

/* A fixed, platform-independent stream of doubles in [lo, hi): 2^-53-granular, from a
 * 64-bit LCG, so the sample points are generic rather than grid-aligned. */
struct Lcg {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    double next(double lo, double hi)
    {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return lo + (hi - lo) * ((double)(s >> 11) * 0x1p-53);
    }
};

static void rho_grid()
{
    printf("# ref_dump: dickman_rho(x), doubles as %%a\n#x\trho\n");
    for (int i = -64; i <= 64 * 40; i++) {
        const double x = i / 64.0;
        printf("%a\t%a\n", x, dickman_rho(x));
    }
    Lcg r;
    for (int i = 0; i < 4096; i++) {
        const double x = r.next(-1.0, 40.0);
        printf("%a\t%a\n", x, dickman_rho(x));
    }
}

static void expected_alpha_grid()
{
    printf("# ref_dump: expected_alpha(logK), doubles as %%a\n#logK\texpected_alpha\n");
    for (int i = 0; i <= 16 * 120; i++) {
        const double x = i / 16.0;
        printf("%a\t%a\n", x, expected_alpha(x));
    }
    Lcg r;
    for (int i = 0; i < 4096; i++) {
        const double x = r.next(0.0, 120.0);
        printf("%a\t%a\n", x, expected_alpha(x));
    }
}

int main(int argc, char *argv[])
{
    Options o;
    std::vector<const char *> files;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-rho")) {
            rho_grid();
            return 0;
        } else if (!strcmp(argv[i], "-expected-alpha")) {
            expected_alpha_grid();
            return 0;
        } else if (!strcmp(argv[i], "-keep-skew")) {
            o.keep_skew = true;
        } else if (!strcmp(argv[i], "-dpoly-mul")) {
            o.dpoly_mul = true;
        } else if (!strcmp(argv[i], "-Bf") && i + 1 < argc) {
            o.Bf = strtod(argv[++i], nullptr);
        } else if (!strcmp(argv[i], "-Bg") && i + 1 < argc) {
            o.Bg = strtod(argv[++i], nullptr);
        } else if (!strcmp(argv[i], "-area") && i + 1 < argc) {
            o.area = strtod(argv[++i], nullptr);
        } else if (!strcmp(argv[i], "-K") && i + 1 < argc) {
            /* a comma-separated list of positive integers, nothing else */
            for (char *s = argv[++i]; *s;) {
                char *end;
                const long k = strtol(s, &end, 10);
                if (end == s || k <= 0 || k > 100000000 || (*end && *end != ',')) {
                    fprintf(stderr, "ref_dump: -K needs a comma-separated list of positive integers\n");
                    return 2;
                }
                o.K.push_back((int)k);
                s = *end ? end + 1 : end;
            }
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "ref_dump: unknown option %s\n", argv[i]);
            return 2;
        } else {
            files.push_back(argv[i]);
        }
    }
    if (!o.K.empty() && (o.Bf <= 1 || o.Bg <= 1 || o.area <= 0)) {
        fprintf(stderr, "ref_dump: -K needs -Bf, -Bg and -area\n");
        return 2;
    }
    if (o.dpoly_mul) {
        printf("# ref_dump: double_poly_mul(t, t) then (f, g), t = f mod x^4, doubles as %%a\n#index");
        for (int k = 0; k <= 6; k++)
            printf("\ttt%d", k);
        for (int k = 0; k <= 6; k++)
            printf("\tfg%d", k);
        printf("\n");
    } else
        header(o);
    int index = 0, bad = 0;
    if (files.empty())
        bad |= polys(stdin, "stdin", index, o) < 0;
    for (const char *name : files) {
        FILE *fh = fopen(name, "r");
        if (!fh) {
            perror(name);
            return 1;
        }
        bad |= polys(fh, name, index, o) < 0;
        fclose(fh);
    }
    if (!bad && index == 0)
        fprintf(stderr, "ref_dump: no polynomials read\n");
    return bad || index == 0;
}

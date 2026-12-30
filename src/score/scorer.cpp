/* Ported from msieve-s stage23_bench/tools/cado_murphy.cpp and murphy_search.h,
 * expression for expression. */
#include "score/scorer.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>

#include <gmp.h>

#include "score/alpha.h"
#include "score/murphy.h"
#include "score/norms.h"
#include "score/rho.h"

namespace ps {

namespace {

uint64_t splitmix(uint64_t &x)
{
    uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

double unif(uint64_t &x)
{
    return (double)(splitmix(x) >> 11) * 0x1.0p-53;
}

/* the user's GPU siever's reduction (cuda-sieve's bench/poly.c, qlat_build): Gauss
 * reduction of <(q, 0), (rho, 1)> under |(a, b)|^2 = a^2/s + b^2 s, (a0, a1) the shorter */
void qlat(int64_t q, int64_t rho, double skew, int64_t &a0, int64_t &a1, int64_t &b0, int64_t &b1)
{
    a0 = q, a1 = 0, b0 = rho, b1 = 1;
    const double wa = 1.0 / skew, wb = skew;
    for (int guard = 0; guard < 200; guard++) {
        double na = wa * (double)a0 * a0 + wb * (double)a1 * a1;
        const double nb = wa * (double)b0 * b0 + wb * (double)b1 * b1;
        if (nb < na) {
            std::swap(a0, b0);
            std::swap(a1, b1);
            na = nb;
        }
        const double mu = (wa * (double)a0 * b0 + wb * (double)a1 * b1) / na;
        const int64_t m = (int64_t)(mu < 0 ? mu - 0.5 : mu + 0.5);
        if (m == 0)
            break;
        b0 -= m * a0;
        b1 -= m * a1;
    }
}

/* expected relations per special-q at q (cado_murphy.cpp lattice_rel): for nlat
 * special-q lattices (q, rho) with rho uniform, reduced at the polynomial's skew, the
 * points a = i a0 + j b0, b = i a1 + j b1 with i uniform in [-I/2, I/2) and j in
 * [0, J); the special-q side's norm is divided by q. Times (6/pi^2) I J for coprimality.
 * Every polynomial gets the same rho and (i, j) samples. */
double lattice_rel(const DPoly &f, const DPoly &g, double af, double ag, double skew, double q,
                   int qk, const LatticeModel &L, const ScoreContext &C)
{
    const int d = f.deg;
    const double *cf = f.c;
    const double g0 = g.c[0], g1 = g.c[1];
    const double I = ldexp(1.0, L.logI), J = (double)L.J, lq = log(q);
    const double ilf = 1.0 / log(C.Bf), ilg = 1.0 / log(C.Bg);
    double sum = 0;
    long n = 0;
    for (int m = 0; m < L.nlat; m++) {
        uint64_t st = 0x5eed000000000000ull ^ ((uint64_t)qk << 32) ^ (uint64_t)m ^
                      (L.seed * 0xd1342543de82ef95ull);
        const int64_t qi = (int64_t)q;
        const int64_t rho = 1 + (int64_t)(unif(st) * (double)(qi - 1));
        int64_t a0, a1, b0, b1;
        qlat(qi, rho, skew, a0, a1, b0, b1);
        for (int p = 0; p < L.npts; p++, n++) {
            const double i = (unif(st) - 0.5) * I, j = unif(st) * J;
            const double a = i * (double)a0 + j * (double)b0, b = i * (double)a1 + j * (double)b1;
            double F = cf[d], bp = 1;
            for (int k = d - 1; k >= 0; k--) {
                bp *= b;
                F = F * a + cf[k] * bp;
            }
            const double G = g1 * a + g0 * b;
            if (F == 0 || G == 0)
                continue;
            double vf = log(fabs(F)) + af, vg = log(fabs(G)) + ag;
            if (L.sqside == 1)
                vf -= lq;
            else
                vg -= lq;
            /* CADO's dickman_rho is 0 below 0: a norm under e^-alpha is smooth */
            sum += dickman_rho(std::max(vf * ilf, 0.0)) * dickman_rho(std::max(vg * ilg, 0.0));
        }
    }
    return 6.0 / (MURPHY_PI * MURPHY_PI) * I * J * sum / (double)n;
}

} // namespace

double murphy_at(const DPoly &f, const DPoly &g, double skew, double alpha_f, double alpha_g,
                 const ScoreContext &C)
{
    return murphy_integral(f, g, skew, alpha_f, alpha_g, C.Bf, C.Bg, C.area, C.K, Angles::cos_sin);
}

double best_skew(const DPoly &f, const DPoly &g, double alpha_f, double alpha_g,
                 const ScoreContext &C, double &skew)
{
    const int d = f.deg;
    double s0 = pow(fabs(f.c[0] / f.c[d]), 1.0 / d);
    if (!(s0 > 0 && std::isfinite(s0)))
        s0 = L2_skewness_d(f); /* 0 when it finds no extremum, failing the test below */
    if (!(s0 > 0 && std::isfinite(s0))) {
        skew = NAN;
        return NAN;
    }
    const int j0 = (int)floor(32 * log2(s0));
    double e1 = -1, e2 = -1;
    int j1 = j0, j2 = j0;
    for (int j = j0 - 96; j <= j0 + 96; j++) {
        const double e = murphy_at(f, g, exp2(j / 32.0), alpha_f, alpha_g, C);
        if (e > e1) {
            e2 = e1;
            j2 = j1;
            e1 = e;
            j1 = j;
        } else if (e > e2) {
            e2 = e;
            j2 = j;
        }
    }
    double best = e1;
    skew = exp2(j1 / 32.0);
    for (int jj : {j1, j2})
        for (int k = -7; k <= 7; k++) {
            if (!k)
                continue;
            const double s = exp2((8 * jj + k) / 256.0);
            const double e = murphy_at(f, g, s, alpha_f, alpha_g, C);
            if (e > best) {
                best = e;
                skew = s;
            }
        }
    return best;
}

double lattice_band(const DPoly &f, const DPoly &g, double alpha_f, double alpha_g, double skew,
                    const LatticeModel &L, const ScoreContext &C, std::vector<double> *samples)
{
    std::vector<double> rel;
    for (size_t k = 0; k < L.q.size(); k++)
        rel.push_back(lattice_rel(f, g, alpha_f, alpha_g, skew, L.q[k], (int)k, L, C));
    double band = 0;
    for (size_t k = 0; k + 1 < L.q.size(); k++)
        band += 0.5 * (L.q[k + 1] - L.q[k]) * (rel[k] / log(L.q[k]) + rel[k + 1] / log(L.q[k + 1]));
    if (samples)
        *samples = std::move(rel);
    return band;
}

ScoreResult score_polys(const std::vector<PolyPair> &polys, const ScoreOptions &o, FILE *out)
{
    const ScoreContext C = o.C;
    ScoreContext CE = C;
    CE.K = o.Keval == -1 ? C.K : o.Keval;
    const bool lattice = o.L.logI > 0;
    const size_t n = polys.size();
    std::vector<double> E(n), S(n), band(n);
    std::vector<std::vector<double>> rel(n);
    std::vector<char> no_skew(n, 0);
    std::vector<std::string> error(n);
    std::mutex progress_mutex;
    size_t completed = 0;
    double leading = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(o.threads)
    for (size_t i = 0; i < n; i++) {
        try {
            const PolyPair &p = polys[i];
            const DPoly f = dpoly_from(p.f), g = dpoly_from(p.g);
            const double af = get_alpha(p.f, ALPHA_BOUND);
            const double ag = get_alpha(p.g, ALPHA_BOUND);
            const bool declared = o.useskew && p.skew > 0 && std::isfinite(p.skew);
            double s = p.skew, e = 0;
            if (!declared)
                e = best_skew(f, g, af, ag, C, s);
            no_skew[i] = o.useskew && !declared;
            if (declared || CE.K != C.K)
                e = murphy_at(f, g, s, af, ag, CE);
            E[i] = e;
            S[i] = s;
            if (lattice)
                band[i] = lattice_band(f, g, af, ag, s, o.L, C, &rel[i]);
        } catch (const std::exception &ex) {
            error[i] = ex.what();
        }
        if (o.progress) {
            std::lock_guard<std::mutex> lock(progress_mutex);
            const double value = lattice ? band[i] : E[i];
            if (error[i].empty() && std::isfinite(value) && std::isfinite(E[i]) && std::isfinite(S[i]) && S[i] > 0)
                leading = std::max(leading, value);
            o.progress(++completed, leading);
        }
    }
    ScoreResult res;
    for (size_t i = 0; i < n; i++)
        if (!error[i].empty())
            res.errors.push_back(std::to_string(i) + ": " + error[i]);
    if (!res.errors.empty())
        return res;
    for (size_t i = 0; i < n; i++) {
        res.no_skew += no_skew[i];
        res.nan_rows += std::isnan(E[i]) || std::isnan(S[i]) || (lattice && std::isnan(band[i]));
        if (!out)
            continue;
        if (lattice) {
            fprintf(out, "%zu\t%.6e\t%.17g\t%.6e", i, band[i], S[i], E[i]);
            for (double r : rel[i])
                fprintf(out, "\t%.4f", r);
            fprintf(out, "\n");
        } else {
            gmp_fprintf(out, "%zu\t%.6e\t%.17g\t%ld\t%Zd\t%Zd\n", i, E[i], S[i], 0L,
                        polys[i].g.c[0].get(), polys[i].f.c[0].get());
        }
    }
    return res;
}

} // namespace ps

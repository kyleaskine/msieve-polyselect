/* Ported from CADO-NFS polyselect/murphyE.cpp and utils/polynomial.hpp (Copyright the
 * CADO-NFS authors, LGPL-2.1+), and msieve-s stage23_bench/tools/murphy_search.h's
 * cached directions. */
#include "score/murphy.h"

#include <array>
#include <cmath>
#include <vector>

#include "score/rho.h"

namespace ps {

namespace {

double angle(int i, int K)
{
    return MURPHY_PI / (double)K * ((double)i + 0.5);
}

/* The unit directions depend only on K. Two cached grids per thread, as
 * murphy_search.h keeps for K and Keval; larger K streams cos and sin. */
struct AngleGrid {
    int K = 0;
    std::vector<std::array<double, 2>> xy;
};

const AngleGrid *angle_grid(int K)
{
    if (K < 1 || K > 262144)
        return nullptr;
    static thread_local AngleGrid cache[2];
    static thread_local unsigned recent = 0;
    for (unsigned i = 0; i < 2; i++)
        if (cache[i].K == K) {
            recent = i;
            return &cache[i];
        }
    recent ^= 1;
    AngleGrid &grid = cache[recent];
    grid.xy.resize(K);
    for (int i = 0; i < K; i++) {
        const double ti = angle(i, K);
        grid.xy[i] = {cos(ti), sin(ti)};
    }
    grid.K = K;
    return &grid;
}

} // namespace

double homogeneous_eval(const DPoly &f, double x, double y)
{
    /* s = f[d]; then for k = d-1 .. 0: s *= x; s = fma(py, f[k], s) (addmul);
     * py *= y except after the last step */
    if (f.deg < 0)
        return 0;
    double s = f.c[f.deg];
    double py = y;
    for (int k = f.deg; k--;) {
        s *= x;
        s = fma(py, f.c[k], s);
        if (!k)
            break;
        py *= y;
    }
    return s;
}

double murphy_integral(const DPoly &f, const DPoly &g, double skew, double alpha_f,
                       double alpha_g, double Bf, double Bg, double area, int K, Angles angles)
{
    double E = 0;
    const double x = sqrt(area * skew);
    const double y = sqrt(area / skew);
    const AngleGrid *grid = angles == Angles::cos_sin ? angle_grid(K) : nullptr;
    const double one_over_logBf = 1.0 / log(Bf);
    const double one_over_logBg = 1.0 / log(Bg);
    for (int i = 0; i < K; i++) {
        const double ti = angle(i, K);
        double c, s;
        if (angles == Angles::sincos)
            sincos(ti, &s, &c);
        else if (grid) {
            c = grid->xy[i][0];
            s = grid->xy[i][1];
        } else {
            c = cos(ti);
            s = sin(ti);
        }
        const double xi = x * c;
        const double yi = y * s;

        double vf = log(std::abs(homogeneous_eval(f, xi, yi))) + alpha_f;
        double vg = log(std::abs(homogeneous_eval(g, xi, yi))) + alpha_g;

        vf *= one_over_logBf;
        vg *= one_over_logBg;

        E += dickman_rho(vf) * dickman_rho(vg);
    }
    return E / (double)K;
}

double murphy_e(const PolyPair &p, double Bf, double Bg, double area, int K, unsigned long B)
{
    const double alpha_f = get_alpha(p.f, B);
    const double alpha_g = get_alpha(p.g, B);
    return murphy_integral(dpoly_from(p.f), dpoly_from(p.g), p.skew, alpha_f, alpha_g, Bf, Bg,
                           area, K, Angles::sincos);
}

} // namespace ps

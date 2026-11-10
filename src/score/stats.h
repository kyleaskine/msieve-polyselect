/* CADO's polynomial statistics (polyselect/auxiliary.c, C99 and unfused): the default
 * skewness, expected_growth, expected_rotation_gain, the stats that sopt prints, and
 * the text of that line. Host only.
 *
 * Copyright 2008-2026 the CADO-NFS authors (polyselect/auxiliary.c), LGPL-2.1+.
 */
#pragma once

#include <stdexcept>
#include <string>

#include "core/poly.h"

namespace ps {

constexpr double NORM_MARGIN = 0.2; /* auxiliary.h */

/* Thrown where CADO would assert or read garbage: no skewness extremum found. */
struct SkewnessError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

double L2_lognorm(const ZPoly &f, double s);
double L2_skewness(const ZPoly &f);
/* L2_combined_skewness2(g, f): the rational polynomial first, as
 * cado_poly_set_skewness_if_undefined calls it */
double combined_skewness(const PolyPair &p);
/* cado_poly_set_skewness_if_undefined */
void set_skewness_if_undefined(PolyPair &p);

struct RotationSpace {
    double kmin, kmax;
};
/* the largest kmin <= k <= kmax such that f + k x^i g has lognorm <= maxlognorm at
 * skewness s */
void expected_growth(RotationSpace &r, const ZPoly &f0, const ZPoly &g, int i,
                     double maxlognorm, double s);
/* the alpha one might expect from rotation, projective alpha included */
double expected_rotation_gain(const ZPoly &f, const ZPoly &g);

/* cado_poly_stats for the algebraic side */
struct PolyStats {
    unsigned nrroots = 0;
    double lognorm = 0, alpha = 0, alpha_proj = 0, exp_E = 0;
};
/* cado_poly_compute_stats: needs p.skew > 0 */
PolyStats compute_stats(const PolyPair &p);
/* cado_poly_compute_expected_stats: compute_stats plus exp_E */
PolyStats compute_expected_stats(const PolyPair &p);
/* cado_poly_fprintf_stats for side 1, prefix "" or e.g. "# ":
 * "# side 1 lognorm %1.2f, exp_E %1.2f, alpha %1.2f (proj %1.2f), %u real roots\n" */
std::string format_stats(const PolyStats &s, const char *prefix = "");

} // namespace ps

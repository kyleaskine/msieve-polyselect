/* CADO-NFS size optimization (polyselect/size_optimization.c), the exact host path:
 * CADO's GMP arithmetic and candidate order, with optional exact recovery in the
 * rotation search (enabled by default) and this project's integral LLL
 * (sopt/lll_integral.h, Cohen 2.6.7 with CADO's delta = 1),
 * for degree 5 (degree 6's translation finder is not ported; other
 * degrees use CADO's k = 0 only). It has no caps beyond CADO's own, so it is the
 * fallback for every polynomial the fixed-width port can't finish, and the reference
 * the port is tested against. Host only; about CADO's speed.
 *
 * Copyright 2008-2026 the CADO-NFS authors (polyselect/size_optimization.c), LGPL-2.1+.
 */
#pragma once

#include <stdexcept>

#include "core/poly.h"

namespace ps {

constexpr unsigned SOPT_DEFAULT_MAX_STEPS = 300;
constexpr double SOPT_LOCAL_DESCENT_GUARD = 0.001;

/* Thrown where CADO would assert or crash: degree 6, or a degenerate pair */
struct SoptError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/* size_optimization(f_opt, g_opt, f_raw, g_raw, effort): rotations up to x^(d-2) g
 * and translations; returns the objective (L2 skew lognorm + expected_rotation_gain)
 * of the result */
double size_optimization(ZPoly &f_opt, ZPoly &g_opt, const ZPoly &f_raw, const ZPoly &g_raw,
                         unsigned effort, bool recover_roots = true);

/* Append the exact bounded rotation roots of a quintic and linear pair to a
 * DP_MAX-slot array, starting at count. */
void recover_host_rotation_roots(double *roots, unsigned &count, const ZPoly &f, const ZPoly &g);

/* sopt_local_descent with translation and rotations up to x^deg_rotation g */
double sopt_local_descent(ZPoly &f_opt, ZPoly &g_opt, const ZPoly &f_raw, const ZPoly &g_raw,
                          bool use_translation, int deg_rotation, unsigned max_iter);

/* L2_skew_lognorm: lognorm at the L2 skewness */
double L2_skew_lognorm(const ZPoly &f);

} // namespace ps

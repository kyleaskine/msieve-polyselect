/* CADO-NFS size optimization (polyselect/size_optimization.c), the exact host path:
 * the same GMP arithmetic, root finding (core/dpoly.h) and order of operations, with
 * this project's integral LLL (sopt/lll_integral.h, Cohen 2.6.7 with CADO's delta = 1),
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
constexpr double SOPT_MAX_VALUE_FOR_Q_ROOTS = 1e10;
constexpr unsigned SOPT_NB_RAT_APPROX_OF_Q_ROOTS = 16;
constexpr double SOPT_MAX_DEN_IN_RAT_APPROX_OF_Q_ROOTS = 100.0;
constexpr double SOPT_LOCAL_DESCENT_GUARD = 0.001;

/* Thrown where CADO would assert or crash: degree 6, or a degenerate pair */
struct SoptError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/* size_optimization(f_opt, g_opt, f_raw, g_raw, effort, 0): rotations up to x^(d-2) g
 * and translations; returns the objective (L2 skew lognorm + expected_rotation_gain)
 * of the result */
double size_optimization(ZPoly &f_opt, ZPoly &g_opt, const ZPoly &f_raw, const ZPoly &g_raw,
                         unsigned effort);

/* sopt_local_descent with translation and rotations up to x^deg_rotation g */
double sopt_local_descent(ZPoly &f_opt, ZPoly &g_opt, const ZPoly &f_raw, const ZPoly &g_raw,
                          bool use_translation, int deg_rotation, unsigned max_iter);

/* L2_skew_lognorm: lognorm at the L2 skewness */
double L2_skew_lognorm(const ZPoly &f);

} // namespace ps

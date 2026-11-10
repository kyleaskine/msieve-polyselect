/* Murphy's E value as CADO-NFS computes it (polyselect/murphyE.cpp). Host only.
 *
 * Rounding: murphyE.cpp is C++ (-O3 -march=native). objdump of its object shows 12
 * FMAs, all from the explicit fma() in polynomial.hpp's homogeneous evaluation
 * (addmul), while E += rho(vf) * rho(vg) is a separate multiply and add. The
 * coefficients become doubles with mpz_get_d, as CADO's number_context<double> does
 * for a 53-bit mantissa.
 *
 * This is the one copy of the integral: CADO's MurphyE takes its directions from
 * sincos(); msieve-s's cado_murphy (src/score/scorer.h) takes them from cos() and
 * sin(), cached per K. Both are exposed through Angles.
 *
 * Copyright 2010-2026 the CADO-NFS authors (polyselect/murphyE.cpp), LGPL-2.1+.
 */
#pragma once

#include "core/poly.h"
#include "score/alpha.h"

namespace ps {

/* CADO's MURPHY_K */
constexpr int MURPHY_K = 1000;
/* murphyE.cpp's and murphy_quadrature.h's PI (the same double as M_PI) */
constexpr double MURPHY_PI = 3.14159265358979324;

enum class Angles {
    sincos,  /* CADO's MurphyE */
    cos_sin, /* cado_murphy: cos() and sin(), cached per K up to 262144 */
};

/* Murphy's E at p.skew (which must be positive) over K angles, alpha to prime bound B.
 * Bf, Bg: smoothness bounds of the algebraic and rational sides; area: sieve area. */
double murphy_e(const PolyPair &p, double Bf, double Bg, double area, int K,
                unsigned long B = ALPHA_BOUND);

/* the integral with alpha given (CADO's MurphyE loop) */
double murphy_integral(const DPoly &f, const DPoly &g, double skew, double alpha_f,
                       double alpha_g, double Bf, double Bg, double area, int K,
                       Angles angles = Angles::sincos);

/* the homogeneous evaluation sum f[i] x^i y^(d-i), as polynomial.hpp's
 * eval_with_reference(tr, x, y) */
double homogeneous_eval(const DPoly &f, double x, double y);

} // namespace ps

/* Murphy's alpha, exactly as CADO-NFS computes it (polyselect/polyselect_alpha.c):
 * the same GMP arithmetic, recursion and order of double operations. That file is
 * C99, so nothing in it is fused. Host only; GPU paths that can't finish (recursion
 * caps, overflow) fall back to these functions.
 *
 * Copyright 2008-2026 the CADO-NFS authors (polyselect/polyselect_alpha.c), LGPL-2.1+.
 */
#pragma once

#include <stdexcept>

#include "core/mpz.h"

namespace ps {

constexpr unsigned long ALPHA_BOUND = 2000;      /* get_alpha_bound() in CADO's build */
constexpr unsigned long ALPHA_BOUND_SMALL = 100; /* polyselect_alpha.h */

/* Thrown for a polynomial with a zero discriminant (not square-free), on which CADO's
 * special_val0 recurses forever, so there is no reference value. The recursion is
 * otherwise bounded by log2 |disc| and never stopped early. The alpha functions also
 * throw std::invalid_argument for a prime bound above 2^16. */
struct AlphaRecursionError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/* alpha(F) for primes p <= B, affine plus projective (get_alpha) */
double get_alpha(const ZPoly &f, unsigned long B);
/* the projective part only (get_alpha_projective) */
double get_alpha_projective(const ZPoly &f, unsigned long B);
/* the affine part only (get_alpha_affine) */
double get_alpha_affine(const ZPoly &f, unsigned long B);
/* expected minimum alpha over 2^K rotations (expected_alpha; K natural log here) */
double expected_alpha(double logK);

/* the number of distinct roots of f mod p (mpz_poly_roots_ulong(NULL, f, p)) */
unsigned nroots_mod(const ZPoly &f, unsigned long p);

} // namespace ps

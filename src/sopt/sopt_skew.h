/* CADO's sopt_get_skewness (polyselect/size_optimization.c): the integer skew used by
 * size optimization's LLL, trunc((|g0 / f_d|)^(1/d)) in doubles. Host only (C and C++);
 * the GPU receives the result, so it never depends on its own pow() matching glibc's.
 *
 * One change from CADO: a skew that truncates to 0 (|g0| < |f_d|) becomes 1. With skew 0
 * every lattice row loses its x^d term, the LLL basis is dependent, and CADO's sopt
 * finds no candidate and aborts (BUG() in L2_skewness_derivative_numerator); with 1 the
 * lattice is independent and the pair is optimized like any other. No input CADO can
 * optimize changes. Both the exact path and the port take their skew from here. */
#pragma once

#include <math.h>
#include <gmp.h>

static inline void sopt_skew_mpz(mpz_t skew, const mpz_t g0, const mpz_t fd, int d)
{
    double s = pow(fabs(mpz_get_d(g0) / mpz_get_d(fd)), 1.0 / (double)d);
    mpz_set_d(skew, s);
    if (mpz_sgn(skew) == 0)
        mpz_set_ui(skew, 1);
}

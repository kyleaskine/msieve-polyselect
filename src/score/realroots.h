/* The number of real roots of an integer polynomial, as CADO's
 * mpz_poly_number_of_real_roots (utils/usp.c, Uspensky's method). For a square-free
 * f that is an integer invariant, so an exact Sturm sequence gives the same count.
 * CADO's behaviour on a polynomial with repeated roots isn't reproduced, so such
 * input is refused. Host only. */
#pragma once

#include <stdexcept>

#include "core/mpz.h"

namespace ps {

struct NotSquarefreeError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/* distinct real roots of f; throws NotSquarefreeError if f has a repeated root */
int number_of_real_roots(const ZPoly &f);

} // namespace ps

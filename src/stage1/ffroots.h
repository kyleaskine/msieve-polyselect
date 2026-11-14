/* Roots of a small polynomial modulo a 32-bit prime: msieve's poly_get_zeros
 * (gnfs/ffpoly.c), ported exactly. The order of the roots matters: stage 1 keeps only
 * the first num_roots_max of a composite's CRT combinations, so a different order would
 * change the search. From msieve (public domain, Jason Papadopoulos). */
#pragma once

#include <cstdint>

namespace ps { namespace s1 {

/* largest degree handled (msieve's MAX_POLY_DEGREE) */
const int kFFMaxDegree = 8;

/* The distinct roots of f mod p, f given by coef[0..degree], each already reduced mod p
   (msieve reduces with mpz_fdiv_ui), coef[degree] nonzero... or not: like msieve, a zero
   leading coefficient just lowers the degree. Writes them to zeros (room for degree
   entries) in msieve's order and returns their number. */
uint32_t roots_mod_p(uint32_t *zeros, const uint32_t *coef, int degree, uint32_t p);

}} // namespace ps::s1

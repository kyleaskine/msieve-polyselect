/* Content-derived seeds (msieve-s stage23_bench/tools/content_seeds.py): CADO's sopt
 * returns a*f + r*g with Res(f, g) = a*N. For each divisor d > 1 of a with
 * f + (u0 x + v0) g = 0 (mod d) for some (u0, v0) (solved per prime power of d, with
 * whichever of Y1, Y0 is a unit there, then CRT, centred), every rotation in that class
 * has content d, which ropt's proxy doesn't see; so f' = (f + (u0 x + v0) g)/d is
 * searched as a seed of its own. Host only. */
#pragma once

#include <vector>

#include "core/mpz.h"
#include "driver/json.h"

namespace ps {

struct ContentSeed {
    Mpz d, u0, v0;
    Json poly; /* {n, Y0, Y1, c0..c5}, no skew */
};

/* content_seeds(p, n) for the dict p (n, Y0, Y1, c0..c5), in increasing d. Throws
 * RunError if n doesn't divide Res(f, g), or if a check the reference asserts fails. */
std::vector<ContentSeed> content_seeds(const Json &p, const Mpz &n);

} // namespace ps

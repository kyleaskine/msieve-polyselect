/* A GNFS polynomial pair: algebraic f (degree d) and rational g = Y1 x + Y0, as CADO's
 * cado_poly with pols[0] = g and pols[1] = f. Reading and printing of the CADO format,
 * which is also what msieve -np1 -nps writes. Host only. */
#pragma once

#include <cstdio>
#include <istream>
#include <string>

#include "core/dpoly.h"
#include "core/mpz.h"

namespace ps {

/* The largest algebraic degree supported: DPoly holds DP_MAX coefficients, and the
 * combined skewness multiplies by the linear side (deg f + 1 < DP_MAX). */
constexpr int MAX_DEGREE_F = DP_MAX - 2;

struct PolyPair {
    Mpz n;
    bool has_n = false;
    ZPoly f; /* c0 .. cd */
    ZPoly g; /* Y0, Y1 */
    double skew = 0; /* 0: undefined, as CADO's cpoly->skew */
    bool has_skew = false; /* a skew line was read (Python's 'skew' in p) */
    /* the highest cN key read, which can exceed f.deg() if leading coefficients were
     * written as 0 (Python's polyfmt.degree counts keys); -1 if not read from text */
    int declared_deg = -1;
};

enum class ReadMode {
    /* Keys n, Y0, Y1, c0 .. c<MAX_DEGREE_F>, skew; anything else is an error, and
     * nothing is changed. For files this project writes and for tests. */
    Strict,
    /* CADO's cado_poly_set_plist: unknown keys are ignored, n or N is required, X<i>
     * is c<i>, both polynomials are divided by their content (with CADO's warning on
     * stderr), and n must divide the resultant. For cado_murphy-compatible input. */
    Cado,
};

/* Read the next block of "key: value" lines (CADO also accepts "key=value"): lines
 * starting with '#' are comments, blank lines separate blocks. Returns 1 if a block
 * was read, 0 at end of input, -1 on an error (err says which). */
int read_poly_block(std::istream &in, PolyPair &p, std::string &err, ReadMode mode);

/* CADO's cado_poly_fprintf: n, Y0, Y1, c0 .. cd, then "skew: %1.3f" */
void print_cado_poly(FILE *out, const PolyPair &p);

/* Res(f, g) is nonzero and divisible by n (gpu_pipeline.py's validate_poly) */
bool resultant_divisible(const PolyPair &p);

/* f(x + t) and g(x + t) */
void translate_pair(PolyPair &p, mpz_srcptr t);

/* coefficients as doubles with mpz_get_d (truncation), as double_poly_set_mpz_poly;
 * throws std::length_error if deg f >= DP_MAX */
DPoly dpoly_from(const ZPoly &f);

} // namespace ps

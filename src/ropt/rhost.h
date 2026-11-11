/* Host helpers of the root optimization (from msieve-s stage23_gpu/include/rhost.h and
 * rpool.h): the seed's size-model polynomial, the polynomial written for a cell, CADO's
 * exact values for a cell (the refinement's fallback), and the candidate pool format,
 * which saves the best cells before refinement so a later run can replay them. */
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "core/poly.h"
#include "ropt/rblock.h"
#include "ropt/rsieve.h"
#include "ropt/rsize.h"

namespace ps { namespace ropt {

/* the size model's integer width (512 bits) */
static const int RS_LP = 16;

/* the size model's f, g exactly; false unless f has degree 5, g is linear and every
 * coefficient fits Int<L> */
template <int L> bool rs_size_poly(RsizePoly<L> &R, const PolyPair &P);

/* a cell on its way through the search: the sieve's hit, then the proxy key, the
 * interpolated or exact lognorm L at translation t, and the exact alpha A */
struct RsCandidate {
    double key;
    Hit h;
    double L;
    int64_t t;
    double A;
};

/* f_{u,v} = f + (u x + v) g of the seed, exactly (GMP) */
ZPoly rs_rotated(const PolyPair &seed, int64_t u, int64_t v);

/* f_{u,v}(x + t) and g(x + t) for cell (u, v) at translation t, exactly (GMP, so any
 * cell can be written), with f's content divided out as CADO's ropt does (content
 * receives it, 0 if it doesn't fit an unsigned long) */
void rs_written_poly(PolyPair &out, const PolyPair &seed, int64_t u, int64_t v, int64_t t, unsigned long &content);

/* CADO's exact values for cell (u, v): the lognorm over integer translations (t: the
 * start in, the optimum out) and CADO's get_alpha to `bound`, both of f_{u,v} with its
 * content divided out (with the content left in, the lognorm is log d higher and alpha
 * log d lower, which at aw > 1 ranks such a cell (aw - 1) log d too well). A is NaN if
 * CADO's alpha has no value (f not square-free); get_alpha's other exceptions (a bound
 * above 2^16, bad_alloc) propagate. L is INFINITY if the size model overflows Int<16>. */
struct RsExact {
    double L, A;
};
RsExact rs_exact_cell(const PolyPair &seed, const RsizePoly<RS_LP> &R, int64_t u, int64_t v, int64_t &t,
                      unsigned long bound);

/* The pool: "S23_ROPT_POOL 1", aw and the projective flag, the seed (n, g, f), then
 * count lines "u v score key L t" (iostream, 17 significant digits) and "END". Bound to
 * the seed and aw: a pool for another seed or weight doesn't read. */
bool rs_pool_write(const std::string &path, const PolyPair &seed, double aw,
                   const std::vector<RsCandidate> &cells, size_t count);
bool rs_pool_read(const std::string &path, const PolyPair &seed, double aw, std::vector<RsCandidate> &cells);

} } // namespace ps::ropt

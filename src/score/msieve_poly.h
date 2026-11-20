/* msieve SVN 839's polynomial analysis (msieve_poly.cpp, public domain) and a skew
 * search that evaluates the same points as the aliquot tracker's skewopt, which grades
 * submissions on msieve's E at its best skew. best.poly's msieve-style comment prints
 * it (src/driver/pipeline_cmd.cpp). Host only. */
#pragma once

#include "core/mpz.h"

namespace ps {
namespace msieve839 {

struct Analysis {
    double skew = 0;     /* where f and g were analyzed */
    double norm = 0;     /* msieve's size score */
    double alpha = 0;    /* Murphy's alpha of f (msieve's root score) */
    double e = 0;        /* Murphy E (msieve's combined score) */
    unsigned rroots = 0; /* real roots of f */
};

/* f of degree 1..8 (f.c.back() nonzero) and g = g.c[1] x + g.c[0], at skew > 0, as
   msieve's analyze_poly. Throws std::invalid_argument for another shape. */
Analysis analyze(const ZPoly &f, const ZPoly &g, double skew);

/* at the skew where E peaks, found as skewopt does: from the nominal skew
   s0 = |c0 / cd|^(1/d), quarter [0.1 s0, 9 s0] down to s0 * 1e-9, assuming one maximum,
   then analyze there. f(0) = 0 has no nominal skew: std::invalid_argument. */
Analysis best_skew(const ZPoly &f, const ZPoly &g);

} // namespace msieve839
} // namespace ps

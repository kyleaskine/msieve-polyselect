/* The legacy-v1 ordering policy's text rules (STANDALONE_PLAN.md, "Ordering
 * policies"; SOURCE_MAP.md section 1). The reference pipeline ranks and deduplicates
 * on text written by Python (msieve-s scripts/gpu_pipeline.py and
 * stage23_bench/tools/polyfmt.py, final_scoring.py), so reproducing its choices means
 * reproducing that text exactly:
 *
 *   py_float_repr     Python's repr(float): the shortest round-trip digits, fixed
 *                     notation unless the decimal exponent is below -4 or above 15,
 *                     ".0" on integral values ("skew: 67108864.0")
 *   cado_poly_text    polyfmt.cado_poly_text: n, Y0, Y1, c0 .. cd, "skew: <repr>" if
 *                     the polynomial has a skew; each line ends in "\n"
 *   msieve_ms_line    polyfmt.msieve_ms_line: "cd .. c0 Y1 Y0 proj exp_E 0", the two
 *                     stats as %.2f; the seed sort's tie-break key, compared bytewise
 *   normalize_content final_scoring.normalize_row: divide the content out of the
 *                     algebraic coefficients, multiplying source_content by it
 */
#pragma once

#include <string>

#include "core/poly.h"

namespace ps {

std::string py_float_repr(double x);

/* with_skew: whether the Python dict had a 'skew' key (p.skew is then printed) */
std::string cado_poly_text(const PolyPair &p, bool with_skew);

std::string msieve_ms_line(const PolyPair &p, double proj, double exp_E);

/* Divides f by its content and returns that content (1 if primitive). Throws
 * std::runtime_error, as normalize_row raises, if n is missing or <= 1, or if the
 * content is zero or shares a factor with n. */
Mpz normalize_content(PolyPair &p);

} // namespace ps

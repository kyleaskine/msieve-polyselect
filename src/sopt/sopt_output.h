/* The text sopt prints for each polynomial, as msieve-s s23_sopt's cio_print_pair
 * (stage23_gpu/tools/cado_io.c) with CADO's printers, so the pipeline and its tools
 * read it unchanged:
 *
 *   (blank line)
 *   ### Input raw polynomial (i) ###
 *   # n: ... # Y0: ... # c0: ... # skew: <combined skewness of raw, %1.3f>
 *   [# # side 1 ... stats of raw, with raw_stats]
 *   ### Size-optimized polynomial (i) ###
 *   n: ... Y0: ... c0: ... skew: <combined skewness, %1.3f>
 *   # side 1 lognorm ..., exp_E ..., alpha ... (proj ...), N real roots
 *
 * Both skews are recomputed (cio_to_cado zeroes them). Host only. */
#pragma once

#include <string>

#include "core/poly.h"

namespace ps {

/* cado_poly_fprintf(out, prefix, cpoly) to a string */
std::string format_cado_poly(const PolyPair &p, const char *prefix);

/* the whole pair, raw and optimized, as cio_print_pair(out, index, raw, opt, raw_stats) */
std::string format_sopt_pair(unsigned long index, const PolyPair &raw, const PolyPair &opt,
                             bool raw_stats);

} // namespace ps

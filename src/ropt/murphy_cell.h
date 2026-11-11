/* The MurphyE refinement of one refined cell (from msieve-s stage23_gpu/tools/
 * murphy_cell.h): its written polynomial (rhost.h, exact), refined in place
 * (murphy_refine.h). Cells without a finite size or alpha are skipped, not attempted:
 * the refinement counts and leaves those out before MurphyE. Host only. */
#pragma once

#include <cmath>

#include "ropt/murphy_refine.h"
#include "ropt/rhost.h"

namespace ps { namespace ropt {

struct MurphyCell {
    PolyPair poly;
    MurphyResult result;
    unsigned long content = 1;
    bool attempted = false;

    /* evaluator: the worker's GPU evaluator, or null for the host; alpha (the
       refinement's) is then audited against CADO's when the evaluator audits */
    void refine(const PolyPair &seed, int64_t u, int64_t v, int64_t t, double lognorm, double alpha,
                const MurphyConfig &config, MurphyEvaluator *evaluator)
    {
        if (!std::isfinite(lognorm) || !std::isfinite(alpha))
            return;
        rs_written_poly(poly, seed, u, v, t, content);
        attempted = true;
        result = murphy_refine(poly, config, evaluator, evaluator ? &alpha : nullptr);
    }

    /* attempted, and no MurphyE value (f not square-free, a zero or nonfinite integral)
       or the evaluator was cancelled */
    bool failed() const { return attempted && !result.valid; }
};

} } // namespace ps::ropt

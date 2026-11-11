/* MurphyE refinement of a written cell (s23_ropt -murphy, from msieve-s
 * stage23_gpu/tools/murphy_rank.{h,cpp} and stage23_bench/tools/murphy_search.h): from
 * MurphyE's best skew on the fixed grid, a bounded pattern search over translation and
 * log2 skew at K points, then the starting configuration (control) and the search's best
 * (proposal) both evaluated at Keval points; the proposal is kept only if it is better at
 * both K and Keval. Host control and exact GMP translations; the integrals run either on
 * the host (M1's murphy_at, CADO's integral) or through an evaluator (the GPU's, which
 * agrees to about 1e-15 relative but not bitwise). Alpha is CADO's get_alpha for both
 * sides. */
#pragma once

#include <cstddef>

#include "core/poly.h"

namespace ps { namespace ropt {

/* one MurphyE integral, as plain doubles (coefficients by mpz_get_d) */
struct MurphyIntegralInput {
    double f[6] = {}, g[2] = {};
    double skew = 0, af = 0, ag = 0, Bf = 0, Bg = 0, area = 0;
    int degree = 0, K = 0;
};

/* evaluates batches of integrals (all with the same K); false without cancelled() means
 * the evaluator refused this input (deterministically) and the cell is redone on the
 * host. cancelled() means the stage stops: an audit failure (fatal: never hidden by a
 * host retry) or a device failure (the caller redoes every cell on the host). */
struct MurphyEvaluator {
    virtual ~MurphyEvaluator() = default;
    virtual bool evaluate(const MurphyIntegralInput *input, size_t n, double *output) = 0;
    virtual bool cancelled() const { return false; }
    /* audit the alpha the caller supplied against CADO's (only when auditing) */
    virtual bool check_alpha(double supplied, double reference)
    {
        (void)supplied;
        (void)reference;
        return true;
    }
};

/* the host integral with CADO's rho and angle order: the audit's reference */
double murphy_integral_reference(const MurphyIntegralInput &in);

struct MurphyConfig {
    double Bf = 0, Bg = 0, area = 0; /* explicit job bounds required */
    int K = 16000, Keval = 64000, maxeval = 384;
};

struct MurphyResult {
    double score = 0, skew = 0, control = 0, proposal = 0, lognorm = 0;
    long translation = 0;
    int calls = 0;
    bool valid = false, accepted = false, limited = false;
    bool gpu = false, fallback = false;
};

/* finite Bf, Bg > 1, area > 0, K >= 16000, Keval >= 4 K, maxeval >= 32 */
bool murphy_config_valid(const MurphyConfig &c);

/* Refine q (primitive, deg f 1..5, linear g) in place: on success q is the chosen exact
 * pair (translated by result.translation when accepted). known_alpha, if given, is
 * audited against CADO's alpha by the evaluator. Not valid if q has no MurphyE value (f
 * not square-free, a zero or nonfinite integral) or the evaluator was cancelled.
 * Thread-safe with a private evaluator per worker; throws only what the host integral
 * or alpha throw for a reason other than a non-square-free f (bad_alloc, say). */
MurphyResult murphy_refine(PolyPair &q, const MurphyConfig &c, MurphyEvaluator *evaluator = nullptr,
                           const double *known_alpha = nullptr);

} } // namespace ps::ropt

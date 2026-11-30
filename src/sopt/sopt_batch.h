/* Size optimization of a batch with the fixed-width port (sopt/sopt.h, as msieve-s
 * s23_sopt runs it), on CPU threads; every polynomial the port flags (SOPT_FAIL:
 * overflow, recursion or loop caps, a dependent LLL basis, non-finite values) or can't
 * take (not degree 5, wider than its integers) is redone on the exact host path
 * (sopt/sopt_exact.h), so the result is always CADO's. Host only. */
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "core/poly.h"

namespace ps {

/* why a polynomial was redone on the exact path */
enum class SoptRedo {
    untaken, /* the port can't take it: not degree 5, too wide, effort too high (or no scratch) */
    flagged, /* the port flagged it (SOPT_FAIL) */
};

inline const char *sopt_redo_reason(SoptRedo r)
{
    return r == SoptRedo::flagged ? "port flagged it" : "port can't take it: not degree 5, too wide or effort too high";
}

struct SoptFallback {
    size_t index; /* within the batch */
    SoptRedo why;
};

struct SoptBatchStats {
    long candidates = 0, kept = 0;
    /* each polynomial redone on the exact path, in batch order */
    std::vector<SoptFallback> fallbacks;
};

/* opts[i] receives raws[i] optimized at the given effort (0..100). errors[i] is set
 * (and opts[i] left as raws[i]) if even the exact path fails. An optional
 * progress callback receives the number processed so far, serialized across
 * workers. It must not throw. */
void sopt_batch_cpu(const std::vector<PolyPair> &raws, std::vector<PolyPair> &opts,
                    std::vector<std::string> &errors, unsigned effort, int threads,
                    SoptBatchStats &stats, bool recover_roots = true,
                    const std::function<void(size_t)> &progress = {});

/* the largest effort the fixed-width port takes (its candidate arrays are sized for it) */
unsigned sopt_port_max_effort();

} // namespace ps

/* Root optimization of one seed: msieve-s s23_ropt's search mode, the production path
 * (stage23_gpu/tools/s23_ropt.cu), on the GPU or the CPU.
 *
 * For the seed (CADO format, degree 5) it scores cells (u, v) of f_{u,v} = f + (u x + v) g:
 *   1. The size model (ropt/rsize.h): from u = 0 outwards, each line's minimum lognorm
 *      after re-translation, and its band, the v where that lognorm is within the budget
 *      of the best line minimum; each direction stops `patience` lines after the line
 *      minima exceed the best + budget + 0.3, or after maxlines / 2 lines within the
 *      budget. maxcells lowers the budget in steps of 0.25 (not below 0.5) until the bands
 *      hold at most that many cells; if they still hold more, only the lines nearest the
 *      best line are kept, the last one trimmed around its minimum.
 *   2. The root sieve over the bands (ropt/rsieve.h, rblock.h): every block's exact best
 *      k cells by the proxy E = lognorm + aw alpha_s, lognorm interpolated between knots,
 *      alpha_s the sieve's alpha (p < 200: affine roots to p^e <= 200, projective to
 *      p^(e+3)). The best max(rerank, refine, top) by E form the pool (saved by
 *      pool_out; pool_in replays a saved pool instead of steps 1 and 2).
 *   3. Refinement (ropt/rscreen.h): the pool's exact lognorm over integer translations
 *      and alpha to 2000, of the polynomial as written (content divided out), re-ranked
 *      by Ea = lognorm + aw alpha. The output is the best max(top, refine), written as
 *      CADO-format polynomials, translated.
 *   4. With murphy: every pool cell's translation and skew optimized for MurphyE
 *      (ropt/murphy_refine.h) and the output ranked by validated MurphyE instead.
 *      If the device fails during the stage, every cell is redone on the host.
 *
 * Every ranking uses a total order (key, then u, then v), so results don't depend on
 * threads, launch sizes or the order hits arrive in. The CPU and GPU sieves and
 * refinements are bit-identical; MurphyE on the GPU agrees with the host to about 1e-15
 * relative, so murphy outputs depend on where it ran. */
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "ropt/murphy_refine.h"

namespace ps { namespace ropt {

class RoptGpu;

struct RoptOptions {
    std::string poly, out, pool_in, pool_out;
    double budget = 0.5, aw = 1.0, maxcells = 0;
    int64_t umax = 5000;
    int top = 20, k = 8, seg_log = 20, threads = 8, refine = 200, rerank = 4096;
    int maxlines = 1000, patience = 20, launch_log2 = 32;
    bool murphy = false, murphy_check = false;
    MurphyConfig mc;
};

/* Parse s23_ropt's search options (argv[0] is skipped). -cpu, -dev, -refine-gpu and
 * -murphy-gpu are the caller's (where things run) and are returned in cpu and dev; the
 * last two are accepted and ignored, the GPU being the default. Returns false with err
 * set on a bad option or combination. */
bool parse_ropt_args(int argc, char **argv, RoptOptions &o, bool &cpu, int &dev, std::string &err);

/* thrown by ropt_job when its cancel flag is set */
struct RoptCancelled : std::runtime_error {
    RoptCancelled() : std::runtime_error("root optimization cancelled") {}
};

/* Run one job, with the GPU if gpu is non-null and on the CPU otherwise; the report
 * goes to log, diagnostics (why it failed, fallbacks, progress, cells left out) to diag,
 * the GPU's included. Returns 0 done, 1 failed (no finite line minimum, or no valid
 * MurphyE cell), 2 bad input, I/O error, -murphy-check without a GPU, or a failed GPU
 * MurphyE audit. s23_ropt's 3 (written, some MurphyE cells failed) is gone: a device
 * failure redoes the job's MurphyE on the host, and a cell without a value (f not
 * square-free, a size beyond Int<16>, a zero MurphyE integral) is counted in the log
 * and left out, not a failure. If cancel is given and becomes true, the job stops at
 * its next check (between stages, after each sieve launch, between MurphyE cells) and
 * throws RoptCancelled, leaving its outputs incomplete. Throws what the host arithmetic
 * throws (bad_alloc) and RoptGpu's runtime_error. */
int ropt_job(const RoptOptions &o, RoptGpu *gpu, FILE *log, FILE *diag = stderr,
             const std::atomic<bool> *cancel = nullptr);

} } // namespace ps::ropt

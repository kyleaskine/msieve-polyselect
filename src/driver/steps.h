/* Steps and checks that polyselect import and polyselect ropt share. Host code. */
#pragma once

#include <functional>
#include <string>

#include "core/mpz.h"
#include "driver/json.h"
#include "driver/pyformats.h"
#include "driver/rundir.h"

namespace ps {

/* where and how fast a sopt step runs (not part of its signature) */
struct SoptStepExec {
    int threads = 8, dev = 0;
    double slice = 10;
    bool cpu = false; /* the CPU port; otherwise the GPU, which must be usable */
};

/* The step `step`: size optimization of input_rel at `effort` into output_rel, the pairs
 * alone (the line naming the path and batch size goes to logs/<step>.log, so the output
 * depends on the input only), then committed with `sig`; nothing if already done.
 * Throws RunError if the input can't be optimized, std::runtime_error for the GPU or
 * I/O. */
void run_sopt_step(RunDir &run, const std::string &step, const Json &sig, const std::string &input_rel,
                   const std::string &output_rel, unsigned effort, const SoptStepExec &x,
                   size_t total = 0);

/* gpu_pipeline.index_sopt's checks over the sopt output at `path`: each pair's raw and
 * optimized polynomials pass validate_poly against n (taken from the first optimized
 * polynomial if have_n is false; then n is set), every optimized one has a skew, and
 * the pairs, both header counts and `expected` (if >= 0) agree. emit receives the
 * pairs in order. Returns their number; throws RunError. */
size_t check_sopt_output(const std::string &path, Mpz &n, bool have_n, long long expected,
                         const std::function<void(SoptPair &&)> &emit);

} // namespace ps

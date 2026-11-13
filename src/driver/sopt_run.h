/* The batch loop of polyselect sopt (src/driver/sopt_cmd.cpp), for the command and the
 * pipeline's sopt steps: polynomials read with CADO's reader semantics, optimized in
 * batches (the GPU port by default, the CPU port, or the exact host path), printed in
 * input order in s23_sopt's format (src/sopt/sopt_output.h). On the GPU path one batch's
 * stats and printing overlap the next batch on the device. Host code; the GPU is
 * reached through sopt/sopt_gpu.h. */
#pragma once

#include <cstdio>
#include <istream>

#include "sopt/sopt_gpu.h"

namespace ps {

struct SoptRunOptions {
    unsigned effort = 0;
    int threads = 8;
    size_t batch = 4096;
    bool raw_stats = false;
    bool exact = false;       /* the exact host path for everything */
    bool cpu = false;         /* the CPU port */
    bool require_gpu = false; /* GPU path: stop (status 2) if the GPU is unusable, not use the CPU */
    /* the first line, "# polyselect sopt: effort E, <path>, batches of N", goes to out
       (s23_sopt's format); if false it goes to the log, so out depends on the input
       alone and not on the path or on the batch size free VRAM allowed */
    bool header = true;
    SoptGpuOptions gpu;
};

/* Writes the pairs to `out`, diagnostics to `log`. Returns 0 if every polynomial was
 * printed; 1 if a malformed block or a polynomial nothing can optimize stopped it
 * (everything before is printed); 2 if the GPU is broken (its log differs from the
 * host's), unusable with require_gpu, or failed during a batch, or if writing `out`
 * failed. Doesn't check the options (cmd_sopt does). */
int sopt_run(const SoptRunOptions &o, std::istream &in, FILE *out, FILE *log);

} // namespace ps

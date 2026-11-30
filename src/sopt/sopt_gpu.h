/* The GPU path of size optimization (src/sopt/sopt_gpu.cu), as msieve-s s23_sopt runs
 * it: each of sopt/sopt.h's five phases is a work queue that warps take 32 items at a
 * time from; a launch stops taking items after a time slice (default 10 s) and is
 * relaunched until the queue is empty, so no launch nears the WSL2 watchdog. Before
 * use, the device's log is checked bit for bit against the host's (core/host_log_check.h).
 * Every polynomial the port flags is redone on the exact host path. */
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/poly.h"
#include "sopt/sopt_batch.h"

namespace ps {

/* Progress within a GPU phase: completed items and the phase's work count. */
using SoptGpuProgress = std::function<void(const char *, size_t, size_t)>;

struct SoptGpuOptions {
    int dev = 0;
    double slice = 10;         /* seconds per launch */
    double scratch_frac = 0.5; /* of the VRAM free after the candidate slots */
    bool recover_roots = true;
};

class SoptGpu;

struct SoptGpuOpen {
    std::unique_ptr<SoptGpu> gpu; /* null if the GPU path can't run */
    std::string why;              /* if it can't */
    /* false: the GPU is unavailable (no such device, too little free VRAM, effort above
     * the port's, a host log the check doesn't know), and the CPU path should be used.
     * true: the device's log differs from the host's, which means a toolkit or driver
     * problem to fix, not something to work around silently. */
    bool broken = false;
    /* the host and device log checks, one line each, for the caller's log */
    std::string report;
};

class SoptGpu {
  public:
    static SoptGpuOpen open(unsigned effort, size_t batch, const SoptGpuOptions &o);
    virtual ~SoptGpu() = default;
    /* the batch size the candidate slots allow (<= the requested one) */
    virtual size_t batch() const = 0;
    virtual std::string describe() const = 0;
    /* as sopt_batch_cpu, for any number of polynomials (in chunks of batch()); threads
     * run the exact fallbacks. A CUDA failure throws std::runtime_error: the results
     * could be partial, so the run should stop. */
    virtual void run(const std::vector<PolyPair> &raws, std::vector<PolyPair> &opts,
                     std::vector<std::string> &errors, int threads, SoptBatchStats &stats,
                     const SoptGpuProgress &progress = {}) = 0;
    /* per-phase seconds and launch count so far */
    virtual std::string phase_summary() const = 0;
};

} // namespace ps

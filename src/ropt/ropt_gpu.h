/* The GPU side of root optimization (src/ropt/ropt_gpu.cu): the root sieve's kernels,
 * the refinement arithmetic of rscreen.h, and MurphyE integrals. One RoptGpu serves every
 * job of a process (its buffers and the device log check are set up once). Host code
 * sees only this interface, so host builds and tests link without CUDA. */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ropt/murphy_refine.h"
#include "ropt/rblock.h"
#include "ropt/rhost.h"

namespace ps { namespace ropt {

/* one cell of the refinement: (u, v, t) in; the size L at the best translation from t
 * (content's log subtracted), alpha A, and whether the arithmetic went through */
struct RsRefineCell {
    int64_t u, v, t;
    double L, A;
    bool failed;
};

/* one MurphyE stage's shared state, owned by the job: an audit failure (fatal) or a
 * device failure (the job then redoes every cell on the host, so which cells ran where
 * never depends on the thread schedule) in any worker stops all of them */
struct MurphyJobFlags {
    std::atomic<bool> audit_failed{false}, device_failed{false};
};

/* a worker's MurphyE evaluator on the device, with its counts for the job's report */
struct MurphyGpuEvaluator : MurphyEvaluator {
    size_t calls = 0, integrals = 0, uploads = 0;
    double max_relative_error = 0, max_alpha_error = 0;
    bool audit_failed = false;
    /* before each job's MurphyE stage: clears the counts and attaches the job's flags
       and its diagnostics stream; end_job detaches them (the flags live on the job's
       stack) */
    virtual void begin_job(MurphyJobFlags &flags, FILE *diag)
    {
        calls = integrals = uploads = 0;
        max_relative_error = max_alpha_error = 0;
        audit_failed = false;
        job_ = &flags;
        diag_ = diag ? diag : stderr;
    }
    void end_job()
    {
        job_ = nullptr;
        diag_ = stderr;
    }
    bool cancelled() const override
    {
        return audit_failed || (job_ && (job_->audit_failed.load(std::memory_order_relaxed) ||
                                         job_->device_failed.load(std::memory_order_relaxed)));
    }

  protected:
    FILE *diag_ = stderr; /* the job's diagnostics */
    void fail_audit()
    {
        audit_failed = true;
        if (job_)
            job_->audit_failed.store(true, std::memory_order_relaxed);
    }
    void fail_device()
    {
        if (job_)
            job_->device_failed.store(true, std::memory_order_relaxed);
    }

  private:
    MurphyJobFlags *job_ = nullptr;
};

class RoptGpu;

struct RoptGpuOpen {
    std::unique_ptr<RoptGpu> gpu; /* null if the GPU can't be used */
    std::string why;
    bool broken = false; /* the device log differs from the host's: an error */
};

class RoptGpu {
  public:
    static RoptGpuOpen open(int dev);
    virtual ~RoptGpu() = default;
    virtual std::string name() const = 0;
    /* The root sieve over segs' blocks (rblock.h), each block's best k by the proxy, in
     * launches of about 2^launch_log2 cells; keep receives each launch's hits. Returns
     * the number of blocks sieved; report gets a line about the launches. Throws
     * std::runtime_error on a CUDA failure. */
    virtual size_t sieve(const RsSeed &S, const std::vector<float> &PT, const std::vector<Seg> &segs, int seg_log,
                         int k, float aw, int launch_log2, const std::function<void(const Hit *, size_t)> &keep,
                         std::string &report) = 0;
    /* rscreen.h's arithmetic for every cell, alpha to `bound`; false if the device
       couldn't (the cells are then untouched and the host does it), with why on diag */
    virtual bool refine(const RsizePoly<RS_LP> &r, std::vector<RsRefineCell> &cells, int bound, FILE *diag) = 0;
    /* evaluators for `workers` threads (made once, kept across jobs) */
    virtual std::vector<MurphyGpuEvaluator *> murphy_evaluators(size_t workers, bool check) = 0;
};

} } // namespace ps::ropt

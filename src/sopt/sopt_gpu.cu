/* GPU size optimization: the CUDA part of msieve-s stage23_gpu/tools/s23_sopt.cu
 * (phase kernels, time-sliced work queues, worker sizing, the device log check), with
 * the exact host path as its fallback. */
#include "sopt/sopt_gpu.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <stdexcept>

#include "core/host_log_check.h"
#include "sopt/sopt_port_host.h"

namespace ps {

namespace {

constexpr int LP = 16;  /* polynomial coefficients: 512 bits */
constexpr int LL = 128; /* LLL and discriminant: 4096 bits */
constexpr int DEG = 5;
using Scratch = dev::SoptScratch<LP, LL, DEG>;
using Poly = dev::SoptPoly<LP, DEG>;
using Cand = dev::SoptCand<LP, DEG>;

enum Phase { PH_PREPARE, PH_LLL, PH_DEDUPE, PH_DESCENT, PH_REDUCE, PH_COUNT };
const char *phase_name[PH_COUNT] = {"prepare", "lll", "dedupe", "descent", "reduce"};

/* What a phase works on. Per-polynomial phases take item i = polynomial i; the
 * candidate phases take items[i] = the candidate's slot, polynomial * maxk + j. */
struct Ctx {
    Poly *polys;
    Cand *cands;
    const unsigned *items;
    int maxk, effort;
    bool recover_roots;
};

template <int PH> __device__ void run_item(const Ctx &c, unsigned i, Scratch &S)
{
    if (PH == PH_PREPARE) {
        dev::sopt_prepare<LP, LL, DEG>(c.polys[i], c.cands + (size_t)i * c.maxk, c.effort, S, c.recover_roots);
    } else if (PH == PH_LLL) {
        const unsigned slot = c.items[i];
        dev::sopt_lll<LP, LL, DEG>(c.polys[slot / c.maxk], c.cands[slot], S);
    } else if (PH == PH_DEDUPE) {
        dev::sopt_dedupe<LP, DEG>(c.polys[i], c.cands + (size_t)i * c.maxk);
    } else if (PH == PH_DESCENT) {
        dev::sopt_descent<LP, LL, DEG>(c.cands[c.items[i]], S);
    } else {
        dev::sopt_reduce<LP, DEG>(c.polys[i], c.cands + (size_t)i * c.maxk);
    }
}

__device__ uint64_t launch_start;

/* launched just before a phase kernel on the same stream: the start of its time slice */
__global__ void stamp_kernel()
{
    launch_start = dev::now_ns();
}

/* Each warp takes 32 consecutive items at a time until the queue is empty or the
 * slice is over. A warp's first chunk ignores the deadline only while the launch has
 * taken nothing yet (the queue head is still at `start`), so every launch makes
 * progress whatever the slice, while blocks that start late stop at once. */
template <int PH>
__global__ void phase_kernel(Ctx c, unsigned n, unsigned *next, unsigned start, Scratch *scr,
                             uint64_t slice_ns)
{
    const unsigned lane = threadIdx.x & 31;
    Scratch &S = scr[blockIdx.x * blockDim.x + threadIdx.x];
    const uint64_t deadline = launch_start + slice_ns;
    for (bool first = true;; first = false) {
        unsigned base = 0, stop = 0;
        if (lane == 0) {
            const bool exempt = first && *(volatile unsigned *)next == start;
            if (!exempt && dev::now_ns() > deadline)
                stop = 1;
            else {
                base = atomicAdd(next, 32u);
                stop = base >= n;
            }
        }
        base = __shfl_sync(0xffffffffu, base, 0);
        stop = __shfl_sync(0xffffffffu, stop, 0);
        if (stop)
            break;
        if (base + lane < n)
            run_item<PH>(c, base + lane, S);
    }
}

/* a CUDA failure in the middle of a batch: its results could be partial, so run()
 * throws and the caller stops */
[[noreturn]] void cuda_failed(cudaError_t e, int line)
{
    char buf[256];
    snprintf(buf, sizeof buf, "%s:%d: %s", __FILE__, line, cudaGetErrorString(e));
    throw std::runtime_error(buf);
}
#define CUDA_CHECK(x)                                                                      \
    do {                                                                                   \
        const cudaError_t e = (x);                                                         \
        if (e != cudaSuccess)                                                              \
            cuda_failed(e, __LINE__);                                                      \
    } while (0)

constexpr int BLOCK = 32;

class Gpu final : public SoptGpu {
  public:
    Gpu(unsigned effort, const SoptGpuOptions &o) : effort_(effort), opt_(o) {}
    /* the device's buffers for batches of up to `batch` polys (fewer if VRAM is short);
     * false, with why, if the GPU can't be used after all (out of memory, say) */
    bool init(size_t batch, std::string &why)
    {
        auto ok = [&](cudaError_t e, const char *what) {
            if (e == cudaSuccess)
                return true;
            why = std::string(what) + ": " + cudaGetErrorString(e);
            cudaGetLastError(); /* clear a non-sticky error */
            return false;
        };
        maxk_ = dev::sopt_max_cand((int)effort_);
        /* 64 KB of stack per thread, as s23_sopt. The limit is the context's, and the
         * driver reserves it for every resident thread, so the destructor puts the old
         * one back: a later user of the context in this process (the pipeline's root
         * optimization asks for 32 KB) mustn't inherit 64 KB. */
        if (!ok(cudaSetDevice(opt_.dev), "cudaSetDevice") ||
            !ok(cudaDeviceGetLimit(&old_stack_, cudaLimitStackSize), "cudaDeviceGetLimit"))
            return false;
        restore_stack_ = true;
        if (!ok(cudaDeviceSetLimit(cudaLimitStackSize, 64 * 1024), "setting a 64 KB stack"))
            return false;
        /* candidate slots: at most 1.5 GB and 40% of the VRAM free after the stack */
        size_t free_b = 0, total_b = 0;
        if (!ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo"))
            return false;
        const double slot_bytes = std::min(1.5e9, 0.4 * (double)free_b);
        const size_t max_batch = (size_t)(slot_bytes / ((double)maxk_ * sizeof(Cand)));
        if (max_batch == 0) {
            why = "too little free VRAM for one polynomial's candidates";
            return false;
        }
        batch_ = std::min(std::max<size_t>(batch, 1), max_batch);
        cudaDeviceProp prop;
        if (!ok(cudaGetDeviceProperties(&prop, opt_.dev), "cudaGetDeviceProperties"))
            return false;
        name_ = prop.name;
        int nb[3] = {};
        if (!ok(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb[0], phase_kernel<PH_PREPARE>, BLOCK, 0), "occupancy") ||
            !ok(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb[1], phase_kernel<PH_LLL>, BLOCK, 0), "occupancy") ||
            !ok(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb[2], phase_kernel<PH_DESCENT>, BLOCK, 0), "occupancy"))
            return false;
        workers_ = std::max(1, std::max(nb[0], std::max(nb[1], nb[2]))) * prop.multiProcessorCount * BLOCK;
        const size_t ncand = batch_ * maxk_;
        if (!ok(cudaMalloc(&polys_, batch_ * sizeof(Poly)), "allocating polys") ||
            !ok(cudaMalloc(&cands_, ncand * sizeof(Cand)), "allocating candidate slots") ||
            !ok(cudaMalloc(&items_, ncand * sizeof(unsigned)), "allocating work items") ||
            !ok(cudaMalloc(&next_, sizeof(unsigned)), "allocating the queue head") ||
            !ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo"))
            return false;
        /* scratch (about 220 KB per worker) capped at a fraction of what's left, so a
         * shared GPU doesn't run out: fewer workers only means fewer warps in flight */
        const size_t cap = (size_t)(opt_.scratch_frac * (double)free_b) / sizeof(Scratch) / BLOCK * BLOCK;
        if ((size_t)workers_ > cap)
            workers_ = (int)std::max<size_t>(cap, BLOCK);
        if (!ok(cudaMalloc(&scr_, (size_t)workers_ * sizeof(Scratch)), "allocating scratch"))
            return false;
        slots_gb_ = ncand * sizeof(Cand) / 1e9;
        return true;
    }
    ~Gpu() override
    {
        cudaSetDevice(opt_.dev);
        cudaFree(polys_);
        cudaFree(cands_);
        cudaFree(items_);
        cudaFree(next_);
        cudaFree(scr_);
        if (restore_stack_ && cudaDeviceSetLimit(cudaLimitStackSize, old_stack_) != cudaSuccess)
            cudaGetLastError();
    }
    size_t batch() const override { return batch_; }
    std::string describe() const override
    {
        char buf[256];
        snprintf(buf, sizeof buf, "%s, %d workers (%.2f GB scratch), %.2f GB for %zu candidate slots",
                 name_.c_str(), workers_, workers_ * sizeof(Scratch) / 1e9, slots_gb_,
                 batch_ * (size_t)maxk_);
        return buf;
    }
    std::string phase_summary() const override
    {
        std::string s = "phases:";
        char buf[64];
        for (int ph = 0; ph < PH_COUNT; ph++) {
            snprintf(buf, sizeof buf, " %s %.2f s", phase_name[ph], phase_secs_[ph]);
            s += buf;
        }
        snprintf(buf, sizeof buf, "; %d launches", launches_);
        return s + buf;
    }

    void run(const std::vector<PolyPair> &raws, std::vector<PolyPair> &opts,
             std::vector<std::string> &errors, int threads, SoptBatchStats &stats,
             const SoptGpuProgress &progress) override
    {
        /* the calling thread's device (polyselect run's e0 stream opens on one thread and
           runs on another) */
        CUDA_CHECK(cudaSetDevice(opt_.dev));
        opts = raws;
        errors.assign(raws.size(), std::string());
        for (size_t at = 0; at < raws.size(); at += batch_)
            run_chunk(raws, at, std::min(raws.size(), at + batch_), opts, errors, threads, stats, progress);
    }

  private:
    /* raws[at..end), at most batch_ of them, into opts and errors */
    void run_chunk(const std::vector<PolyPair> &raws, size_t at, size_t end, std::vector<PolyPair> &opts,
                   std::vector<std::string> &errors, int threads, SoptBatchStats &stats,
                   const SoptGpuProgress &progress)
    {
        const size_t n = end - at;
        std::vector<Poly> P(n);
        std::vector<char> taken(n);
        for (size_t i = 0; i < n; i++) {
            taken[i] = sopt_load(P[i], raws[at + i]);
            P[i].status = taken[i] ? dev::SOPT_OK : dev::SOPT_FAIL;
        }
        const Ctx c = {polys_, cands_, items_, maxk_, (int)effort_, opt_.recover_roots};
        auto t0 = std::chrono::steady_clock::now();
        auto lap = [&](int ph) {
            auto t = std::chrono::steady_clock::now();
            phase_secs_[ph] += std::chrono::duration<double>(t - t0).count();
            t0 = t;
        };
        std::vector<unsigned> items;
        std::vector<int> state(n * maxk_);
        CUDA_CHECK(cudaMemcpy(polys_, P.data(), n * sizeof(Poly), cudaMemcpyHostToDevice));
        phase<PH_PREPARE>(c, (unsigned)n);
        CUDA_CHECK(cudaMemcpy(P.data(), polys_, n * sizeof(Poly), cudaMemcpyDeviceToHost));
        lap(PH_PREPARE);
        build_items(items, P, nullptr, -1);
        stats.candidates += (long)items.size();
        upload_items(items);
        phase<PH_LLL>(c, (unsigned)items.size(), progress, "LLL candidates");
        lap(PH_LLL);
        phase<PH_DEDUPE>(c, (unsigned)n);
        CUDA_CHECK(cudaMemcpy(P.data(), polys_, n * sizeof(Poly), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy2D(state.data(), sizeof(int), (char *)cands_ + offsetof(Cand, state),
                                sizeof(Cand), sizeof(int), n * maxk_, cudaMemcpyDeviceToHost));
        build_items(items, P, &state, dev::CAND_LLL);
        stats.kept += (long)items.size();
        lap(PH_DEDUPE);
        upload_items(items);
        phase<PH_DESCENT>(c, (unsigned)items.size(), progress, "descent candidates");
        lap(PH_DESCENT);
        phase<PH_REDUCE>(c, (unsigned)n);
        CUDA_CHECK(cudaMemcpy(P.data(), polys_, n * sizeof(Poly), cudaMemcpyDeviceToHost));
        lap(PH_REDUCE);

#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (size_t i = 0; i < n; i++) {
            if (P[i].status == dev::SOPT_OK)
                sopt_store(opts[at + i], P[i]);
            else
                sopt_redo_exact(opts[at + i], errors[at + i], raws[at + i], effort_, opt_.recover_roots);
        }
        for (size_t i = 0; i < n; i++)
            if (P[i].status != dev::SOPT_OK)
                stats.fallbacks.push_back({at + i, taken[i] ? SoptRedo::flagged : SoptRedo::untaken});
    }
    /* one phase over n items: relaunched until the queue is empty */
    template <int PH>
    void phase(const Ctx &c, unsigned n, const SoptGpuProgress &progress = {}, const char *label = nullptr)
    {
        if (n == 0)
            return;
        CUDA_CHECK(cudaMemset(next_, 0, sizeof(unsigned)));
        const uint64_t slice_ns = (uint64_t)(opt_.slice * 1e9);
        for (unsigned taken = 0; taken < n;) {
            stamp_kernel<<<1, 1>>>();
            phase_kernel<PH><<<workers_ / BLOCK, BLOCK>>>(c, n, next_, taken, scr_, slice_ns);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&taken, next_, sizeof(unsigned), cudaMemcpyDeviceToHost));
            launches_++;
            if (progress)
                progress(label, std::min(taken, n), n);
        }
    }
    /* the candidate slots of polynomials still OK whose candidates are in state want
     * (all candidates if want < 0) */
    void build_items(std::vector<unsigned> &items, const std::vector<Poly> &P,
                     const std::vector<int> *state, int want) const
    {
        items.clear();
        for (size_t p = 0; p < P.size(); p++) {
            if (P[p].status != dev::SOPT_OK)
                continue;
            for (int j = 0; j < P[p].ncand; j++) {
                const unsigned slot = (unsigned)(p * maxk_ + j);
                if (want < 0 || (*state)[slot] == want)
                    items.push_back(slot);
            }
        }
    }
    void upload_items(const std::vector<unsigned> &items)
    {
        if (!items.empty())
            CUDA_CHECK(cudaMemcpy(items_, items.data(), items.size() * sizeof(unsigned),
                                  cudaMemcpyHostToDevice));
    }

    unsigned effort_;
    SoptGpuOptions opt_;
    int maxk_ = 0, workers_ = 0, launches_ = 0;
    size_t batch_ = 0;
    double slots_gb_ = 0, phase_secs_[PH_COUNT] = {};
    size_t old_stack_ = 0;
    bool restore_stack_ = false;
    std::string name_;
    Poly *polys_ = nullptr;
    Cand *cands_ = nullptr;
    unsigned *items_ = nullptr, *next_ = nullptr;
    Scratch *scr_ = nullptr;
};

} // namespace

SoptGpuOpen SoptGpu::open(unsigned effort, size_t batch, const SoptGpuOptions &o)
{
    SoptGpuOpen r;
    if (effort > dev::SOPT_MAX_EFFORT) {
        r.why = "effort above the port's " + std::to_string((int)dev::SOPT_MAX_EFFORT);
        return r;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || o.dev < 0 || count <= o.dev) {
        cudaGetLastError();
        r.why = "no CUDA device " + std::to_string(o.dev);
        return r;
    }
    if (const cudaError_t e = cudaSetDevice(o.dev); e != cudaSuccess) {
        cudaGetLastError();
        r.why = std::string("cudaSetDevice: ") + cudaGetErrorString(e);
        return r;
    }
    /* the device's log must equal the host's bit for bit, or the norms (and the
     * results) would differ from the CPU's and CADO's */
    const auto inputs = matched_log::probe_inputs();
    const auto check = matched_log::identify_host(inputs);
    char line[256];
    snprintf(line, sizeof line, "# polyselect sopt: host log %s; %zu samples, mismatches FMA=%zu scalar=%zu\n",
             matched_log::name(check.mode), check.samples, check.fused_mismatches, check.unfused_mismatches);
    r.report += line;
    if (check.mode == matched_log::unsupported) {
        r.why = "unsupported host log or rounding environment";
        return r;
    }
    switch (matched_log::check_device(inputs, check, r.why)) {
    case matched_log::device_ok:
        break;
    case matched_log::device_mismatch:
        r.why = "the device log does not match the host's (" + r.why + ")";
        r.broken = true;
        return r;
    default:
        r.why = "device log check: " + r.why;
        return r;
    }
    snprintf(line, sizeof line, "# polyselect sopt: device log verified against host (%zu values)\n",
             check.samples);
    r.report += line;
    std::unique_ptr<Gpu> g(new Gpu(effort, o));
    if (!g->init(batch, r.why))
        return r;
    r.gpu = std::move(g);
    return r;
}

} // namespace ps

#include "driver/sopt_run.h"

#include <omp.h>

#include <condition_variable>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "sopt/sopt_batch.h"
#include "sopt/sopt_exact.h"
#include "sopt/sopt_output.h"

namespace ps {

namespace {

/* one batch on its way to the output */
struct Batch {
    unsigned long first = 0; /* input index of raws[0] */
    std::vector<PolyPair> raws, opts;
    std::vector<std::string> error;      /* per polynomial: why it failed, or empty */
    std::vector<SoptFallback> fallbacks; /* the ones redone on the exact path */
    bool bad_block = false;              /* a malformed block follows these */
    std::string read_error;
};

/* Formats and prints batches in input order, on its own thread if asked (then push
 * returns once the batch is queued, and one batch can wait while another prints). The
 * first error stops it: everything before the failing polynomial is printed, nothing
 * after it. */
class Printer {
  public:
    Printer(FILE *out, FILE *log, bool raw_stats, int threads, bool own_thread)
        : out_(out), log_(log), raw_stats_(raw_stats), threads_(threads)
    {
        if (own_thread)
            thread_ = std::thread([this] { loop(); });
    }
    ~Printer() { finish(); }
    /* false once printing has stopped on an error */
    bool push(Batch &&b)
    {
        if (!thread_.joinable()) {
            if (!status_)
                status_ = print(b);
            return !status_;
        }
        std::unique_lock<std::mutex> lock(m_);
        cv_.wait(lock, [&] { return status_ || !pending_; });
        if (status_)
            return false;
        queued_ = std::move(b);
        pending_ = true;
        cv_.notify_all();
        return true;
    }
    /* waits for everything pushed; 0 if all of it printed, else print()'s status */
    int finish()
    {
        if (thread_.joinable()) {
            {
                std::lock_guard<std::mutex> lock(m_);
                closed_ = true;
            }
            cv_.notify_all();
            thread_.join();
        }
        return status_;
    }

  private:
    void loop()
    {
        for (;;) {
            Batch b;
            {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [&] { return pending_ || closed_; });
                if (!pending_)
                    return;
                b = std::move(queued_);
                pending_ = false;
                cv_.notify_all();
            }
            if (const int st = print(b)) {
                std::lock_guard<std::mutex> lock(m_);
                status_ = st;
                cv_.notify_all();
                return;
            }
        }
    }
    /* 0 printed; 1 a polynomial failed or a bad block follows; 2 a write failed */
    int print(Batch &b) const
    {
        for (const SoptFallback &f : b.fallbacks)
            fprintf(log_, "# polyselect sopt: poly %lu redone on the exact path (%s)\n", b.first + f.index,
                    sopt_redo_reason(f.why));
        const size_t n = b.raws.size();
        std::vector<std::string> text(n);
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads_)
        for (size_t i = 0; i < n; i++) {
            if (!b.error[i].empty())
                continue;
            try {
                text[i] = format_sopt_pair(b.first + i, b.raws[i], b.opts[i], raw_stats_);
            } catch (const std::exception &e) {
                b.error[i] = e.what();
            }
        }
        for (size_t i = 0; i < n; i++) {
            if (!b.error[i].empty()) {
                fflush(out_);
                fprintf(log_, "polyselect sopt: polynomial %lu: %s\n", b.first + i, b.error[i].c_str());
                return 1;
            }
            if (fputs(text[i].c_str(), out_) == EOF) {
                fprintf(log_, "polyselect sopt: write error\n");
                return 2;
            }
        }
        if (fflush(out_)) {
            fprintf(log_, "polyselect sopt: write error\n");
            return 2;
        }
        if (b.bad_block) {
            fprintf(log_, "polyselect sopt: bad polynomial block after %lu polynomials: %s\n", b.first + n,
                    b.read_error.c_str());
            return 1;
        }
        return 0;
    }

    FILE *const out_, *const log_;
    const bool raw_stats_;
    const int threads_;
    std::mutex m_;
    std::condition_variable cv_;
    Batch queued_;
    bool pending_ = false, closed_ = false;
    int status_ = 0;
    std::thread thread_; /* last: started once everything above exists */
};

} // namespace

int sopt_run(const SoptRunOptions &o, std::istream &in, FILE *out, FILE *log)
{
    size_t batch = o.batch;
    std::unique_ptr<SoptGpu> device;
    if (!o.exact && !o.cpu) {
        SoptGpuOptions gpu = o.gpu;
        gpu.recover_roots = o.recover_roots;
        SoptGpuOpen opened = SoptGpu::open(o.effort, batch, gpu);
        fputs(opened.report.c_str(), log);
        if (opened.broken) {
            fprintf(log, "polyselect sopt: %s; a toolkit or driver problem (-cpu runs on the CPU)\n",
                    opened.why.c_str());
            return 2;
        }
        device = std::move(opened.gpu);
        if (device) {
            batch = device->batch();
            fprintf(log, "# polyselect sopt: %s\n", device->describe().c_str());
        } else if (o.require_gpu) {
            fprintf(log, "polyselect sopt: the GPU is unusable (%s)\n", opened.why.c_str());
            return 2;
        } else
            fprintf(log, "# polyselect sopt: GPU unusable (%s); using the CPU port\n", opened.why.c_str());
    }

    /* s23_sopt's first line names itself ("# s23_sopt: effort E, GPU, batches of N");
     * readers skip it, and the gates compare from the first pair */
    fprintf(o.header ? out : log, "# polyselect sopt: effort %u, %s, batches of %zu, using %s rotation candidates\n",
            o.effort,
            o.exact ? "exact host path" : device ? "GPU port with exact fallback" : "CPU port with exact fallback",
            batch, o.recover_roots ? "recovered" : "stock");
    fflush(o.header ? out : log);
    unsigned long total = 0;
    long candidates = 0, kept = 0;
    size_t redone = 0;
    std::string gpu_failure;
    /* the CPU paths keep every core busy themselves, so only the GPU path overlaps */
    Printer printer(out, log, o.raw_stats, o.threads, device != nullptr);
    for (bool more = true; more;) {
        Batch b;
        b.first = total;
        PolyPair p;
        int r = 1;
        while (b.raws.size() < batch && (r = read_poly_block(in, p, b.read_error, ReadMode::Cado)) > 0)
            b.raws.push_back(p);
        more = r > 0;
        b.bad_block = r < 0;
        if (!b.raws.empty()) {
            SoptBatchStats stats;
            if (o.exact) {
                b.opts = b.raws;
                b.error.assign(b.raws.size(), std::string());
#pragma omp parallel for schedule(dynamic, 1) num_threads(o.threads)
                for (size_t i = 0; i < b.raws.size(); i++) {
                    try {
                        size_optimization(b.opts[i].f, b.opts[i].g, b.raws[i].f, b.raws[i].g, o.effort,
                                          o.recover_roots);
                    } catch (const std::exception &e) {
                        b.error[i] = e.what();
                    }
                }
            } else if (device) {
                try {
                    SoptGpuProgress progress;
                    if (o.progress)
                        progress = [&](const char *phase, size_t done, size_t count) {
                            o.progress(total, phase, done, count);
                        };
                    device->run(b.raws, b.opts, b.error, o.threads, stats, progress);
                } catch (const std::exception &e) {
                    gpu_failure = e.what();
                    break;
                }
            } else {
                std::function<void(size_t)> progress;
                if (o.progress)
                    progress = [&](size_t done) { o.progress(total + done, nullptr, 0, 0); };
                sopt_batch_cpu(b.raws, b.opts, b.error, o.effort, o.threads, stats, o.recover_roots, progress);
            }
            candidates += stats.candidates;
            kept += stats.kept;
            redone += stats.fallbacks.size();
            b.fallbacks = std::move(stats.fallbacks);
        }
        total += b.raws.size();
        if (o.progress)
            o.progress(total, nullptr, 0, 0);
        if (!printer.push(std::move(b)))
            break;
    }
    const int printed = printer.finish();
    if (!gpu_failure.empty()) {
        fprintf(log, "polyselect sopt: GPU failure in the batch from polynomial %lu: %s\n", total,
                gpu_failure.c_str());
        return 2;
    }
    if (printed)
        return printed;
    if (o.exact)
        fprintf(log, "# polyselect sopt: %lu polynomials, effort %u, exact host path\n", total, o.effort);
    else
        fprintf(log,
                "# polyselect sopt: %lu polynomials, effort %u; %ld candidates (%.1f per poly), %ld kept"
                " after dedupe; %zu redone on the exact path\n",
                total, o.effort, candidates, (double)candidates / (total ? total : 1), kept, redone);
    if (device)
        fprintf(log, "# polyselect sopt: %s\n", device->phase_summary().c_str());
    return 0;
}

} // namespace ps

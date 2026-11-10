/* polyselect sopt: CADO-compatible size optimization of a polynomial file, printing
 * s23_sopt's (and CADO sopt's) format (src/sopt/sopt_output.h):
 *
 *   polyselect sopt [-sopteffort E] [-t THREADS] [-batch N] [-rawstats]
 *                   [-exact | -cpu | [-gpu] [-dev N] [-slice SECONDS] [-scratch FRACTION]]
 *                   (-inputpolys FILE | FILE)
 *
 * By default each batch runs the fixed-width port on the GPU (src/sopt/sopt_gpu.h, as
 * msieve-s s23_sopt). If the GPU is unavailable (no device, too little free VRAM) it
 * says so on stderr and uses the CPU port; if the device's log differs from the host's
 * it stops with exit status 2, since that needs fixing (-cpu still works). -cpu runs the
 * port on CPU threads (src/sopt/sopt_batch.h, as s23_sopt -cpu). Every polynomial the
 * port flags or can't take is redone on the exact host path (src/sopt/sopt_exact.h) and
 * reported on stderr; -exact uses the exact path for everything. All three print the
 * same results (tests/gate_sopt.sh).
 *
 * Input is read with CADO's reader semantics and processed in batches of N (default
 * 4096, fewer if the GPU's memory is short), printed in input order, so memory stays
 * bounded and a later failure keeps everything already written. On the GPU path the
 * stats and printing of one batch (most of the host's work) run on their own thread
 * and -t threads while the GPU optimizes the next. A malformed block, or a polynomial
 * the optimization can't take, stops the run after the polynomials before it, with an
 * error and exit status 1; a CUDA failure during a batch stops it after the batches
 * before it, with exit status 2. The first line names the implementation, as s23_sopt's
 * does; everything after it is byte-compatible. */
#include <omp.h>

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "driver/commands.h"
#include "sopt/sopt_batch.h"
#include "sopt/sopt_exact.h"
#include "sopt/sopt_gpu.h"
#include "sopt/sopt_output.h"

namespace ps {

namespace {

/* one batch on its way to stdout */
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
    Printer(bool raw_stats, int threads, bool own_thread) : raw_stats_(raw_stats), threads_(threads)
    {
        if (own_thread)
            thread_ = std::thread([this] { loop(); });
    }
    ~Printer() { finish(); }
    /* false once printing has stopped on an error */
    bool push(Batch &&b)
    {
        if (!thread_.joinable()) {
            failed_ = failed_ || !print(b);
            return !failed_;
        }
        std::unique_lock<std::mutex> lock(m_);
        cv_.wait(lock, [&] { return failed_ || !pending_; });
        if (failed_)
            return false;
        queued_ = std::move(b);
        pending_ = true;
        cv_.notify_all();
        return true;
    }
    /* waits for everything pushed; true if all of it printed */
    bool finish()
    {
        if (thread_.joinable()) {
            {
                std::lock_guard<std::mutex> lock(m_);
                closed_ = true;
            }
            cv_.notify_all();
            thread_.join();
        }
        return !failed_;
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
            if (!print(b)) {
                std::lock_guard<std::mutex> lock(m_);
                failed_ = true;
                cv_.notify_all();
                return;
            }
        }
    }
    bool print(Batch &b) const
    {
        for (const SoptFallback &f : b.fallbacks)
            fprintf(stderr, "# polyselect sopt: poly %lu redone on the exact path (%s)\n", b.first + f.index,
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
                fflush(stdout);
                fprintf(stderr, "polyselect sopt: polynomial %lu: %s\n", b.first + i, b.error[i].c_str());
                return false;
            }
            fputs(text[i].c_str(), stdout);
        }
        fflush(stdout);
        if (b.bad_block) {
            fprintf(stderr, "polyselect sopt: bad polynomial block after %lu polynomials: %s\n", b.first + n,
                    b.read_error.c_str());
            return false;
        }
        return true;
    }

    const bool raw_stats_;
    const int threads_;
    std::mutex m_;
    std::condition_variable cv_;
    Batch queued_;
    bool pending_ = false, closed_ = false, failed_ = false;
    std::thread thread_; /* last: started once everything above exists */
};

} // namespace

int cmd_sopt(int argc, char **argv)
{
    unsigned effort = 0;
    int threads = 8;
    size_t batch = 4096;
    bool raw_stats = false, exact = false, cpu = false;
    SoptGpuOptions gopt;
    const char *path = nullptr;
    for (int i = 1; i < argc; i++) {
        const bool has = i + 1 < argc;
        if (!strcmp(argv[i], "-sopteffort") && has)
            effort = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && has)
            threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-batch") && has)
            batch = (size_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "-rawstats"))
            raw_stats = true;
        else if (!strcmp(argv[i], "-exact"))
            exact = true;
        else if (!strcmp(argv[i], "-cpu"))
            cpu = true;
        else if (!strcmp(argv[i], "-gpu"))
            ; /* the default, accepted for scripts written before it was */
        else if (!strcmp(argv[i], "-dev") && has)
            gopt.dev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-slice") && has)
            gopt.slice = atof(argv[++i]);
        else if (!strcmp(argv[i], "-scratch") && has)
            gopt.scratch_frac = atof(argv[++i]);
        else if (!strcmp(argv[i], "-inputpolys") && has && !path)
            path = argv[++i];
        else if (argv[i][0] != '-' && !path)
            path = argv[i];
        else {
            fprintf(stderr,
                    "polyselect sopt: bad argument '%s'\n"
                    "usage: polyselect sopt [-sopteffort E] [-t THREADS] [-batch N] [-rawstats]"
                    "\n                       [-exact | -cpu | [-gpu] [-dev N] [-slice S] [-scratch F]] (-inputpolys FILE | FILE)\n",
                    argv[i]);
            return 2;
        }
    }
    if (threads < 1 || batch < 1 || effort > 1000 || (exact && cpu) || gopt.dev < 0 || gopt.slice <= 0 ||
        gopt.scratch_frac <= 0 || gopt.scratch_frac > 0.9) {
        fprintf(stderr, "polyselect sopt: need threads >= 1, batch >= 1, effort <= 1000, dev >= 0, slice > 0,"
                        " 0 < scratch <= 0.9, and not both -exact and -cpu\n");
        return 2;
    }
    std::unique_ptr<SoptGpu> device;
    if (!exact && !cpu) {
        SoptGpuOpen opened = SoptGpu::open(effort, batch, gopt);
        if (opened.broken) {
            fprintf(stderr, "polyselect sopt: %s; a toolkit or driver problem (-cpu runs on the CPU)\n",
                    opened.why.c_str());
            return 2;
        }
        device = std::move(opened.gpu);
        if (device) {
            batch = device->batch();
            fprintf(stderr, "# polyselect sopt: %s\n", device->describe().c_str());
        } else
            fprintf(stderr, "# polyselect sopt: GPU unusable (%s); using the CPU port\n", opened.why.c_str());
    }
    std::ifstream file;
    if (path) {
        file.open(path);
        if (!file) {
            perror(path);
            return 1;
        }
    }
    std::istream &in = path ? static_cast<std::istream &>(file) : std::cin;

    /* s23_sopt's first line names itself ("# s23_sopt: effort E, GPU, batches of N");
     * readers skip it, and the gates compare from the first pair */
    printf("# polyselect sopt: effort %u, %s, batches of %zu\n", effort,
           exact ? "exact host path" : device ? "GPU port with exact fallback" : "CPU port with exact fallback",
           batch);
    fflush(stdout);
    unsigned long total = 0;
    long candidates = 0, kept = 0;
    size_t redone = 0;
    std::string gpu_failure;
    /* the CPU paths keep every core busy themselves, so only the GPU path overlaps */
    Printer printer(raw_stats, threads, device != nullptr);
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
            if (exact) {
                b.opts = b.raws;
                b.error.assign(b.raws.size(), std::string());
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
                for (size_t i = 0; i < b.raws.size(); i++) {
                    try {
                        size_optimization(b.opts[i].f, b.opts[i].g, b.raws[i].f, b.raws[i].g, effort);
                    } catch (const std::exception &e) {
                        b.error[i] = e.what();
                    }
                }
            } else if (device) {
                try {
                    device->run(b.raws, b.opts, b.error, threads, stats);
                } catch (const std::exception &e) {
                    gpu_failure = e.what();
                    break;
                }
            } else {
                sopt_batch_cpu(b.raws, b.opts, b.error, effort, threads, stats);
            }
            candidates += stats.candidates;
            kept += stats.kept;
            redone += stats.fallbacks.size();
            b.fallbacks = std::move(stats.fallbacks);
        }
        total += b.raws.size();
        if (!printer.push(std::move(b)))
            break;
    }
    const bool printed = printer.finish();
    if (!gpu_failure.empty()) {
        fprintf(stderr, "polyselect sopt: GPU failure in the batch from polynomial %lu: %s\n", total,
                gpu_failure.c_str());
        return 2;
    }
    if (!printed)
        return 1;
    if (exact)
        fprintf(stderr, "# polyselect sopt: %lu polynomials, effort %u, exact host path\n", total, effort);
    else
        fprintf(stderr,
                "# polyselect sopt: %lu polynomials, effort %u; %ld candidates (%.1f per poly), %ld kept"
                " after dedupe; %zu redone on the exact path\n",
                total, effort, candidates, (double)candidates / (total ? total : 1), kept, redone);
    if (device)
        fprintf(stderr, "# polyselect sopt: %s\n", device->phase_summary().c_str());
    return 0;
}

} // namespace ps

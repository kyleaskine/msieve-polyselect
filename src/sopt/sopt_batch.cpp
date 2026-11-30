/* The CPU path of msieve-s stage23_gpu/tools/s23_sopt.cu: the five phases of
 * sopt/sopt.h back to back for one polynomial at a time (polynomials in parallel), so
 * its candidates stay in cache; the CADO fallback is the exact host path here. */
#include "sopt/sopt_batch.h"

#include <omp.h>

#include <cstdlib>
#include <memory>
#include <mutex>

#include "sopt/sopt_port_host.h"

namespace ps {

namespace {

/* Integer widths in 32-bit limbs. tests/test_sopt_caps.cpp compiles this file with
 * narrower ones (and smaller recursion caps) to force every kind of fallback. */
#ifndef PS_SOPT_LP
#define PS_SOPT_LP 16
#endif
#ifndef PS_SOPT_LL
#define PS_SOPT_LL 128
#endif
constexpr int LP = PS_SOPT_LP; /* polynomial coefficients: 512 bits */
constexpr int LL = PS_SOPT_LL; /* LLL and discriminant: 4096 bits */
constexpr int DEG = 5;
using Scratch = dev::SoptScratch<LP, LL, DEG>;
using Poly = dev::SoptPoly<LP, DEG>;
using Cand = dev::SoptCand<LP, DEG>;

struct FreeDeleter {
    void operator()(void *p) const { free(p); }
};

} // namespace

unsigned sopt_port_max_effort()
{
    return dev::SOPT_MAX_EFFORT;
}

void sopt_batch_cpu(const std::vector<PolyPair> &raws, std::vector<PolyPair> &opts,
                    std::vector<std::string> &errors, unsigned effort, int threads,
                    SoptBatchStats &stats, bool recover_roots, const std::function<void(size_t)> &progress)
{
    const size_t n = raws.size();
    opts = raws;
    errors.assign(n, std::string());
    std::vector<int> redo(n, -1); /* a SoptRedo, or -1 if the port result stands */
    const bool port_ok = effort <= sopt_port_max_effort();
    const int maxk = dev::sopt_max_cand((int)effort);
    long nc = 0, nk = 0;
    std::mutex progress_mutex;
    size_t processed = 0;
#pragma omp parallel num_threads(threads) reduction(+ : nc, nk)
    {
        /* per thread: about 220 KB of scratch and one polynomial's candidate slots */
        std::unique_ptr<Scratch, FreeDeleter> S((Scratch *)malloc(sizeof(Scratch)));
        std::vector<Cand> C(port_ok ? (size_t)maxk : 0);
        Poly P;
#pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < n; i++) {
            bool taken = port_ok && S && sopt_load(P, raws[i]);
            if (taken) {
                P.status = dev::SOPT_OK;
                dev::sopt_prepare<LP, LL, DEG>(P, C.data(), (int)effort, *S, recover_roots);
                if (P.status == dev::SOPT_OK) {
                    nc += P.ncand;
                    for (int j = 0; j < P.ncand; j++)
                        dev::sopt_lll<LP, LL, DEG>(P, C[j], *S);
                }
                dev::sopt_dedupe<LP, DEG>(P, C.data());
                if (P.status == dev::SOPT_OK)
                    for (int j = 0; j < P.ncand; j++)
                        if (C[j].state == dev::CAND_LLL) {
                            nk++;
                            dev::sopt_descent<LP, LL, DEG>(C[j], *S);
                        }
                dev::sopt_reduce<LP, DEG>(P, C.data());
            }
            if (taken && P.status == dev::SOPT_OK) {
                sopt_store(opts[i], P);
            } else {
                redo[i] = (int)(taken ? SoptRedo::flagged : SoptRedo::untaken);
                sopt_redo_exact(opts[i], errors[i], raws[i], effort, recover_roots);
            }
            if (progress) {
                std::lock_guard<std::mutex> lock(progress_mutex);
                ++processed;
                if (processed % 32 == 0 || processed == n)
                    progress(processed);
            }
        }
    }
    stats.candidates += nc;
    stats.kept += nk;
    for (size_t i = 0; i < n; i++)
        if (redo[i] >= 0)
            stats.fallbacks.push_back({i, (SoptRedo)redo[i]});
}

} // namespace ps

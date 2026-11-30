/* polyselect run's e0 stream (STANDALONE_PLAN.md, M6 work plan): size optimization at
 * effort 0 of stage 1's published hits, unit by unit, beside stage 1 or after it, under
 * canonical-v1.
 *
 * stream/e0.log holds, for each published unit in sequence order (driver/framelog.h's
 * frames):
 *   E  "E <idx> <a_d> <count> <first> recovered\n" then the sopt pairs (s23_sopt's
 *      format) of the unit's new polynomials, numbered from first. The marker
 *      prevents reusing results with unknown rotation mode across builds.
 *   F  "F <idx> <a_d> <count> <sha256 of the E payload>\n"
 * then fsync. A unit's polynomials are its hits.log records parsed as polyselect import
 * parses stage1/hits.ms (RawPolyReader), each kept if its CADO text isn't that of an
 * earlier one; so the E blocks joined are the import's e0.txt for that hits.ms, byte for
 * byte. Units commit in order, since each one's dedupe depends on all before it.
 *
 * Opening the log drops a torn tail. Its units must be a prefix of hits.log's published
 * ones with the same a_d, numbered in a chain from 0; anything else is corruption. The
 * dedupe set and the pool are rebuilt (from hits.log's first units, checking each unit's
 * count, and from the E blocks) only when there is work for them.
 *
 * The pool is the top `extract` by (exp_E as printed, raw CADO text): the pairs of each
 * committed block parsed back and checked as index_e0 parses import/e0.txt, so the rank
 * step's pipeline/top_input.ms is the one select_inputs makes from a canonical-v1 import
 * of the same hits.
 *
 * Crash points (POLYSELECT_CRASH_AT=e0:<point>, at the n-th unit this process commits if
 * POLYSELECT_CRASH_UNIT=n, else the first): torn (half the E frame written), before-done
 * (the E frame written, not the F), before-fsync, after-done. The rank step's are
 * RunDir's (rank:<point>). Host code; sopt runs on the GPU (sopt/sopt_gpu.h) or the CPU
 * port. */
#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "core/mpz.h"
#include "core/sha256.h"
#include "driver/framelog.h"
#include "driver/rundir.h"
#include "driver/pyformats.h"
#include "stage1/hitlog.h"

namespace ps {

class SoptGpu;

struct StreamOptions {
    bool cpu = false;          /* the CPU port instead of the GPU */
    int dev = 0;
    int threads = 2;           /* host threads (the CPU port, exact fallbacks, formatting) */
    double slice = 0.25;       /* seconds per sopt launch, so stage 1's kernels get the GPU often */
    size_t batch = 2048;       /* polynomials per GPU batch at most (keeps sopt's slots small) */
    double scratch_frac = 0.25; /* of the free VRAM for sopt's scratch (stage 1 keeps room to grow) */
    size_t take = 200000;      /* new polynomials taken from hits.log per round at most */
};

class E0Stream {
  public:
    /* opens and checks stream/e0.log against hits (see above); ads is the run's a_d
       sequence. RunError for corruption or a log from another run. */
    E0Stream(RunDir &run, const Mpz &n, const s1::HitLog &hits, const std::vector<std::string> &ads, long long extract,
             const StreamOptions &o);
    /* stops the consumer if it runs (uncommitted work is redone on the next run) */
    ~E0Stream();
    E0Stream(const E0Stream &) = delete;
    E0Stream &operator=(const E0Stream &) = delete;

    /* the consumer thread: it commits units as publish() makes them available. On the
       GPU path its sopt session opens here, before stage 1's kernels run (setting sopt's
       stack limit while they ran would wait for them), if any unit is left. */
    void start();
    /* on stage 1's thread, after each commit: the published units so far. Rethrows the
       consumer's failure. A failure also sets g_stage1_hard_stop, so stage 1 stops at
       its next batch instead of finishing its coefficient. */
    void publish(const s1::HitLog &hits);
    /* no more units will come; waits until every unit published so far is committed, or
       until Ctrl-C (g_stage1_interrupts) stops the consumer after its current round.
       Rethrows the consumer's failure. True if everything published was committed.
       Pass false if stage 1 was interrupted and the published hit total is provisional. */
    bool finish(bool input_complete = true);

    /* units committed */
    uint64_t units() const;

    /* the rank step: pipeline/top_input.ms (the pool's polynomials, best first) and
       stream/e0.json, committed as checkpoint "rank"; needs every published unit
       committed */
    void rank(const s1::HitLog &hits);

  private:
    struct Unit {
        uint64_t idx = 0, count = 0, first = 0, payload_at = 0, payload_len = 0;
        std::string ad, digest;
    };
    void rebuild(); /* the dedupe set and the pool, once, from the published units */
    void loop();
    bool round(); /* one round of work; false when there is none */
    bool stopping() const; /* the destructor or a second Ctrl-C asks the consumer to stop */
    void open_gpu();
    /* Caller holds m_. The numbers describe optimized work, including a live batch. */
    void report_progress(uint64_t records, uint64_t uniques, bool force = false);
    /* the unit's polynomials new to the run, as CADO texts (the dedupe set updated) */
    std::vector<std::string> new_polys(const s1::LogUnit &u, uint64_t &records);
    /* a block's payload (its "E" line, then its pairs) */
    void add_to_pool(const std::string &payload, uint64_t first, uint64_t count, const std::string &where);
    std::string chain_digest() const;

    RunDir &run_;
    const Mpz n_;
    const s1::HitLog &hits_;
    const std::vector<std::string> &ads_;
    const long long extract_;
    const StreamOptions o_;
    std::unique_ptr<FramedLog> log_;
    std::vector<Unit> units_;
    uint64_t uniques_ = 0, records_ = 0;
    bool rebuilt_ = false;
    std::unordered_set<std::array<unsigned char, 32>, DigestHash> seen_; /* each unique text's SHA-256 */
    std::set<E0Key> pool_;
    unsigned written_ = 0;        /* units this process committed (crash points) */
    FILE *slog_ = nullptr;        /* logs/stream.log */
    std::unique_ptr<SoptGpu> gpu_; /* the consumer's sopt session, opened on first use */

    /* shared with the producer */
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::vector<s1::LogUnit> published_;
    uint64_t published_records_ = 0, reported_records_ = 0, reported_uniques_ = 0;
    bool final_ = false, input_complete_ = false, quit_ = false;
    std::exception_ptr failure_;
    std::thread thread_;
};

} // namespace ps

/* polyselect stage1's work (src/driver/stage1_cmd.cpp) as a library, for the command and
 * for polyselect run: the settings, the units, the hit log, and the export. Host code;
 * the GPU is reached through stage1/stage1_gpu.h. */
#pragma once

#include <signal.h>

#include <atomic>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/mpz.h"
#include "driver/rundir.h"
#include "stage1/hitlog.h"
#include "stage1/search.h"

namespace ps {

struct Stage1Args {
    std::string n, min_coeff, max_coeff, coeff_list, stage1_norm;
    long long num_polys = -1;
    long long coeff_mult = -1, qmin = -1, qmax = -1, aprog = -1;
    /* --q-slices: sub-coefficient work units (STANDALONE_PLAN.md, M8 Piece 1). Each
       coefficient's effective special-q window is cut into this many equal-width slices,
       and each slice is a unit of its own in hits.log, so stage 1 can stop partway through
       a coefficient. -1 means not given and resolves to 1, which is the old behaviour
       exactly: one unit per coefficient, and the key stays out of settings.json so
       pre-existing runs resume byte-identically. Needs an explicit --aprog above 1:
       see s1::q_slice. */
    long long q_slices = -1;
    int offset_alpha_percent = -1; /* --offset-alpha, single-offset experiment */
    double p_scale = 0;            /* --p-scale X in (1, 1000]; 0 -> compiled default */
    long long p_max_mult = -1;     /* --p-max-mult M in [1, 1024]; -1 -> compiled default */
    long long checkpoint_batches = 4096; /* 0 disables writes, existing work can still resume */
    int dev = 0;
    unsigned lanes = 0;  /* batches in flight (STANDALONE_PLAN.md, M7); 0: the GPU's default
                            (Stage1GpuOptions::lanes), one for the CPU reference */
    int gpu_wait = -1;   /* --gpu-wait: 1 poll, 0 block, -1 the default (Stage1GpuOptions) */
    bool cpu = false, test_caps = false;
    /* --packed-filter: the bucket scatter and per-bucket hash instead of the cooperative
       Bloom (src/stage1/filter_bloom.cu). Both find the same collisions -- the emit checks
       every pair by exact key -- so this changes speed and which capacity paths exist, not
       results. It is how gate-stage1 exercises the packed engine's bucket and hash-budget
       replays, which the Bloom has no counterpart for. */
    bool packed_filter = false;
    bool no_q_bound = false; /* --no-q-bound: --qmax is absolute (SearchOptions::q_bound) */
    int test_reverse = 0;
    void require_explicit_qmax() const;
};

/* One stage 1 option at argv[i] (not --run-dir, --policy or --allow-other-build): 1 if it
 * was one (i then at its value), 0 if not, -1 if its value is bad (said on stderr as
 * `cmd`). cpu_flag is the option that selects the exact host reference. */
int parse_stage1_arg(int argc, char **argv, int &i, Stage1Args &a, const char *cmd, const char *cpu_flag);
/* the usage lines for those options (without the CPU flag) */
extern const char *const kStage1Usage;
inline constexpr long long kStage1QLimit = 1LL << 62;

/* Resolve a positional run's stage 1 settings. On resume only explicitly supplied
 * arguments must match. The saved coefficient list and batch sizes are authoritative. */
Json number_stage1_settings(Stage1Args args, const Json *saved);

/* Ctrl-C, while a Stage1Interrupts is in scope: the first finishes the coefficient in
 * progress, the second stops at the next batch and saves it if writes are enabled.
 * polyselect run's e0 stream reads them too, and sets the hard stop itself when it
 * fails, so stage 1 doesn't carry on. */
extern std::atomic<int> g_stage1_interrupts;
extern std::atomic<bool> g_stage1_hard_stop;

/* For its scope, SIGINT counts in g_stage1_interrupts; the second also sets
 * g_stage1_hard_stop, and a later one ends the process as usual. The handler before is
 * put back at the end. Stage1Job::run holds one; polyselect run holds one over stage 1,
 * the e0 and the rank step. */
class Stage1Interrupts {
  public:
    Stage1Interrupts();
    ~Stage1Interrupts();
    Stage1Interrupts(const Stage1Interrupts &) = delete;
    Stage1Interrupts &operator=(const Stage1Interrupts &) = delete;

  private:
    struct sigaction old_;
};

class Stage1Job {
  public:
    /* Stage 1's settings: stage1/settings.json's, checked against the arguments given,
     * or for a new run made from them (refusing an empty a_d sequence, and a q window
     * that misses every unit's special-q range). Nothing is written until open().
     * RunError for bad settings. */
    Stage1Job(RunDir &run, Stage1Args a, const Json *resolved = nullptr);
    Stage1Job(const Stage1Job &) = delete;
    Stage1Job &operator=(const Stage1Job &) = delete;

    /* A new run's stage1/settings.json written; logs/stage1.log and stage1/hits.log
     * opened (a torn tail dropped, the units checked against the sequence). RunError for
     * a log from another sequence. hits(), run() and export_results() need it. */
    void open();

    const Mpz &n() const { return n_; }
    const std::vector<std::string> &ads() const { return ads_; }
    const s1::HitLog &hits() const { return *hits_; }

    /* Runs the units still to do, in sequence order (one coefficient at a time, its
     * batches on Stage1Args::lanes lanes; the GPU is opened only if a unit is left, and
     * released before this returns). After each unit commits
     * and the target count's stop is decided, on_publish (if given) runs on this thread.
     * 0 when the sequence is done or stopped; 3 if Ctrl-C interrupted it, or if
     * g_stage1_hard_stop was set without one (a caller stopping it, which says why).
     * Throws RunError for a problem with the run, std::runtime_error for the GPU or I/O. */
    int run(const std::function<void(const s1::HitLog &)> &on_publish = nullptr);

    /* stage1/hits.ms (every published hit, msieve's .ms format) and summary.json, kept
     * if an earlier export has the same published units; returns the polynomials */
    uint64_t export_results();

  private:
    void check_window_reaches() const; /* RunError if the window misses every unit */

    RunDir &run_;
    Stage1Args a_;
    Mpz n_;
    double norm_ = 0;
    std::vector<std::string> ads_; /* one per unit: each a_d repeated slices_ times */
    uint32_t slices_ = 1;          /* --q-slices: sub-coefficient units per coefficient */
    std::string new_settings_; /* a new run's settings.json, written by open() */
    std::string checkpoint_identity_; /* stage 1 settings and the current build */
    uint64_t target_ = 0;
    s1::SearchOptions so_;
    std::unique_ptr<FILE, int (*)(FILE *)> log_{nullptr, fclose};
    std::unique_ptr<s1::HitLog> hits_;
};

} // namespace ps

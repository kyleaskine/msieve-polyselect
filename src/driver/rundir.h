/* A run directory and its step checkpoints (STANDALONE_PLAN.md, "Run directory and crash
 * recovery"), as the reference driver keeps them (msieve-s scripts/gpu_pipeline.py,
 * Run.prepare_step/record_step):
 *
 *   - One process at a time: <dir>/.lock is held with flock for the RunDir's life.
 *   - A step writes each output under its temporary name, partial(rel), then commits:
 *     every output is synced and renamed to its own name in order, the directory synced,
 *     and checkpoints/<step>.json written the same way. The record holds the step's
 *     signature (its parameters and the digests of its inputs) and each output's sha256.
 *   - A step is done if its record exists, its signature equals the one the step would
 *     write now, and every output has its recorded digest. Otherwise the record is
 *     removed and the step runs again, overwriting what it finds.
 *
 * So a crash at any point leaves either a complete step or one that reruns from its
 * inputs, and every step is deterministic, so a resumed run writes the same bytes.
 *
 * Crash tests: POLYSELECT_CRASH_AT=<step>:<point> kills the process with SIGKILL at that
 * point of that step's commit, where point is
 *   before-rename      outputs written and synced under their temporary names
 *   mid-rename         the first of several outputs renamed (steps with two or more)
 *   before-checkpoint  every output renamed, the record not written
 *   after-checkpoint   the record written
 * POLYSELECT_INTERRUPT_AT=<step>:<point> raises SIGINT there instead, as one Ctrl-C.
 * Host only. */
#pragma once

#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "driver/json.h"

namespace ps {

class RunProgress;

/* a problem with the run itself (bad settings, changed inputs, a held lock): the
 * command reports it and exits 1 */
struct RunError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class RunDir {
  public:
    enum class Lock { Acquire, Defer };
    /* opens the directory (creating it) and takes its lock; throws RunError if another
       process holds it. Defer permits inspecting settings without filesystem writes. */
    explicit RunDir(const std::string &dir, RunProgress *progress = nullptr, FILE *messages = stdout,
                    Lock lock = Lock::Acquire);
    void lock();
    bool locked() const { return lock_fd_ >= 0; }
    ~RunDir();
    RunDir(const RunDir &) = delete;
    RunDir &operator=(const RunDir &) = delete;

    const std::string &dir() const { return dir_; }
    std::string path(const std::string &rel) const { return dir_ + "/" + rel; }
    /* where a step writes rel before its commit */
    static std::string partial(const std::string &rel) { return rel + ".partial"; }

    /* see above; prints "reusing <step>" or "rebuilding <step>" to `out` when a record
       exists. Thread-safe. */
    bool done(const std::string &step, const Json &signature, const std::vector<std::string> &outputs,
              FILE *out = nullptr);
    /* commits a step whose outputs are at partial(rel); throws std::runtime_error on an
       I/O error. Thread-safe for different steps. */
    void commit(const std::string &step, const Json &signature, const std::vector<std::string> &outputs,
                double seconds);
    /* the record's output digests of a done step (for the signatures of later steps) */
    std::string output_digest(const std::string &step, const std::string &rel) const;

    /* rel written atomically (temporary file, sync, rename, directory sync) */
    void write_atomic(const std::string &rel, const std::string &content);
    /* a step's output rel written under partial(rel), for commit() to sync and rename */
    void write_partial(const std::string &rel, const std::string &content);
    /* status.json: {"stage": ..., "updated": <unix time>, ...extra}; thread-safe */
    void status(const std::string &stage, const Json &extra = Json::object());
    RunProgress *progress() const { return progress_; }
    FILE *messages() const { return messages_; }
    void say(const char *format, ...) __attribute__((format(printf, 2, 3)));
    /* logs/<step>.log, truncated; throws std::runtime_error */
    FILE *open_log(const std::string &step);
    /* creates the directory rel (and its parents) */
    void make_dirs(const std::string &rel);

  private:
    std::string dir_;
    RunProgress *const progress_;
    FILE *const messages_;
    int lock_fd_ = -1;
    std::mutex status_mutex_;
};

/* the ordering policies (STANDALONE_PLAN.md, "Ordering policies"): legacy-v1 reproduces
 * the reference; canonical-v1 breaks the e0 ranking's ties by the raw polynomial's text
 * instead of input order, so its results depend only on the set of polynomials */
extern const char *const kLegacyV1;
extern const char *const kCanonicalV1;
void require_run_policy(const std::string &saved, const std::string &requested);

/* the run's config.json: the ordering policy and the build that made the run, written
 * by its first command; returns the policy every command of the run uses. `requested`
 * is the policy asked for: "" takes the run's own, or legacy-v1 for a new run. An
 * unknown policy, or one other than the run's, is refused (RunError), and so is another
 * build unless allow_other_build. Then that build is added to config.json's
 * "continued_by" list (once) and the mix is said on stderr, so the run directory keeps
 * the record. With a deferred lock the configuration is only checked.
 * An import can request stock sopt when creating the run or following
 * standalone stage 1 before size optimization. Later commands inherit the choice. */
std::string check_run_config(RunDir &run, const std::string &requested, const std::string &build,
                             bool allow_other_build, bool stock_sopt = false);
bool run_uses_stock_sopt(const RunDir &run);

/* POLYSELECT_CRASH_AT's and POLYSELECT_INTERRUPT_AT's test hook (see above) */
void crash_point(const std::string &step, const char *point);

/* seconds on the wall clock since `start` (std::chrono::steady_clock runs fast under
 * WSL2, so step times use the system clock) */
double wall_seconds_since(double start);
double wall_now();

/* fsync of a written file or directory; throws std::runtime_error */
void sync_path(const std::string &path, bool directory);

} // namespace ps

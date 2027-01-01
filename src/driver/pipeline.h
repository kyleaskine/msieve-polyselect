/* The ropt pipeline (src/driver/pipeline_cmd.cpp) as a library, for polyselect ropt and
 * polyselect run: its search settings (saved in settings.json, fixed by the first run),
 * where and how fast it runs, and the pipeline itself from its input to best.poly.
 * Host code. */
#pragma once

#include <set>
#include <string>
#include <vector>

#include "driver/rundir.h"
#include "score/msieve_poly.h"

namespace ps {

/* the search settings, with the reference's defaults */
struct PipelineSettings {
    std::string params, lattice, qband;
    long long extract = 1000, resopt_effort = 50, seeds = 300, depth_seeds = 16, murphy_seeds = 4, rerank = 4096,
              keep = 200, score_top = 32, finalists = 32, maxlines = 1000, umax = 20000;
    /* The Murphy phase's own cell count, which replaces `rerank` in that phase alone: it
       refines the best max(keep, murphy_rerank) cells of the pool it replays. 0 (the
       reference's behaviour) means follow `rerank`, and then it is left out of
       settings.json, so a run that does not set it keeps the signature it had before this
       setting existed. measurements/20261223_small_n_floor: at the 30,000-hit tier the
       best candidate was in the first 16 cells of every pool measured, so 4096 of them
       cost 25.7-27.5 s a family for nothing. */
    long long murphy_rerank = 0;
    /* Dynamic breadth-to-leader gap cutoff for depth (0 disables it, keeping settings.json
       unchanged for older runs). When in (0, 1), depth considers up to `depth_seeds`
       families in deterministic waves of two (independent of --workers 1 vs 2), stopping
       once the next family's best breadth score falls below (1 - depth_gap) * live_best,
       where live_best starts at the breadth leader and updates after each wave. */
    double depth_gap = 0;
    double budget = 3, maxcells = 2e11, depth_maxcells = 6e12;
};

/* where and how fast (may change between resumes) */
struct PipelineExec {
    std::string run_dir;
    int workers = 2, ropt_threads = 2, sopt_threads = 8, score_threads = 8, dev = 0, launch = 30;
    double slice = 10;
    bool cpu = false, murphy_check = false, allow_other_build = false;
};

/* One search or execution option at argv[i] ("--extract 500", "--workers 2", ...; not
 * --run-dir): 1 if it was one (i then at its value), 0 if not, -1 if its value is bad
 * (said on stderr as `cmd`). `given` collects the search settings given. */
int parse_pipeline_arg(int argc, char **argv, int &i, PipelineSettings &s, PipelineExec &x,
                       std::set<std::string> &given, const char *cmd);
/* the usage lines for those options */
extern const char *const kPipelineUsage;

/* a continuation inherits the run's settings.json; the ones in `given` must agree (the
 * pipeline_settings step refuses them otherwise) */
void inherit_pipeline_settings(RunDir &run, PipelineSettings &s, const std::set<std::string> &given);
/* A search tier can supply any of the numeric funnel settings, using their saved names. */
void inherit_pipeline_settings(const Json &saved, PipelineSettings &s, const std::set<std::string> &given,
                              bool numeric_defaults = false);
Json pipeline_settings_json(PipelineSettings s, const std::string &policy);
bool parse_lattice(const std::string &text, int &log_i, long &j);
bool parse_qband(const std::string &text, double &qmin);
/* With overrides, report the first error only if its fields all came from the defaults. */
std::string check_funnel_settings(const PipelineSettings &s, const std::set<std::string> &overrides = {});
/* the reference parser's checks: empty if the settings are usable, else why not */
std::string check_pipeline_settings(const PipelineSettings &s, const PipelineExec &x);
/* settings.json committed (pipeline_settings); RunError if the run has others */
void pipeline_settings_step(RunDir &run, const PipelineSettings &s, const std::string &policy);
void check_pipeline_signature(const RunDir &run, const Json &signature);

/* where the pipeline's input comes from:
 *   Import  polyselect import's ranking (checkpoints raw, sopt_e0, index_e0), from
 *           which select_inputs takes the best --extract
 *   Stream  polyselect run's e0 stream, whose rank step (src/driver/stream_e0.h) already
 *           wrote pipeline/top_input.ms and stream/e0.json; the caller has run
 *           pipeline_settings_step */
enum class PipelineInput { Import, Stream };

/* the pipeline to best.poly (each step checkpointed; see pipeline_cmd.cpp). Throws
 * RunError for a problem with the run, std::runtime_error for the GPU or I/O. */
void run_pipeline(RunDir &run, const PipelineSettings &s, const PipelineExec &x, const std::string &policy,
                  PipelineInput input);

/* best.poly's opening comment, in msieve's style. The first line has the size (C<digits of
 * n>) and the winner's scores under the run's ranking: the lattice band model's window
 * score and MurphyE under the job's bounds, or MurphyE alone without --lattice. The second
 * line is msieve's "# norm .. alpha .. e .. rroots .." from msieve SVN 839's analysis at
 * its best skew (src/score/msieve_poly.h, a, from tracker_analysis): the aliquot tracker's
 * skewopt, with e to its nine digits. The file's skew: line stays the pipeline's. */
std::string best_poly_comment(const Json &winner, const std::string &params, const std::string &lattice,
                              const std::string &qband, const msieve839::Analysis &a);
/* report.txt's realizable-skew line for a final pool ranked best first (empty without a
 * usable lattice and qband); see skew_note.cpp. No trailing newline: the caller adds one,
 * so a new branch cannot silently run the line into the next. Advisory: changes no ranking. */
std::string realizable_skew_note(const std::vector<Json> &validated, const std::string &lattice,
                                 const std::string &qband);
/* that analysis of the winner's polynomial: msieve839::best_skew */
msieve839::Analysis tracker_analysis(const Json &winner);

} // namespace ps

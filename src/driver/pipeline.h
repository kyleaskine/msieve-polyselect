/* The ropt pipeline (src/driver/pipeline_cmd.cpp) as a library, for polyselect ropt and
 * polyselect run: its search settings (saved in settings.json, fixed by the first run),
 * where and how fast it runs, and the pipeline itself from its input to best.poly.
 * Host code. */
#pragma once

#include <set>
#include <string>
#include <vector>

#include "driver/rundir.h"

namespace ps {

/* the search settings, with the reference's defaults */
struct PipelineSettings {
    std::string params, lattice, qband;
    long long extract = 1000, resopt_effort = 50, seeds = 300, depth_seeds = 16, murphy_seeds = 4, rerank = 4096,
              keep = 200, score_top = 32, finalists = 32, maxlines = 1000, umax = 20000;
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
/* the reference parser's checks: empty if the settings are usable, else why not */
std::string check_pipeline_settings(const PipelineSettings &s, const PipelineExec &x);
/* settings.json committed (pipeline_settings); RunError if the run has others */
void pipeline_settings_step(RunDir &run, const PipelineSettings &s, const std::string &policy);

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

} // namespace ps

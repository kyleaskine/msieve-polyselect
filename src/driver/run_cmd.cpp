/* polyselect N and polyselect run: N to best.poly in one run directory, under the
 * canonical-v1 ordering policy (STANDALONE_PLAN.md, M6):
 *
 *   polyselect run --run-dir DIR --n N --params job:LPBR,LPBA,I,QMIN [stage 1 settings]
 *                  [search settings] [--stream | --stream-cpu | --no-stream]
 *                  [--stream-threads N] [--stream-slice S]
 *                  [--workers N] [--ropt-threads N] [--sopt-threads N] [--score-threads N]
 *                  [--dev N] [--launch L] [--slice S] [--cpu] [--murphy-check]
 *                  [--allow-other-build]
 *
 * Stage 1 settings are polyselect stage1's (stage1/settings.json), search settings
 * polyselect ropt's (settings.json); the first run fixes both, a resume takes them from
 * there and refuses different ones. Steps:
 *   stage 1    the a_d units into stage1/hits.log (src/driver/stage1_run.h), then
 *              stage1/hits.ms and stage1/summary.json
 *   e0         each published unit deduplicated and size-optimized at effort 0 into
 *              stream/e0.log (src/driver/stream_e0.h). By default after stage 1, with
 *              the GPU to itself and --sopt-threads host threads, as polyselect import
 *              does it; streaming didn't make a run faster (measurements/20261114_run/).
 *              --stream runs it on its own thread while stage 1 runs, sopt on the GPU
 *              beside stage 1 (a quarter of the free VRAM for its scratch, short
 *              launches), and --stream-cpu so with sopt on the CPU port; both in
 *              --stream-threads host threads (default 2). The last of --stream,
 *              --stream-cpu and --no-stream counts. The results are the same each way.
 *   rank       the best --extract by exp_E, ties by the raw polynomial's text:
 *              pipeline/top_input.ms, stream/e0.json
 *   resopt .. export   polyselect ropt's pipeline (src/driver/pipeline.h)
 * Each is resumable: rerun the same command (or just --run-dir) after a crash or Ctrl-C.
 * --cpu runs everything on the CPU, stage 1 on its exact host reference (for tests;
 * slow). Ctrl-C during stage 1, the e0 or rank: once, finish the coefficient and the e0
 * round in progress, then stop; twice, stop stage 1 at a batch boundary and save the
 * checked prefix if checkpoint writes are enabled. (In root optimization it ends
 * the process, as in polyselect ropt; a rerun resumes from the last step.) Exit status 0
 * with best.poly written, 3 interrupted, 1 a problem with the run, 2 the GPU or I/O. */
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <set>
#include <string>

#include "core/diagnostic.h"
#include "core/sha256.h"
#include "driver/build_info.h"
#include "driver/commands.h"
#include "driver/progress.h"
#include "driver/pipeline.h"
#include "driver/rundir.h"
#include "driver/run_defaults.h"
#include "driver/stage1_run.h"
#include "driver/stream_e0.h"

namespace ps {

namespace {

void usage(FILE *f, bool numbered)
{
    if (f == stderr && !can_write_diagnostic())
        return;
    if (numbered)
        fputs("usage: polyselect N [--defaults FILE] [--show-settings] [--run-dir DIR] [options]\n"
              "Read polyselect-defaults.json beside the binary for a new run. Repeat N to resume.\n"
              "--show-settings prints the effective settings without starting a run.\n"
              "On success stdout contains results/best.poly. Run messages go to stderr.\n", f);
    else
        fputs("usage: polyselect run --run-dir DIR --n N --params job:LPBR,LPBA,I,QMIN [options]\n", f);
    fprintf(f, "stage 1:\n%s"
            "e0 (after stage 1 by default):\n  [--stream | --stream-cpu | --no-stream] [--stream-threads N] [--stream-slice S]\n"
            "search and execution:\n%s"
            "Progress is written to stderr. Stage 1 estimates time for the current coefficient.\n",
            kStage1Usage, kPipelineUsage);
}

int run_command(int argc, char **argv, bool numbered)
{
    const char *cmd = numbered ? "polyselect" : "polyselect run";
    Stage1Args a;
    PipelineSettings s;
    PipelineExec x;
    StreamOptions so;
    bool stream = false, stream_cpu = false, threads_given = false;
    bool show_settings = false;
    std::string defaults;
    if (numbered) {
        const std::string input = argv[0];
        const size_t first = input.find_first_not_of('0');
        if (first == std::string::npos) {
            diagnostic("polyselect: N must be positive\n");
            return 2;
        }
        a.n = input.substr(first);
        x.run_dir = "runs/c" + std::to_string(a.n.size()) + "-" + sha256_hex(a.n).substr(0, 16);
    }
    long long take = (long long)so.take;
    std::set<std::string> given;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        const bool has = i + 1 < argc;
        if (arg == "-h" || arg == "--help") {
            usage(stdout, numbered);
            return 0;
        }
        if (numbered && arg == "--defaults" && has) {
            defaults = argv[++i];
            continue;
        }
        if (numbered && arg == "--show-settings") {
            show_settings = true;
            continue;
        }
        if (numbered && arg == "--n") {
            diagnostic("polyselect: N was already supplied as the first argument\n");
            return 2;
        }
        if (arg == "--run-dir" && has) {
            x.run_dir = argv[++i];
            continue;
        }
        if (arg == "--dev" && has) { /* one device for everything */
            a.dev = x.dev = so.dev = atoi(argv[++i]);
            continue;
        }
        if (arg == "--stream" || arg == "--stream-cpu" || arg == "--no-stream") {
            stream = arg != "--no-stream";
            stream_cpu = arg == "--stream-cpu";
            continue;
        }
        if (arg == "--stream-threads" && has) {
            so.threads = atoi(argv[++i]);
            threads_given = true;
            continue;
        }
        if (arg == "--stream-slice" && has) {
            so.slice = atof(argv[++i]);
            continue;
        }
        if (arg == "--stream-take" && has) { /* new polynomials per round at most (tests) */
            take = atoll(argv[++i]);
            continue;
        }
        int r = parse_stage1_arg(argc, argv, i, a, cmd, nullptr);
        if (r == 0)
            r = parse_pipeline_arg(argc, argv, i, s, x, given, cmd);
        if (r == 1)
            continue;
        if (r == 0) {
            diagnostic("%s: bad argument '%s'\n", cmd, argv[i]);
            usage(stderr, numbered);
        }
        return 2;
    }
    if (x.run_dir.empty() || so.threads < 1 || !(so.slice > 0) || take < 1) {
        diagnostic("%s: need --run-dir, --stream-threads >= 1, --stream-slice > 0, --stream-take >= 1\n", cmd);
        usage(stderr, numbered);
        return 2;
    }
    so.take = (size_t)take;
    a.cpu = x.cpu;
    so.cpu = x.cpu || stream_cpu;
    if (!stream) { /* the GPU and the host are the e0's alone: the import's sopt_e0 sizes
                      (--sopt-threads and --slice are checked with the search settings) */
        so.batch = 4096;
        so.scratch_frac = 0.5;
        so.slice = x.slice;
        if (!threads_given)
            so.threads = x.sopt_threads;
    }

    try {
        RunProgress progress;
        const bool inspect = numbered && (show_settings ||
            !std::filesystem::exists(std::filesystem::path(x.run_dir) / ".lock"));
        RunDir run(x.run_dir, &progress, numbered ? stderr : stdout,
                   inspect ? RunDir::Lock::Defer : RunDir::Lock::Acquire);
        try {
            const PipelineSettings requested = s;
            Json selection;
            std::optional<Stage1Job> prepared;
            bool saved_selection;
            for (;;) {
                if (std::filesystem::exists(run.path("config.json")) && run_uses_stock_sopt(run)) {
                    diagnostic("%s: this directory uses stock sopt for import and ropt; use a new run directory\n", cmd);
                    return 1;
                }
                saved_selection = std::filesystem::exists(run.path("selection.json"));
                s = requested;
                if (numbered || saved_selection) {
                    selection = number_run_settings(x.run_dir, defaults, a, s, x, given);
                } else {
                    inherit_pipeline_settings(run, s, given);
                    const std::string bad = check_pipeline_settings(s, x);
                    if (!bad.empty())
                        throw std::invalid_argument(bad);
                }
                prepared.emplace(run, a, selection.is_null() ? nullptr : &selection.at("stage1"));
                if (show_settings) {
                    check_run_config(run, kCanonicalV1, source_hash(), x.allow_other_build);
                    check_pipeline_signature(run, selection.at("pipeline"));
                    print_number_settings(stdout, x.run_dir, selection);
                    if (fflush(stdout) != 0 || ferror(stdout))
                        throw std::runtime_error("writing the settings preview to stdout failed");
                    return 0;
                }
                if (run.locked())
                    break;
                // If another writer initialized the directory during validation, resolve its saved settings again.
                run.lock();
                if (!std::filesystem::exists(run.path("config.json")))
                    break;
            }
            if (numbered && can_write_stderr())
                print_number_settings(stderr, x.run_dir, selection);
            const double start = wall_now();
            const std::string policy = check_run_config(run, kCanonicalV1, source_hash(), x.allow_other_build);

            double stage1_end = 0, drained = 0;
            {
                Stage1Interrupts interrupts;
                /* both settings are checked before either is saved; the search settings
                   are saved first, so a resume that changes one stops now, not after days
                   of stage 1 */
                Stage1Job &job = *prepared;
                if (numbered && !saved_selection)
                    run.write_atomic("selection.json", selection.dump() + "\n");
                pipeline_settings_step(run, s, policy);
                job.open();
                E0Stream e0(run, job.n(), job.hits(), job.ads(), s.extract, so);
                if (stream)
                    e0.start();
                const int st = job.run(stream ? [&](const s1::HitLog &h) { e0.publish(h); }
                                              : std::function<void(const s1::HitLog &)>());
                stage1_end = wall_seconds_since(start);
                if (st == 3) {
                    e0.finish(false);
                    run.say("interrupted after %llu e0 units; rerun the same command to continue\n",
                           (unsigned long long)e0.units());
                    return 3;
                }
                job.export_results();
                e0.publish(job.hits());
                if (!e0.finish()) {
                    Json extra = Json::object();
                    extra.set("e0_units", Json::integer((long long)e0.units()));
                    run.status("e0 interrupted", extra);
                    run.say("interrupted after %llu e0 units; rerun the same command to continue\n",
                           (unsigned long long)e0.units());
                    return 3;
                }
                drained = wall_seconds_since(start);
                e0.rank(job.hits());
                if (g_stage1_interrupts.load()) {
                    run.status("interrupted after rank");
                    run.say("interrupted after the rank step; rerun the same command to continue\n");
                    return 3;
                }
            } /* stage 1's and the stream's GPU sessions are closed here, and Ctrl-C's handler */
            prepared.reset();
            const double ranked = wall_seconds_since(start);
            run.say("run: stage 1 done at %.1f s, e0 drained at %.1f s (%s, sopt on the %s), ranked at %.1f s\n",
                   stage1_end, drained, stream ? "streamed" : "after stage 1", so.cpu ? "CPU" : "GPU", ranked);
            run_pipeline(run, s, x, policy, PipelineInput::Stream);
            run.say("run: best.poly at %.1f s\n", wall_seconds_since(start));
        } catch (const std::exception &e) {
            if (!run.locked())
                throw;
            Json extra = Json::object();
            extra.set("error", Json::string(e.what()));
            try {
                run.status("failed", extra);
            } catch (const std::exception &) {
            }
            throw;
        }
        if (numbered) {
            const std::string poly = read_file(run.path("results/best.poly"));
            if (fwrite(poly.data(), 1, poly.size(), stdout) != poly.size() || fflush(stdout) != 0)
                throw std::runtime_error("writing the selected polynomial to stdout failed");
        }
        return 0;
    } catch (const RunError &e) {
        diagnostic("%s: %s\n", cmd, e.what());
        return 1;
    } catch (const std::exception &e) {
        diagnostic("%s: %s\n", cmd, e.what());
        return 2;
    }
}

} // namespace

int cmd_run(int argc, char **argv) { return run_command(argc, argv, false); }
int cmd_number(int argc, char **argv) { return run_command(argc, argv, true); }

} // namespace ps

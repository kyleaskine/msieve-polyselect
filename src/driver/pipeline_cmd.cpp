/* polyselect ropt: from an imported run's ranked e0 results to best.poly, the reference
 * driver's `pipeline` (msieve-s scripts/gpu_pipeline.py, at the hash in
 * fixtures/large/c188/checkpoints), under the run's ordering policy (legacy-v1 unless
 * the import was canonical-v1); polyselect run uses the same pipeline (pipeline.h):
 *
 *   polyselect ropt --run-dir DIR --params job:LPBR,LPBA,I,QMIN
 *                   [--lattice LOGI,J --qband QMIN,QMAX,NQ] [search settings]
 *                   [--workers N] [--ropt-threads N] [--sopt-threads N] [--score-threads N]
 *                   [--dev N] [--launch L] [--slice S] [--cpu] [--murphy-check]
 *                   [--allow-other-build]
 *
 * Search settings, with the reference's defaults: --extract 1000, --resopt-effort 50,
 * --seeds 300, --budget 3, --maxcells 2e11, --depth-maxcells 6e12, --depth-seeds 16,
 * --murphy-seeds 4, --rerank 4096, --keep 200, --score-top 32, --finalists 32,
 * --maxlines 1000, --umax 20000. They are saved in settings.json: a resumed run takes
 * them from there, and giving different ones stops it (use a new run directory). The
 * rest only say where and how fast things run, and may change between resumes.
 * --murphy-rerank is this project's own: the Murphy phase's cell count in place of
 * --rerank, 0 to follow it (then it is left out of settings.json, so older runs resume
 * unchanged). --depth-gap is likewise optional: when in (0, 1), depth runs in waves of
 * two and stops once the next candidate's breadth score falls below (1 - G) times the
 * live best score.
 *
 * Steps, each checkpointed (src/driver/rundir.h), with the reference's files:
 *   select_inputs  the best --extract polynomials by e0 exp_E: pipeline/top_input.ms
 *                  (polyselect run: its rank step, src/driver/stream_e0.h)
 *   resopt         size optimization at --resopt-effort: pipeline/resopt_output.txt
 *   seeds          the best --seeds by (exp_E, msieve line), each with its content-
 *                  derived seeds _dN: seeds/<s>.poly, seeds.json
 *   breadth/<s>    root optimization of each seed (--maxcells): breadth/<s>.poly, .pool
 *   score_breadth  the first --score-top polynomials of each search, normalized and
 *                  scored (MurphyE or the lattice band model): scores/breadth.*
 *   depth/<s>      the best search of each of the --depth-seeds best families (or, with
 *                  --depth-gap, the surviving prefix of them) again at --depth-maxcells,
 *                  then score_depth
 *   murphy/<s>     the --murphy-seeds best families' saved pools refined for MurphyE
 *   score_final_standard_proposals, score_final_job_proposals, score_final
 *                  the best --finalists rows plus every murphy row, with the skews
 *                  MurphyE proposes under CADO's and the job's bounds, scored at
 *                  their declared skews
 *   export         results/best.poly, finalists.poly, summary.json, report.txt; the
 *                  polynomials in best.poly and finalists.poly have skew right after n
 *                  (msieve's order), the other files the reference's, skew last
 *
 * Root optimization runs in --workers threads (at most 2, as the reference's processes),
 * each with its own GPU session; --cpu runs it and the sopt steps on the CPU. Exit
 * status 0, 1 for a problem with the run or a failed step, 2 for a GPU or I/O failure. */
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/diagnostic.h"
#include "core/sha256.h"
#include "driver/build_info.h"
#include "driver/commands.h"
#include "driver/content_seeds.h"
#include "driver/pipeline.h"
#include "driver/progress.h"
#include "driver/pyformats.h"
#include "driver/rundir.h"
#include "driver/score_args.h"
#include "driver/steps.h"
#include "policy/legacy_v1.h"
#include "ropt/ropt.h"
#include "ropt/ropt_gpu.h"
#include "score/scorer.h"

namespace ps {

namespace {

/* ---- settings ---- */

using Settings = PipelineSettings;
using Exec = PipelineExec;

/* the search settings, by name: their option, their JSON key, how to read them.
   `optional` fields are written to settings.json only when they are set (nonzero), and a
   saved file that lacks one keeps its default, so adding one leaves every older run's
   settings and signature unchanged. */
struct SettingField {
    const char *name;
    enum { Str, Int, Real } kind;
    void *ptr;
    bool optional = false;
};

std::vector<SettingField> setting_fields(Settings &s)
{
    return {
        {"params", SettingField::Str, &s.params},
        {"lattice", SettingField::Str, &s.lattice},
        {"qband", SettingField::Str, &s.qband},
        {"extract", SettingField::Int, &s.extract},
        {"resopt_effort", SettingField::Int, &s.resopt_effort},
        {"seeds", SettingField::Int, &s.seeds},
        {"budget", SettingField::Real, &s.budget},
        {"maxcells", SettingField::Real, &s.maxcells},
        {"depth_maxcells", SettingField::Real, &s.depth_maxcells},
        {"depth_seeds", SettingField::Int, &s.depth_seeds},
        {"depth_gap", SettingField::Real, &s.depth_gap, true},
        {"murphy_seeds", SettingField::Int, &s.murphy_seeds},
        {"rerank", SettingField::Int, &s.rerank},
        {"keep", SettingField::Int, &s.keep},
        {"score_top", SettingField::Int, &s.score_top},
        {"finalists", SettingField::Int, &s.finalists},
        {"maxlines", SettingField::Int, &s.maxlines},
        {"umax", SettingField::Int, &s.umax},
        {"murphy_rerank", SettingField::Int, &s.murphy_rerank, true},
    };
}

} // namespace

Json pipeline_settings_json(Settings s, const std::string &policy)
{
    Json j = Json::object();
    j.set("policy", Json::string(policy));
    for (const SettingField &f : setting_fields(s)) {
        if (f.optional && f.kind == SettingField::Int && !*static_cast<long long *>(f.ptr))
            continue;
        if (f.optional && f.kind == SettingField::Real && *static_cast<double *>(f.ptr) == 0.0)
            continue;
        if (f.kind == SettingField::Str)
            j.set(f.name, Json::string(*static_cast<std::string *>(f.ptr)));
        else if (f.kind == SettingField::Int)
            j.set(f.name, Json::integer(*static_cast<long long *>(f.ptr)));
        else
            j.set(f.name, Json::number(*static_cast<double *>(f.ptr)));
    }
    return j;
}

bool parse_lattice(const std::string &text, int &log_i, long &j)
{
    char extra;
    return sscanf(text.c_str(), "%d,%ld%c", &log_i, &j, &extra) == 2 && log_i >= 2 && log_i <= 30 && j >= 1;
}

bool parse_qband(const std::string &text, double &lo)
{
    double hi;
    int points;
    char extra;
    return sscanf(text.c_str(), "%lf,%lf,%d%c", &lo, &hi, &points, &extra) == 3 &&
           3 <= lo && lo < hi && hi <= 0x1p52 && 2 <= points && points <= 10000 && (hi - lo) / (points - 1) >= 1;
}

std::string check_funnel_settings(const Settings &s, const std::set<std::string> &overrides)
{
    auto error = [&](std::string message, std::initializer_list<const char *> fields) {
        for (const char *field : fields)
            if (overrides.count(field))
                return std::string{};
        return message;
    };
    const std::pair<const char *, long long> positive[] = {
        {"extract", s.extract}, {"seeds", s.seeds}, {"rerank", s.rerank}, {"keep", s.keep},
        {"score_top", s.score_top}, {"finalists", s.finalists}, {"maxlines", s.maxlines}, {"umax", s.umax}};
    for (const auto &[key, value] : positive) {
        if (value < 1) {
            std::string flag = key;
            std::replace(flag.begin(), flag.end(), '_', '-');
            return error("--" + flag + " must be positive", {key});
        }
    }
    if (s.resopt_effort < 0 || s.resopt_effort > 100)
        return error("--resopt-effort must be in [0,100]", {"resopt_effort"});
    if (s.depth_seeds < 0)
        return error("--depth-seeds must be nonnegative", {"depth_seeds"});
    if (!std::isfinite(s.depth_gap) || s.depth_gap < 0 || s.depth_gap >= 1)
        return error("--depth-gap must be finite and in [0,1)", {"depth_gap"});
    if (s.depth_seeds == 0 && s.depth_gap > 0)
        return error("--depth-gap requires --depth-seeds > 0", {"depth_gap", "depth_seeds"});
    if (s.murphy_seeds < 1)
        return error("--murphy-seeds must be positive", {"murphy_seeds"});
    if (!std::isfinite(s.budget) || s.budget < .5)
        return error("--budget must be finite and at least 0.5", {"budget"});
    if (!std::isfinite(s.maxcells) || s.maxcells <= 0)
        return error("--maxcells must be finite and positive", {"maxcells"});
    if (!std::isfinite(s.depth_maxcells) || s.depth_maxcells <= 0)
        return error("--depth-maxcells must be finite and positive", {"depth_maxcells"});
    if (s.score_top > s.keep)
        return error("--score-top must be at most --keep", {"score_top", "keep"});
    if (s.rerank < 3)
        return error("--rerank must be at least 3", {"rerank"});
    if (s.rerank > (1LL << 24))
        return error("--rerank must be at most 16777216", {"rerank"});
    if (s.rerank < s.keep)
        return error("--rerank must be at least --keep", {"rerank", "keep"});
    if (s.murphy_rerank && s.murphy_rerank < 3)
        return error("--murphy-rerank must be at least 3, or 0 to follow --rerank", {"murphy_rerank"});
    if (s.murphy_rerank > (1LL << 24))
        return error("--murphy-rerank must be at most 16777216", {"murphy_rerank"});
    if (s.murphy_rerank && s.murphy_rerank < s.keep)
        return error("--murphy-rerank must be at least --keep", {"murphy_rerank", "keep"});
    if (s.murphy_rerank && s.murphy_rerank > s.rerank)
        return error("--murphy-rerank must be at most --rerank", {"murphy_rerank", "rerank"});
    if (s.depth_seeds && s.depth_maxcells <= s.maxcells)
        return error("--depth-maxcells must exceed --maxcells when depth is enabled",
                     {"depth_maxcells", "maxcells", "depth_seeds"});
    return "";
}

/* the gpu_pipeline.py parser's checks */
std::string check_pipeline_settings(const Settings &s, const Exec &x)
{
    if (x.workers < 1 || x.workers > 2)
        return "--workers must be 1 or 2 (shared desktop GPU limit)";
    if (x.ropt_threads < 1 || x.sopt_threads < 1 || x.score_threads < 1)
        return "thread counts must be positive";
    if (x.dev < 0 || x.launch < 20 || x.launch > 36)
        return "need device >= 0 and launch in [20,36]";
    if (!std::isfinite(x.slice) || x.slice <= 0)
        return "--slice must be finite and positive";
    const std::string funnel = check_funnel_settings(s);
    if (!funnel.empty())
        return funnel;
    if (s.params.compare(0, 4, "job:") != 0)
        return "supply --params job:lpbr,lpba,I,qmin";
    try {
        ScoreBounds b;
        score_bounds(s.params, b);
    } catch (const RunError &e) {
        return e.what();
    }
    if (s.lattice.empty() != s.qband.empty())
        return "--lattice and --qband must be supplied together";
    if (!s.lattice.empty()) {
        int logi;
        long j;
        double lo;
        if (!parse_lattice(s.lattice, logi, j))
            return "invalid --lattice (expected LOGI,J)";
        if (!parse_qband(s.qband, lo))
            return "invalid --qband (expected QMIN,QMAX,POINTS)";
    }
    if (x.murphy_check && x.cpu)
        return "--murphy-check audits the GPU's MurphyE; it can't be given with --cpu";
    return "";
}

namespace {

/* ---- small helpers ---- */

std::string str(long long v)
{
    return std::to_string(v);
}

/* a seed: its search name, parent rank and dict (and its seeds.json entry) */
struct Seed {
    std::string search;
    long long parent = 0;
    Json poly, entry;
};

std::vector<char *> c_argv(std::vector<std::string> &args)
{
    std::vector<char *> v;
    for (std::string &a : args)
        v.push_back(&a[0]);
    v.push_back(nullptr);
    return v;
}

/* stops iter_sopt early */
struct StopScan {};

/* ---- the pipeline ---- */

class Pipeline {
  public:
    Pipeline(RunDir &run, const Settings &s, const Exec &x, const std::string &policy, PipelineInput input)
        : run_(run), S(s), X(x), policy_(policy), input_(input)
    {
    }
    void run();

  private:
    struct Job {
        Seed seed;
        std::string name, out_rel, pool_rel;
        std::vector<std::string> argv;
        Json sig;
        std::vector<std::string> outputs;
        bool save_pool = false;
    };

    void load_import();
    void load_stream();
    void select_inputs();
    void resopt();
    std::vector<Seed> make_seeds();
    std::vector<Json> search(const std::vector<Seed> &seeds, const std::string &phase, double cap, bool accurate,
                             bool save_pool, const std::string &replay_phase, size_t phase_offset = 0,
                             size_t phase_total = 0, bool finish_ui = true, bool keep_gpus = false);
    void run_job(const Job &job, ropt::RoptGpu *gpu, const std::atomic<bool> &stop);
    void open_gpus(size_t workers);
    std::vector<std::string> score_args(bool final, const std::string &params, bool lattice) const;
    std::vector<Json> score(const std::string &name, const std::vector<Json> &rows, bool final,
                            const std::string &params, bool lattice);
    double score_wave_best(const std::vector<Json> &in_rows, const std::string &params, bool lattice) const;
    std::vector<Seed> leading_searches(const std::vector<Json> &rows, const std::vector<Seed> &seeds,
                                       long long count) const;
    std::vector<Json> validate_finalists(const std::vector<Json> &rows);
    void export_results(size_t search_count, const std::vector<Json> &validated, const Json &depth_gate = Json());

    RunDir &run_;
    const Settings &S;
    const Exec &X;
    const std::string policy_;
    const PipelineInput input_;
    Mpz n_;
    long long count_ = 0; /* polynomials ranked by the import */
    double screen_leader_ = 0.0;
    std::vector<std::unique_ptr<ropt::RoptGpu>> gpus_;
};

/* existing_preprocess, and more: the import's records must exist, the e0 results and
 * their ranking must be the files they recorded, and each step must have been made
 * from the previous one's recorded output (an import cut short after rerunning sopt_e0
 * leaves a ranking of the old e0.txt, which must not be used). raw's 686 MB input copy
 * isn't rehashed: only its small raw.json is read here. */
void Pipeline::load_import()
{
    Json rec[3];
    const char *const steps[3] = {"raw", "sopt_e0", "index_e0"};
    for (int i = 0; i < 3; i++) {
        const std::string marker = run_.path(std::string("checkpoints/") + steps[i] + ".json");
        struct stat st;
        if (stat(marker.c_str(), &st))
            throw RunError("the run has no completed import; run polyselect import first");
        rec[i] = Json::parse(read_file(marker));
        for (const auto &o : rec[i].at("outputs").members()) {
            if (i == 0 && o.first != "import/raw.json")
                continue;
            if (stat(run_.path(o.first).c_str(), &st) || sha256_file(run_.path(o.first)) != o.second.as_string())
                throw RunError("the import's " + o.first + " is missing or changed; rerun polyselect import");
        }
    }
    const Json raw_info = Json::parse(read_file(run_.path("import/raw.json")));
    const Json *stock = rec[1].at("signature").find("stock_sopt");
    if (!stock || stock->as_bool() != run_uses_stock_sopt(run_))
        throw RunError("the import's sopt mode is unknown or different; rerun polyselect import");
    if (rec[1].at("signature").at("input") != rec[0].at("outputs").at("import/hits.poly") ||
        rec[2].at("signature").at("input") != rec[1].at("outputs").at("import/e0.txt") ||
        rec[2].at("signature").at("expected") != raw_info.at("unique_count"))
        throw RunError("the import's steps don't follow from one another; rerun polyselect import");
    const Json info = Json::parse(read_file(run_.path("import/e0.json")));
    n_ = info.at("n").as_mpz();
    count_ = info.at("count").as_int();
}

/* polyselect run's input: its rank step's record, whose outputs must be the files it
   recorded */
void Pipeline::load_stream()
{
    const std::string marker = run_.path("checkpoints/rank.json");
    struct stat st;
    if (stat(marker.c_str(), &st))
        throw RunError("the run's e0 stream hasn't been ranked");
    const Json rec = Json::parse(read_file(marker));
    for (const auto &o : rec.at("outputs").members())
        if (stat(run_.path(o.first).c_str(), &st) || sha256_file(run_.path(o.first)) != o.second.as_string())
            throw RunError("the rank step's " + o.first + " is missing or changed; rerun polyselect run");
    const Json info = Json::parse(read_file(run_.path("stream/e0.json")));
    n_ = info.at("n").as_mpz();
    count_ = info.at("count").as_int();
}

void Pipeline::select_inputs()
{
    const long long count = std::min(S.extract, count_);
    Json sig = Json::object();
    sig.set("rank", Json::string(run_.output_digest("index_e0", "import/e0_rank.txt")));
    sig.set("e0", Json::string(run_.output_digest("sopt_e0", "import/e0.txt")));
    sig.set("count", Json::integer(count));
    const std::vector<std::string> outputs = {"pipeline/top_input.ms"};
    if (run_.done("select_inputs", sig, outputs))
        return;
    run_.make_dirs("pipeline");
    run_.status("select_inputs");
    const double start = wall_now();
    /* SELECT raw FROM polys ORDER BY expe, id LIMIT count */
    std::map<long long, size_t> wanted;
    {
        std::ifstream rank(run_.path("import/e0_rank.txt"));
        std::string line;
        while ((long long)wanted.size() < count && std::getline(rank, line))
            wanted.emplace(std::stoll(line), wanted.size());
        if ((long long)wanted.size() != count)
            throw RunError("import/e0_rank.txt is short");
    }
    std::vector<std::string> texts((size_t)count);
    long long id = 0; /* the pair's number, from 1: index_e0 checked they all parse */
    size_t found = 0;
    std::ifstream in(run_.path("import/e0.txt"));
    SoptHeaders headers;
    try {
        iter_sopt(
            in,
            [&](SoptPair &&p) {
                texts[wanted.at(id)] = cado_poly_text(p.raw) + "\n";
                if (++found == wanted.size())
                    throw StopScan();
            },
            headers,
            [&](size_t k) {
                id = (long long)k;
                return wanted.count(id) != 0;
            });
    } catch (const StopScan &) {
    }
    if (found != wanted.size())
        throw RunError("import/e0.txt has fewer pairs than its ranking");
    std::string all;
    for (const std::string &t : texts)
        all += t;
    run_.write_partial(outputs[0], all);
    run_.commit("select_inputs", sig, outputs, wall_seconds_since(start));
}

void Pipeline::resopt()
{
    Json sig = Json::object();
    sig.set("input", Json::string(sha256_file(run_.path("pipeline/top_input.ms"))));
    sig.set("effort", Json::integer(S.resopt_effort));
    SoptStepExec x;
    x.threads = X.sopt_threads;
    x.cpu = X.cpu;
    x.dev = X.dev;
    x.slice = X.slice;
    run_sopt_step(run_, "resopt", sig, "pipeline/top_input.ms", "pipeline/resopt_output.txt",
                  (unsigned)S.resopt_effort, x, (size_t)std::min(S.extract, count_));
}

std::vector<Seed> Pipeline::make_seeds()
{
    const long long count = std::min(S.extract, count_);
    const std::string resopt_path = run_.path("pipeline/resopt_output.txt");
    /* index_resopt's checks, against the import's n */
    std::vector<SoptPair> pairs;
    Mpz n = n_;
    check_sopt_output(resopt_path, n, true, count, [&](SoptPair &&p) { pairs.push_back(std::move(p)); });
    /* pairs.sort(key=lambda pair: (pair[1]['exp_E'], msieve_ms_line(pair[1]))) */
    std::vector<std::pair<std::pair<double, std::string>, size_t>> keys;
    for (size_t i = 0; i < pairs.size(); i++)
        keys.push_back({{pairs[i].opt.at("exp_E").as_double(), msieve_ms_line(pairs[i].opt)}, i});
    std::stable_sort(keys.begin(), keys.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    std::vector<Seed> seeds;
    for (size_t r = 0; r < keys.size() && (long long)r < S.seeds; r++) {
        const Json &p = pairs[keys[r].second].opt;
        const long long rank = (long long)r + 1;
        char name[32];
        snprintf(name, sizeof name, "s%04lld", rank);
        Seed s;
        s.search = name;
        s.parent = rank;
        s.poly = p;
        s.entry = Json::object();
        s.entry.set("search", Json::string(name));
        s.entry.set("parent", Json::integer(rank));
        s.entry.set("content", Json::integer(1));
        s.entry.set("poly", p);
        seeds.push_back(s);
        for (ContentSeed &c : content_seeds(p, n_)) {
            Seed d;
            d.search = std::string(name) + "_d" + c.d.str();
            d.parent = rank;
            d.poly = c.poly;
            d.entry = Json::object();
            d.entry.set("search", Json::string(d.search));
            d.entry.set("parent", Json::integer(rank));
            d.entry.set("content", Json::integer(c.d));
            d.entry.set("u", Json::integer(c.u0));
            d.entry.set("v", Json::integer(c.v0));
            d.entry.set("poly", c.poly);
            seeds.push_back(std::move(d));
        }
    }
    Json sig = Json::object();
    sig.set("input", Json::string(sha256_file(resopt_path)));
    sig.set("count", Json::integer(S.seeds));
    std::vector<std::string> outputs;
    for (const Seed &s : seeds)
        outputs.push_back("seeds/" + s.search + ".poly");
    outputs.push_back("seeds.json");
    if (!run_.done("seeds", sig, outputs)) {
        run_.make_dirs("seeds");
        Json list = Json::array();
        for (const Seed &s : seeds) {
            validate_poly(s.poly, &n_);
            run_.write_partial("seeds/" + s.search + ".poly", cado_poly_text(s.poly));
            list.push(s.entry);
        }
        run_.write_partial("seeds.json", list.dump() + "\n");
        run_.commit("seeds", sig, outputs, 0);
    }
    return seeds;
}

void Pipeline::open_gpus(size_t workers)
{
    while (gpus_.size() < workers) {
        ropt::RoptGpuOpen opened = ropt::RoptGpu::open(X.dev);
        if (opened.broken)
            throw std::runtime_error(opened.why + "; a toolkit or driver problem (--cpu runs on the CPU)");
        if (!opened.gpu)
            throw std::runtime_error("the GPU is unusable for root optimization (" + opened.why +
                                     "); --cpu runs it on the CPU");
        gpus_.push_back(std::move(opened.gpu));
    }
}

/* one search; its report, diagnostics and status go to logs/<job>.log. Throws
 * ropt::RoptCancelled if `stop` is set while it runs (another worker failed). */
void Pipeline::run_job(const Job &job, ropt::RoptGpu *gpu, const std::atomic<bool> &stop)
{
    std::vector<std::string> args = job.argv;
    std::vector<char *> argv = c_argv(args);
    ropt::RoptOptions o;
    bool cpu = false;
    int dev = 0;
    std::string err;
    if (!ropt::parse_ropt_args((int)args.size(), argv.data(), o, cpu, dev, err))
        throw std::logic_error(job.name + ": " + err);
    FILE *log = run_.open_log(job.name);
    fprintf(log, "# polyselect ropt: %s\n", gpu ? (gpu->name() + ", device log verified").c_str() : "CPU");
    fflush(log);
    const double start = wall_now();
    int status;
    try {
        status = ropt::ropt_job(o, gpu, log, log, &stop);
    } catch (const ropt::RoptCancelled &) {
        fprintf(log, "# job cancelled: another search failed\n");
        fclose(log);
        throw;
    } catch (const std::exception &e) {
        fprintf(log, "# job failed: %s\n", e.what());
        fclose(log);
        throw;
    }
    const double seconds = wall_seconds_since(start);
    fprintf(log, "# job status %d, %.3f s wall\n", status, seconds);
    if (fclose(log))
        throw std::runtime_error(job.name + ": log write error");
    /* ropt.h: 1 the seed gave nothing (a problem with the run), 2 bad input, I/O or a
       failed GPU audit (exit 2) */
    const std::string why = job.name + " exited " + std::to_string(status) + "; see " +
                            run_.path("logs/" + job.name + ".log");
    if (status == 1)
        throw RunError(why);
    if (status)
        throw std::runtime_error(why);
    /* finish(): a nonempty export of valid polynomials, and the pool if one was saved */
    const auto blocks = read_cado_blocks(run_.path(RunDir::partial(job.out_rel)));
    if (blocks.empty())
        throw RunError(job.name + ": empty polynomial export");
    for (const auto &b : blocks)
        validate_poly(b.second, &n_);
    if (job.save_pool) {
        struct stat st;
        if (stat(run_.path(RunDir::partial(job.pool_rel)).c_str(), &st) || !st.st_size)
            throw RunError(job.name + ": missing candidate pool");
    }
    run_.commit(job.name, job.sig, job.outputs, seconds);
}

std::vector<Json> Pipeline::search(const std::vector<Seed> &seeds, const std::string &phase, double cap,
                                   bool accurate, bool save_pool, const std::string &replay_phase,
                                   size_t phase_offset, size_t phase_total, bool finish_ui, bool keep_gpus)
{
    ScoreBounds bounds{};
    if (accurate)
        score_bounds(S.params, bounds);
    run_.make_dirs(phase);
    run_.make_dirs("checkpoints/" + phase);
    std::vector<Job> jobs;
    for (const Seed &seed : seeds) {
        Job j;
        j.seed = seed;
        j.name = phase + "/" + seed.search;
        j.out_rel = phase + "/" + seed.search + ".poly";
        j.pool_rel = phase + "/" + seed.search + ".pool";
        j.save_pool = save_pool && replay_phase.empty();
        const std::string src = "seeds/" + seed.search + ".poly";
        const std::string replay = replay_phase.empty() ? "" : replay_phase + "/" + seed.search + ".pool";
        /* the reference's argument list; the signature drops -t, -dev, -launch and
           -murphy-check (where and how fast) and names files relative to the run */
        std::vector<std::string> sig_args;
        auto add = [&](const std::string &a, const std::string &rel_or_value, bool path, bool execution) {
            j.argv.push_back(a);
            if (!rel_or_value.empty())
                j.argv.push_back(path ? run_.path(rel_or_value) : rel_or_value);
            if (!execution) {
                sig_args.push_back(a);
                if (!rel_or_value.empty())
                    sig_args.push_back(rel_or_value);
            }
        };
        j.argv.push_back("ropt-search");
        add("-poly", src, true, false);
        add("-search", "", false, false);
        add("-budget", py_str(S.budget), false, false);
        add("-maxcells", py_str(cap), false, false);
        add("-aw", "1.3", false, false);
        /* the Murphy phase refines its own number of the replayed pool's cells */
        add("-rerank", str(accurate && S.murphy_rerank ? S.murphy_rerank : S.rerank), false, false);
        add("-top", "3", false, false);
        add("-refine", str(S.keep), false, false);
        add("-t", str(X.ropt_threads), false, true);
        add("-dev", str(X.dev), false, true);
        add("-launch", str(X.launch), false, true);
        add("-maxlines", str(S.maxlines), false, false);
        add("-umax", str(S.umax), false, false);
        add("-out", RunDir::partial(j.out_rel), true, false);
        if (!replay.empty())
            add("-pool-in", replay, true, false);
        else if (j.save_pool)
            add("-pool-out", RunDir::partial(j.pool_rel), true, false);
        if (accurate) {
            add("-murphy", "", false, false);
            add("-Bf", py_str(bounds.Bf), false, false);
            add("-Bg", py_str(bounds.Bg), false, false);
            add("-area", py_str(bounds.area), false, false);
            add("-murphy-points", "16000", false, false);
            add("-murphy-eval-points", "64000", false, false);
            add("-maxeval", "384", false, false);
        }
        add("-refine-gpu", "", false, false);
        if (accurate)
            add("-murphy-gpu", "", false, false);
        if (accurate && X.murphy_check)
            add("-murphy-check", "", false, true);
        if (X.cpu)
            j.argv.push_back("-cpu");
        j.sig = Json::object();
        Json a = Json::array();
        for (const std::string &s : sig_args)
            a.push(Json::string(s));
        j.sig.set("argv", a);
        j.sig.set("input", Json::string(sha256_file(run_.path(src))));
        if (!replay.empty())
            j.sig.set("pool", Json::string(sha256_file(run_.path(replay))));
        /* the sieve and refinement are bit-identical on either; MurphyE agrees only to
           about 1e-15, so a murphy output belongs to where it ran */
        if (accurate)
            j.sig.set("murphy_on", Json::string(X.cpu ? "cpu" : "gpu"));
        j.outputs = {j.out_rel};
        if (j.save_pool)
            j.outputs.push_back(j.pool_rel);
        jobs.push_back(std::move(j));
    }

    std::vector<const Job *> pending;
    size_t completed = 0;
    for (const Job &j : jobs) {
        if (run_.done(j.name, j.sig, j.outputs))
            completed++;
        else
            pending.push_back(&j);
    }
    RunProgress *ui = run_.progress();
    const char *label = phase == "breadth" ? "Stage 3 breadth" :
                        phase == "depth" ? "Stage 3 depth" :
                        replay_phase == "depth" ? "Stage 3 Murphy (depth pools)" :
                                                 "Stage 3 Murphy (breadth pools)";
    const char *units = phase == "depth" ? "families" : "searches";
    const char *screen_metric = S.lattice.empty() ? "screen MurphyE" : "screen band score";
    const size_t total = phase_total ? phase_total : jobs.size();
    auto progress = [&](size_t done_count) {
        const size_t done = phase_offset + done_count;
        Json extra = Json::object();
        extra.set("completed", Json::integer((long long)done));
        extra.set("searches", Json::integer((long long)total));
        run_.status(phase, extra);
        if (ui) {
            const bool complete = finish_ui && done == total;
            if (screen_leader_ > 0)
                ui->update(RunProgress::pipeline, label, complete, "%zu/%zu %s, best %s %.6g",
                           done, total, units, screen_metric, screen_leader_);
            else
                ui->update(RunProgress::pipeline, label, complete, "%zu/%zu %s", done, total, units);
        }
    };
    progress(completed);
    if (!pending.empty()) {
        const size_t workers = std::min(pending.size(), (size_t)X.workers);
        const bool messages_are_tty = isatty(fileno(run_.messages()));
        if (!X.cpu)
            open_gpus(workers);
        run_.say("%s: %zu search%s to run (%zu done before), %zu worker%s on the %s\n", phase.c_str(), pending.size(),
            pending.size() == 1 ? "" : "es", completed, workers, workers == 1 ? "" : "s", X.cpu ? "CPU" : "GPU");
        std::atomic<size_t> next{0};
        std::atomic<bool> stop{false};
        std::mutex m;
        std::exception_ptr error;
        size_t finished = completed;
        auto work = [&](size_t w) {
            ropt::RoptGpu *gpu = X.cpu ? nullptr : gpus_[w].get();
            while (!stop.load()) {
                const size_t k = next++;
                if (k >= pending.size())
                    return;
                try {
                    const double start = wall_now();
                    run_job(*pending[k], gpu, stop);
                    std::lock_guard<std::mutex> lock(m);
                    ++finished;
                    if (!messages_are_tty || !ui || !ui->interactive())
                        run_.say("%s done (%zu/%zu, %.1f s)\n", pending[k]->name.c_str(), phase_offset + finished,
                                 total, wall_seconds_since(start));
                    progress(finished);
                } catch (const ropt::RoptCancelled &) {
                    return; /* the failure that set stop is already recorded */
                } catch (...) {
                    std::lock_guard<std::mutex> lock(m);
                    if (!error)
                        error = std::current_exception();
                    stop = true;
                    return;
                }
            }
        };
        std::vector<std::thread> threads;
        for (size_t w = 0; w < workers; w++)
            threads.emplace_back(work, w);
        for (std::thread &t : threads)
            t.join();
        /* the sessions' buffers aren't held through the CPU-only steps that follow, unless
           a multi-wave caller keeps them open across waves */
        if (!keep_gpus)
            gpus_.clear();
        if (error)
            std::rethrow_exception(error);
    }
    if (ui && finish_ui)
        ui->finish(RunProgress::pipeline);
    std::vector<Json> rows;
    for (const Seed &seed : seeds) {
        const auto blocks = read_cado_blocks(run_.path(phase + "/" + seed.search + ".poly"));
        for (size_t r = 0; r < blocks.size() && (long long)r < S.score_top; r++) {
            Json row = Json::object();
            row.set("search", Json::string(seed.search));
            row.set("parent", Json::integer(seed.parent));
            row.set("phase", Json::string(phase));
            row.set("rank", Json::integer((long long)r));
            row.set("label", Json::string(blocks[r].first));
            row.set("poly", blocks[r].second);
            rows.push_back(std::move(row));
        }
    }
    return rows;
}

/* score_polys.scored_skew: the scorer's skew, or the declared one it must have kept */
double scored_skew(const std::string &token, const Json *declared)
{
    char *end;
    const double value = strtod(token.c_str(), &end);
    if (end == token.c_str() || *end)
        throw RunError("could not convert string to float: '" + token + "'");
    if (!declared)
        return value;
    const double d = declared->as_double();
    if (!std::isfinite(d) || d <= 0)
        throw RunError("fixed-configuration scorer needs a finite positive declared skew");
    char buf[64];
    snprintf(buf, sizeof buf, "%.1f", d);
    if (value == d || token == buf)
        return d;
    throw RunError("fixed-configuration scorer changed the declared skew");
}

std::vector<std::string> Pipeline::score_args(bool final, const std::string &params, bool lattice) const
{
    ScoreBounds b;
    const bool has_bounds = score_bounds(params, b);
    std::vector<std::string> args = {"score", "-t", str(X.score_threads), "-K", final ? "16000" : "4000",
                                     "-Keval", final ? "256000" : "16000"};
    if (has_bounds)
        args.insert(args.end(), {"-Bf", py_str(b.Bf), "-Bg", py_str(b.Bg), "-area", py_str(b.area)});
    if (lattice)
        args.insert(args.end(), {"-lattice", S.lattice, "-qband", S.qband, "-nlat", final ? "256" : "32", "-npts",
                                 final ? "4096" : "2048", "-latseed", final ? "2" : "0"});
    if (final)
        args.push_back("-useskew");
    return args;
}

std::vector<Json> Pipeline::score(const std::string &name, const std::vector<Json> &in_rows, bool final,
                                  const std::string &params, bool lattice)
{
    std::vector<Json> rows;
    for (const Json &r : in_rows)
        rows.push_back(normalize_row(r));
    const std::string base = "scores/" + name;
    std::vector<std::string> args = score_args(final, params, lattice);
    Json sig = Json::object();
    {
        Json all = Json::array();
        for (const Json &r : rows)
            all.push(r);
        sig.set("rows", Json::string(sha256_hex(all.dump())));
        Json a = Json::array();
        for (size_t i = 1; i < args.size(); i++) {
            if (args[i] == "-t") {
                i++;
                continue;
            }
            a.push(Json::string(args[i]));
        }
        sig.set("argv", a);
    }
    const std::vector<std::string> outputs = {base + ".poly", base + ".tsv", base + ".json"};
    RunProgress *ui = run_.progress();
    const char *label = name == "breadth" ? "Stage 3 breadth scoring" :
                        name == "depth" ? "Stage 3 depth scoring" :
                        name == "final_standard_proposals" ? "Stage 3 scoring (standard skew)" :
                        name == "final_job_proposals" ? "Stage 3 scoring (job skew)" :
                                                       "Stage 3 final scoring (validation)";
    const char *metric = lattice ? "band score" : "MurphyE";
    const bool reused = run_.done("score_" + name, sig, outputs);
    if (!reused) {
        run_.make_dirs("scores");
        run_.status("score_" + name);
        run_.say("score_%s: %zu rows\n", name.c_str(), rows.size());
        if (ui)
            ui->update(RunProgress::pipeline, label, true, "0/%zu rows", rows.size());
        const double start = wall_now();
        if (final)
            for (const Json &r : rows) {
                const Json *s = r.at("poly").find("skew");
                if (!s || !std::isfinite(s->as_double()) || s->as_double() <= 0)
                    throw RunError(name + ": final validation requires a finite positive declared skew");
            }
        std::string pool;
        for (size_t i = 0; i < rows.size(); i++)
            pool += (i ? "\n" : "") + cado_poly_text(rows[i].at("poly"));
        const std::string pool_tmp = run_.path(RunDir::partial(outputs[0]));
        run_.write_partial(outputs[0], pool);
        /* the scorer reads the pool as cado_murphy does */
        ScoreOptions o;
        const char *unused = nullptr;
        std::string err;
        std::vector<char *> argv = c_argv(args);
        if (!parse_score_args((int)args.size(), argv.data(), o, unused, err))
            throw std::logic_error("score_" + name + ": " + err);
        bool have_leader = false;
        if (ui)
            o.progress = [&](size_t done, double leader) {
                if (leader > 0) {
                    ui->update(RunProgress::pipeline, label, !have_leader, "%zu/%zu rows, best %s %.6g",
                               done, rows.size(), metric, leader);
                    have_leader = true;
                } else {
                    ui->update(RunProgress::pipeline, label, false, "%zu/%zu rows", done, rows.size());
                }
            };
        std::vector<PolyPair> polys;
        {
            std::ifstream in(pool_tmp);
            PolyPair p;
            int r;
            while ((r = read_poly_block(in, p, err, ReadMode::Cado)) > 0)
                polys.push_back(p);
            if (r < 0)
                throw RunError(name + ": bad pool block: " + err);
        }
        const std::string tsv_tmp = run_.path(RunDir::partial(outputs[1]));
        FILE *tsv = fopen(tsv_tmp.c_str(), "wb");
        if (!tsv)
            throw std::runtime_error(tsv_tmp + ": " + strerror(errno));
        const ScoreResult res = score_polys(polys, o, tsv);
        if (fclose(tsv))
            throw std::runtime_error(tsv_tmp + ": write error");
        if (!res.errors.empty())
            throw RunError("score_" + name + ": " + std::to_string(res.errors.size()) + " polynomials failed, " +
                           "the first: " + res.errors[0]);
        std::vector<std::string> lines;
        {
            std::ifstream in(tsv_tmp);
            std::string line;
            while (std::getline(in, line))
                lines.push_back(line);
        }
        if (lines.size() != rows.size())
            throw RunError(name + ": scorer returned " + std::to_string(lines.size()) + " rows for " +
                           std::to_string(rows.size()) + " polynomials");
        std::vector<Json> scored;
        for (size_t i = 0; i < rows.size(); i++) {
            std::vector<std::string> fields;
            size_t a = 0;
            for (;;) {
                const size_t t = lines[i].find('\t', a);
                fields.push_back(lines[i].substr(a, t == std::string::npos ? t : t - a));
                if (t == std::string::npos)
                    break;
                a = t + 1;
            }
            if (fields.size() < 4)
                throw RunError(name + ": invalid score row " + std::to_string(i));
            std::vector<double> values;
            for (size_t k = 1; k < fields.size(); k++) {
                char *end;
                const double v = strtod(fields[k].c_str(), &end);
                if (end == fields[k].c_str() || *end)
                    throw RunError(name + ": invalid score row " + std::to_string(i));
                values.push_back(v);
            }
            const double skew = scored_skew(fields[2], final ? rows[i].at("poly").find("skew") : nullptr);
            bool finite = true;
            for (double v : values)
                finite = finite && std::isfinite(v);
            if (fields[0] != std::to_string(i) || !finite || std::min(values[0], skew) <= 0)
                throw RunError(name + ": invalid score row " + std::to_string(i));
            const double value = values[0], murphy = lattice ? values[2] : value;
            Json row = rows[i];
            row.set("score", Json::number(value));
            row.set("murphy", Json::number(murphy));
            Json poly = row.at("poly");
            poly.set("skew", Json::number(skew));
            row.set("poly", poly);
            scored.push_back(std::move(row));
        }
        Json list = Json::array();
        for (Json &r : sorted_by_score(std::move(scored)))
            list.push(std::move(r));
        run_.write_partial(outputs[2], list.dump() + "\n");
        run_.commit("score_" + name, sig, outputs, wall_seconds_since(start));
        run_.say("score_%s done (%.1f s)\n", name.c_str(), wall_seconds_since(start));
    }
    auto scored = Json::parse(read_file(run_.path(outputs[2]))).items();
    if (ui && !scored.empty()) {
        const double best = scored.front().at("score").as_double();
        if (name == "breadth" || name == "depth")
            screen_leader_ = std::max(screen_leader_, best);
        ui->update(RunProgress::pipeline, label, true, "%zu/%zu rows, best %s %.6g%s",
                   scored.size(), rows.size(), metric, best, reused ? " (reused)" : "");
    }
    if (ui)
        ui->finish(RunProgress::pipeline);
    return scored;
}

double Pipeline::score_wave_best(const std::vector<Json> &in_rows, const std::string &params, bool lattice) const
{
    if (in_rows.empty())
        return 0;
    std::vector<std::string> args = score_args(false, params, lattice);
    ScoreOptions o;
    const char *unused = nullptr;
    std::string err;
    std::vector<char *> argv = c_argv(args);
    if (!parse_score_args((int)args.size(), argv.data(), o, unused, err))
        throw std::logic_error("depth wave score: " + err);
    double leading = 0;
    o.progress = [&](size_t, double best) { leading = best; };
    std::vector<PolyPair> polys;
    polys.reserve(in_rows.size());
    for (const Json &r : in_rows)
        polys.push_back(poly_pair(normalize_row(r).at("poly")));
    const ScoreResult res = score_polys(polys, o, nullptr);
    if (!res.errors.empty())
        throw RunError("depth wave score: " + std::to_string(res.errors.size()) + " polynomials failed, " +
                       "the first: " + res.errors[0]);
    if (leading <= 0 || !std::isfinite(leading))
        return 0;
    /* Match score_polys's %.6e TSV rounding so live_best equals score("depth") bit for bit. */
    char buf[64];
    snprintf(buf, sizeof buf, "%.6e", leading);
    return strtod(buf, nullptr);
}

std::vector<Seed> Pipeline::leading_searches(const std::vector<Json> &rows, const std::vector<Seed> &seeds,
                                             long long count) const
{
    if (!count)
        return {};
    std::map<std::string, const Seed *> lookup;
    for (const Seed &s : seeds)
        lookup[s.search] = &s;
    std::vector<Seed> chosen;
    std::set<long long> seen;
    for (const Json &row : sorted_by_score(rows)) {
        if (!seen.insert(row.at("parent").as_int()).second)
            continue;
        chosen.push_back(*lookup.at(row.at("search").as_string()));
        if ((long long)chosen.size() == count)
            break;
    }
    return chosen;
}

std::vector<Json> Pipeline::validate_finalists(const std::vector<Json> &rows)
{
    std::vector<Json> normalized;
    for (const Json &r : rows)
        normalized.push_back(normalize_row(r));
    const std::vector<Json> controls = unique_rows(normalized);
    std::vector<Json> without_skew;
    for (const Json &r : controls) {
        Json row = r;
        Json poly = row.at("poly");
        poly.erase("skew");
        row.set("poly", poly);
        without_skew.push_back(std::move(row));
    }
    const std::vector<Json> inputs = unique_rows(without_skew);
    std::vector<Json> candidates;
    for (const Json &r : controls) {
        Json row = r;
        row.set("configuration", Json::string("declared"));
        candidates.push_back(std::move(row));
    }
    for (const auto &np : {std::make_pair(std::string("standard"), std::string("default")),
                           std::make_pair(std::string("job"), S.params)}) {
        if (np.first == "job" && np.second == "default")
            continue;
        for (Json row : score("final_" + np.first + "_proposals", inputs, false, np.second, false)) {
            row.set("configuration", Json::string(np.first + "_skew_proposal"));
            candidates.push_back(std::move(row));
        }
    }
    return score("final", unique_rows(candidates), true, S.params, !S.lattice.empty());
}

std::string fmt_g(const char *fmt, double x)
{
    char buf[64];
    snprintf(buf, sizeof buf, fmt, x);
    return buf;
}

/* best.poly's and finalists.poly's polynomial text, in the form msieve reads best (the
   user, 2026-12-02):
   - a negative leading coefficient makes f -f. -f has f's roots, so m stays the common
     root mod n and g is unchanged; Res(-f, g) = -Res(f, g), still divisible by n; and
     |f| is the same everywhere, so the skew, alpha and MurphyE are too.
   - the skew line follows n.
   The run's other files (seeds, pools, scores, summary.json) keep the polynomial as found
   and the reference driver's order, skew last; every reader here takes the keys in any
   order. */
std::string export_poly_text(const Json &poly)
{
    Json p = poly;
    const int d = py_degree(p);
    if (d >= 0 && mpz_sgn(p.at("c" + std::to_string(d)).as_mpz().get()) < 0)
        for (int i = 0; i <= d; i++) {
            const std::string key = "c" + std::to_string(i);
            if (!p.has(key))
                continue;
            Mpz v = p.at(key).as_mpz();
            mpz_neg(v.get(), v.get());
            p.set(key, Json::integer(v));
        }
    const std::string t = cado_poly_text(p);
    const size_t at = t.rfind("skew:");
    if (at == std::string::npos || (at && t[at - 1] != '\n'))
        return t;
    const size_t end = t.find('\n', at);
    std::string skew = t.substr(at, end == std::string::npos ? std::string::npos : end + 1 - at);
    if (skew.back() != '\n')
        skew += '\n';
    const std::string rest = t.substr(0, at) + (end == std::string::npos ? "" : t.substr(end + 1));
    if (rest.compare(0, 2, "n:") != 0)
        return skew + rest;
    const size_t n_end = rest.find('\n');
    return rest.substr(0, n_end + 1) + skew + rest.substr(n_end + 1);
}

void Pipeline::export_results(size_t search_count, const std::vector<Json> &validated, const Json &depth_gate)
{
    const std::vector<std::string> outputs = {"results/best.poly", "results/finalists.poly", "results/summary.json",
                                              "results/report.txt"};
    Json sig = Json::object();
    sig.set("finals", Json::string(sha256_file(run_.path("scores/final.json"))));
    sig.set("settings", Json::string(sha256_file(run_.path("settings.json"))));
    if (!depth_gate.is_null())
        sig.set("depth_gate", depth_gate);
    if (!run_.done("export", sig, outputs)) {
        run_.make_dirs("results");
        if (validated.empty())
            throw RunError("final validation scored no polynomials");
        for (const Json &row : validated)
            validate_poly(row.at("poly"), &n_);
        const Json &winner = validated[0];
        auto configuration = [](const Json &r) {
            const Json *c = r.find("configuration");
            return c ? c->as_string() : std::string("declared");
        };
        const msieve839::Analysis tracker = tracker_analysis(winner);
        run_.write_partial(outputs[0], best_poly_comment(winner, S.params, S.lattice, S.qband, tracker) +
                                           export_poly_text(winner.at("poly")));
        std::string fin;
        for (size_t i = 0; i < validated.size(); i++) {
            const Json &r = validated[i];
            const Json *sc = r.find("source_content");
            fin += (i ? "\n" : "") + std::string("# ") + r.at("phase").as_string() + " " +
                   r.at("search").as_string() + " rank " + r.at("rank").number_text() + " configuration " +
                   configuration(r) + " source_content " + (sc ? sc->number_text() : "1") + " score " +
                   fmt_g("%.12g", r.at("score").as_double()) + "\n" + export_poly_text(r.at("poly"));
        }
        run_.write_partial(outputs[1], fin);
        const bool lattice = !S.lattice.empty();
        const std::string objective = lattice ? "lattice band model" : "MurphyE";
        Json settings = Json::parse(read_file(run_.path("settings.json")));
        settings.set("run_dir", Json::string(run_.dir()));
        settings.set("build", Json::string(source_hash()));
        settings.set("config", Json::parse(read_file(run_.path("config.json"))));
        Json summary = Json::object();
        summary.set("n", Json::integer(n_));
        summary.set("input_polynomials", Json::integer(count_));
        summary.set("searches", Json::integer((long long)search_count));
        summary.set("objective", Json::string(objective));
        summary.set("policy", Json::string(policy_));
        summary.set("settings", settings);
        summary.set("winner", winner);
        Json finalists = Json::array();
        for (const Json &r : validated)
            finalists.push(r);
        summary.set("finalists", finalists);
        Json fs = Json::object();
        fs.set("policy", Json::string("primitive-declared-plus-standard-and-job-skews-v2"));
        fs.set("fixed_declared_skew", Json::boolean(true));
        fs.set("murphy_angles", Json::integer(256000));
        fs.set("lattice_stream", lattice ? Json::integer(2) : Json());
        summary.set("final_scoring", fs);
        /* the reference listed searches whose MurphyE stage exited 3; this program has
           no such status (src/ropt/ropt.h), so the list is always empty */
        summary.set("partial_murphy_searches", Json::array());
        if (!depth_gate.is_null())
            summary.set("depth_gate", depth_gate);
        summary.set("note", Json::string("Model ranking; no test sieving performed."));
        run_.write_partial(outputs[2], summary.dump() + "\n");
        const std::string report =
            "GPU polynomial optimization complete\nRun: " + run_.dir() + "\nInputs: " + str(count_) +
            "; breadth searches: " + std::to_string(search_count) + "\nRanking: " + objective + "; " + S.params +
            "\nPolicy: " + policy_ + "\nWinner: " + winner.at("phase").as_string() + " " +
            winner.at("search").as_string() + " (" + configuration(winner) + ")\nScore: " +
            fmt_g("%.9g", winner.at("score").as_double()) + "; MurphyE: " +
            fmt_g("%.9g", winner.at("murphy").as_double()) + "\nTracker's scale (msieve E at its best skew): " +
            fmt_g("%.8e", tracker.e) + " at skew " + fmt_g("%.2f", tracker.skew) +
            "\nPolynomial: " + run_.path(outputs[0]) +
            "\nFinalists: " + run_.path(outputs[1]) +
            "\nFinal validation: declared controls and skew proposals; fixed-skew scoring at 256,000 MurphyE "
            "angles; exact resultants checked.\nModel ranking; no test sieving performed.\n";
        run_.write_partial(outputs[3], report);
        run_.commit("export", sig, outputs, 0);
    }
    Json extra = Json::object();
    extra.set("winner", Json::string(run_.path(outputs[0])));
    run_.status("complete", extra);
    run_.say("%s", read_file(run_.path(outputs[3])).c_str());
}

void Pipeline::run()
{
    if (input_ == PipelineInput::Import) {
        load_import();
        pipeline_settings_step(run_, S, policy_);
        select_inputs();
    } else {
        load_stream(); /* polyselect run fixed the settings before stage 1 */
    }
    resopt();
    const std::vector<Seed> seeds = make_seeds();
    std::vector<Json> rows = search(seeds, "breadth", S.maxcells, false, true, "");
    std::vector<Json> ranked = score("breadth", rows, false, S.params, !S.lattice.empty());
    std::vector<Seed> deeper;
    Json depth_gate;
    if (S.depth_seeds > 0 && S.depth_gap > 0) {
        /* Dynamic gap-gated depth in deterministic waves of two (independent of --workers):
           collect up to depth_seeds unique families ordered by breadth score, run each wave
           of up to two surviving families (keeping GPU sessions open across waves), update
           live_best from that wave's score, and stop as soon as the next family's breadth
           score is below (1 - depth_gap) * live_best. */
        std::map<std::string, const Seed *> lookup;
        for (const Seed &s : seeds)
            lookup[s.search] = &s;
        std::vector<std::pair<Seed, double>> candidates;
        std::set<long long> seen;
        for (const Json &row : sorted_by_score(ranked)) {
            if (!seen.insert(row.at("parent").as_int()).second)
                continue;
            candidates.push_back({*lookup.at(row.at("search").as_string()), row.at("score").as_double()});
            if ((long long)candidates.size() == S.depth_seeds)
                break;
        }
        double live_best = candidates.empty() ? 0.0 : candidates.front().second;
        /* Fixed initial denominator so progress percentages never jump backwards mid-phase. */
        const double init_cutoff = (1.0 - S.depth_gap) * live_best;
        size_t init_eligible = 0;
        for (const auto &c : candidates) {
            if (std::isfinite(c.second) && c.second >= init_cutoff)
                init_eligible++;
            else
                break;
        }
        constexpr size_t kDepthWave = 2;
        std::vector<Json> depth_rows;
        size_t pos = 0;
        while (pos < candidates.size()) {
            const double cutoff = (1.0 - S.depth_gap) * live_best;
            if (!std::isfinite(candidates[pos].second) || candidates[pos].second < cutoff)
                break;
            std::vector<Seed> wave;
            while (pos < candidates.size() && wave.size() < kDepthWave &&
                   (wave.empty() || (std::isfinite(candidates[pos].second) && candidates[pos].second >= cutoff))) {
                wave.push_back(candidates[pos].first);
                pos++;
            }
            std::vector<Json> wave_rows = search(wave, "depth", S.depth_maxcells, false, true, "", deeper.size(),
                                                 init_eligible, false, true);
            for (const Seed &s : wave)
                deeper.push_back(s);
            for (Json &r : wave_rows)
                depth_rows.push_back(r);
            const double wave_best = score_wave_best(wave_rows, S.params, !S.lattice.empty());
            if (wave_best > live_best) {
                live_best = wave_best;
                screen_leader_ = std::max(screen_leader_, live_best);
            }
        }
        gpus_.clear();
        const double final_cutoff = (1.0 - S.depth_gap) * live_best;
        const size_t skipped = candidates.size() - deeper.size();
        run_.say("depth: ran %zu of %zu candidates (%zu skipped, cutoff %.6g = %.1f%% of live best %.6g)\n",
                 deeper.size(), candidates.size(), skipped, final_cutoff, 100.0 * (1.0 - S.depth_gap), live_best);
        depth_gate = Json::object();
        depth_gate.set("gap", Json::number(S.depth_gap));
        depth_gate.set("candidates", Json::integer((long long)candidates.size()));
        depth_gate.set("ran", Json::integer((long long)deeper.size()));
        depth_gate.set("skipped", Json::integer((long long)skipped));
        depth_gate.set("cutoff", Json::number(final_cutoff));
        depth_gate.set("live_best", Json::number(live_best));
        if (!deeper.empty()) {
            Json extra = Json::object();
            extra.set("completed", Json::integer((long long)deeper.size()));
            extra.set("searches", Json::integer((long long)deeper.size()));
            extra.set("candidates", Json::integer((long long)candidates.size()));
            extra.set("skipped", Json::integer((long long)skipped));
            run_.status("depth", extra);
            if (RunProgress *ui = run_.progress()) {
                const char *metric = S.lattice.empty() ? "screen MurphyE" : "screen band score";
                if (screen_leader_ > 0)
                    ui->update(RunProgress::pipeline, "Stage 3 depth", true, "%zu/%zu families, best %s %.6g",
                               deeper.size(), deeper.size(), metric, screen_leader_);
                else
                    ui->update(RunProgress::pipeline, "Stage 3 depth", true, "%zu/%zu families", deeper.size(),
                               deeper.size());
                ui->finish(RunProgress::pipeline);
            }
        }
        if (!depth_rows.empty()) {
            for (Json &r : score("depth", depth_rows, false, S.params, !S.lattice.empty()))
                ranked.push_back(std::move(r));
        }
    } else {
        deeper = leading_searches(ranked, seeds, S.depth_seeds);
        if (!deeper.empty()) {
            for (Json &r : score("depth", search(deeper, "depth", S.depth_maxcells, false, true, ""), false, S.params,
                                 !S.lattice.empty()))
                ranked.push_back(std::move(r));
        }
    }
    std::vector<Json> finalists = unique_rows(sorted_by_score(ranked));
    if ((long long)finalists.size() > S.finalists)
        finalists.resize((size_t)S.finalists);
    const std::vector<Seed> accurate = leading_searches(ranked, seeds, S.murphy_seeds);
    std::set<std::string> deep_names;
    for (const Seed &s : deeper)
        deep_names.insert(s.search);
    for (const bool from_depth : {false, true}) {
        std::vector<Seed> selected;
        for (const Seed &s : accurate)
            if (deep_names.count(s.search) == (size_t)from_depth)
                selected.push_back(s);
        if (selected.empty())
            continue;
        for (Json &r : search(selected, "murphy", from_depth ? S.depth_maxcells : S.maxcells, true, false,
                              from_depth ? "depth" : "breadth"))
            finalists.push_back(std::move(r));
    }
    export_results(seeds.size(), validate_finalists(finalists), depth_gate);
}

void usage(FILE *f)
{
    fprintf(f, "usage: polyselect ropt --run-dir DIR --params job:LPBR,LPBA,I,QMIN [options]\n%s", kPipelineUsage);
}

} // namespace

const char *const kPipelineUsage =
    "  [--lattice LOGI,J --qband QMIN,QMAX,NQ] [--extract N] [--resopt-effort E] [--seeds N] [--budget B]\n"
    "  [--maxcells C] [--depth-maxcells C] [--depth-seeds N] [--depth-gap G] [--murphy-seeds N] [--rerank N]\n"
    "  [--murphy-rerank N] [--keep N] [--score-top N] [--finalists N] [--maxlines N] [--umax U]\n"
    "  [--workers 1|2] [--ropt-threads N] [--sopt-threads N] [--score-threads N] [--dev N] [--launch L]\n"
    "  [--slice S] [--cpu] [--murphy-check] [--allow-other-build]\n";

int parse_pipeline_arg(int argc, char **argv, int &i, Settings &s, Exec &x, std::set<std::string> &given,
                       const char *cmd)
{
    const std::string a = argv[i];
    const bool has = i + 1 < argc;
    if (a.compare(0, 2, "--") == 0 && has) {
        std::string key = a.substr(2);
        std::replace(key.begin(), key.end(), '-', '_');
        for (const SettingField &f : setting_fields(s)) {
            if (key != f.name)
                continue;
            const char *v = argv[i + 1];
            char *end;
            if (f.kind == SettingField::Str) {
                int log_i;
                long j;
                double qmin;
                if (*v && ((key == "lattice" && !parse_lattice(v, log_i, j)) ||
                           (key == "qband" && !parse_qband(v, qmin)))) {
                    diagnostic("%s: invalid %s '%s' (expected %s)\n", cmd, a.c_str(), v,
                               key == "lattice" ? "LOGI,J" : "QMIN,QMAX,POINTS");
                    return -1;
                }
                *static_cast<std::string *>(f.ptr) = v;
            } else if (f.kind == SettingField::Int) {
                errno = 0;
                const long long n = strtoll(v, &end, 10);
                if (end == v || *end || errno) {
                    diagnostic("%s: %s needs an integer\n", cmd, a.c_str());
                    return -1;
                }
                *static_cast<long long *>(f.ptr) = n;
            } else {
                const double d = strtod(v, &end);
                if (end == v || *end) {
                    diagnostic("%s: %s needs a number\n", cmd, a.c_str());
                    return -1;
                }
                *static_cast<double *>(f.ptr) = d;
            }
            given.insert(f.name);
            i++;
            return 1;
        }
    }
    if (a == "--workers" && has)
        x.workers = atoi(argv[++i]);
    else if (a == "--ropt-threads" && has)
        x.ropt_threads = atoi(argv[++i]);
    else if (a == "--sopt-threads" && has)
        x.sopt_threads = atoi(argv[++i]);
    else if (a == "--score-threads" && has)
        x.score_threads = atoi(argv[++i]);
    else if (a == "--dev" && has)
        x.dev = atoi(argv[++i]);
    else if (a == "--launch" && has)
        x.launch = atoi(argv[++i]);
    else if (a == "--slice" && has)
        x.slice = atof(argv[++i]);
    else if (a == "--cpu")
        x.cpu = true;
    else if (a == "--murphy-check")
        x.murphy_check = true;
    else if (a == "--allow-other-build")
        x.allow_other_build = true;
    else
        return 0;
    return 1;
}

void inherit_pipeline_settings(RunDir &run, Settings &s, const std::set<std::string> &given)
{
    struct stat st;
    if (stat(run.path("settings.json").c_str(), &st))
        return;
    inherit_pipeline_settings(Json::parse(read_file(run.path("settings.json"))), s, given);
}

void inherit_pipeline_settings(const Json &saved, Settings &s, const std::set<std::string> &given,
                              bool numeric_defaults)
{
    for (const SettingField &f : setting_fields(s)) {
        if (given.count(f.name) || (f.optional && !saved.has(f.name)) ||
            (numeric_defaults && (f.kind == SettingField::Str || !saved.has(f.name))))
            continue;
        /* CLI --depth-seeds 0 suppresses inheriting depth_gap from both a search tier
           (where depth is cleanly disabled) and a saved run (so resume reports
           "settings differ" with exit 1 instead of an unrelated --depth-gap error) */
        if (strcmp(f.name, "depth_gap") == 0 && s.depth_seeds == 0 && given.count("depth_seeds"))
            continue;
        const Json &v = saved.at(f.name);
        if (f.kind == SettingField::Str)
            *static_cast<std::string *>(f.ptr) = v.as_string();
        else if (f.kind == SettingField::Int)
            *static_cast<long long *>(f.ptr) = v.as_int();
        else
            *static_cast<double *>(f.ptr) = v.as_double();
    }
}

void check_pipeline_signature(const RunDir &run, const Json &sig)
{
    const std::string marker = run.path("checkpoints/pipeline_settings.json");
    struct stat st;
    if (!stat(marker.c_str(), &st)) {
        const Json rec = Json::parse(read_file(marker));
        if (rec.at("signature") != sig)
            throw RunError("search or scoring settings changed; use a new run directory (saved in " +
                           run.path("settings.json") + ")");
    }
}

void pipeline_settings_step(RunDir &run, const Settings &s, const std::string &policy)
{
    const Json sig = pipeline_settings_json(s, policy);
    check_pipeline_signature(run, sig);
    if (run.done("pipeline_settings", sig, {"settings.json"}))
        return;
    run.write_partial("settings.json", sig.dump() + "\n");
    run.commit("pipeline_settings", sig, {"settings.json"}, 0);
}

void run_pipeline(RunDir &run, const Settings &s, const Exec &x, const std::string &policy, PipelineInput input)
{
    Pipeline(run, s, x, policy, input).run();
}

msieve839::Analysis tracker_analysis(const Json &winner)
{
    const PolyPair p = poly_pair(winner.at("poly"));
    return msieve839::best_skew(p.f, p.g);
}

std::string best_poly_comment(const Json &winner, const std::string &params, const std::string &lattice,
                              const std::string &qband, const msieve839::Analysis &a)
{
    const PolyPair p = poly_pair(winner.at("poly"));
    std::string head = "# C" + std::to_string(p.n.str().size());
    const std::string murphy = fmt_g("%.7g", winner.at("murphy").as_double());
    if (!lattice.empty())
        head += " window " + fmt_g("%.7g", winner.at("score").as_double()) + " MurphyE " + murphy +
                " (lattice band model, " + params + ", lattice " + lattice + ", qband " + qband + ")";
    else
        head += " MurphyE " + murphy + " (" + params + ")";
    char buf[256];
    snprintf(buf, sizeof buf,
             "# norm %e alpha %f e %.8e rroots %u (msieve SVN 839 at its best skew, %.2f: the aliquot "
             "tracker's skewopt)\n",
             a.norm, a.alpha, a.e, a.rroots, a.skew);
    return head + "\n" + buf;
}

namespace {

const char *const kAnnotateUsage =
    "usage: polyselect annotate --run-dir DIR\n"
    "  Write best.poly's opening comment (C<digits>, the window score and MurphyE, msieve's E at\n"
    "  its best skew) into the results of a run exported before polyselect wrote it, from its\n"
    "  summary.json, and print it. The polynomial lines are unchanged.\n";

} // namespace

int cmd_annotate(int argc, char **argv)
{
    std::string dir;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--run-dir" && i + 1 < argc) {
            dir = argv[++i];
        } else if (a == "-h" || a == "--help") {
            printf("%s", kAnnotateUsage);
            return 0;
        } else {
            fprintf(stderr, "polyselect annotate: bad argument '%s'\n%s", a.c_str(), kAnnotateUsage);
            return 2;
        }
    }
    if (dir.empty()) {
        fprintf(stderr, "polyselect annotate: need --run-dir\n%s", kAnnotateUsage);
        return 2;
    }
    try {
        RunDir run(dir);
        const Json summary = Json::parse(read_file(run.path("results/summary.json")));
        const Json &winner = summary.at("winner");
        const Json &st = summary.at("settings");
        auto setting = [&](const char *key) {
            const Json *v = st.find(key);
            return v && !v->is_null() ? v->as_string() : std::string();
        };
        /* the polynomial without its comment lines, which must be the winner's */
        const std::string old = read_file(run.path("results/best.poly"));
        std::string body;
        for (size_t at = 0; at < old.size();) {
            size_t end = old.find('\n', at);
            end = end == std::string::npos ? old.size() : end + 1;
            if (old[at] != '#')
                body += old.substr(at, end - at);
            at = end;
        }
        /* skew after n since 2026-12-02; runs exported before have it last */
        if (body != export_poly_text(winner.at("poly")) && body != cado_poly_text(winner.at("poly")))
            throw RunError(run.path("results/best.poly") + " isn't summary.json's winner");
        const std::string comment = best_poly_comment(winner, setting("params"), setting("lattice"),
                                                      setting("qband"), tracker_analysis(winner));
        run.write_atomic("results/best.poly", comment + body);
        fputs(comment.c_str(), stdout);
        return 0;
    } catch (const RunError &e) {
        fprintf(stderr, "polyselect annotate: %s\n", e.what());
        return 1;
    } catch (const std::exception &e) {
        fprintf(stderr, "polyselect annotate: %s\n", e.what());
        return 2;
    }
}

int cmd_ropt(int argc, char **argv)
{
    Settings s;
    Exec x;
    std::set<std::string> given;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            usage(stdout);
            return 0;
        }
        if (a == "--run-dir" && i + 1 < argc) {
            x.run_dir = argv[++i];
            continue;
        }
        const int r = parse_pipeline_arg(argc, argv, i, s, x, given, "polyselect ropt");
        if (r < 0)
            return 2;
        if (r == 0) {
            fprintf(stderr, "polyselect ropt: bad argument '%s'\n", argv[i]);
            usage(stderr);
            return 2;
        }
    }
    if (x.run_dir.empty()) {
        fprintf(stderr, "polyselect ropt: need --run-dir\n");
        usage(stderr);
        return 2;
    }
    try {
        RunDir run(x.run_dir);
        try {
            /* the import's policy */
            const std::string policy = check_run_config(run, "", source_hash(), x.allow_other_build);
            /* a continuation inherits the run's settings; explicit ones must agree */
            inherit_pipeline_settings(run, s, given);
            const std::string bad = check_pipeline_settings(s, x);
            if (!bad.empty()) {
                fprintf(stderr, "polyselect ropt: %s\n", bad.c_str());
                return 2;
            }
            run_pipeline(run, s, x, policy, PipelineInput::Import);
            return 0;
        } catch (const std::exception &e) {
            Json extra = Json::object();
            extra.set("error", Json::string(e.what()));
            try {
                run.status("failed", extra);
            } catch (const std::exception &) {
            }
            throw;
        }
    } catch (const RunError &e) {
        fprintf(stderr, "polyselect ropt: %s\n", e.what());
        return 1;
    } catch (const std::exception &e) {
        fprintf(stderr, "polyselect ropt: %s\n", e.what());
        return 2;
    }
}

} // namespace ps

#include "driver/run_defaults.h"

#include <cmath>
#include <filesystem>

namespace ps {
namespace {

namespace fs = std::filesystem;

Json load(const fs::path &path)
{
    std::string contents;
    try {
        contents = read_file(path.string());
    } catch (const std::runtime_error &e) {
        throw RunError(e.what()); // read_file includes the path
    }
    try {
        return Json::parse(contents);
    } catch (const std::exception &e) {
        throw RunError(path.string() + ": " + e.what());
    }
}

const Json &tier(const Json &table, size_t digits)
{
    const Json *selected = nullptr;
    long long previous = 0;
    for (const auto &row : table.items()) {
        const long long last = row.at("through_digits").as_int();
        if (last <= previous)
            throw RunError("through_digits must be positive and strictly increasing");
        if (!selected && digits <= static_cast<size_t>(last))
            selected = &row;
        previous = last;
    }
    if (!selected)
        throw RunError("no size tier covers C" + std::to_string(digits));
    return *selected;
}

long long positive(const Json &row, const char *key)
{
    const long long v = row.at(key).as_int();
    if (v < 1)
        throw RunError(std::string(key) + " must be a positive integer");
    return v;
}

void search_defaults(const Json &row, Stage1Args &a)
{
    if (a.coeff_list.empty()) {
        if (a.coeff_mult < 0) {
            a.coeff_mult = positive(row, "coeff_mult");
            if (a.coeff_mult > 0xffffffffLL)
                throw RunError("coeff_mult exceeds 4294967295");
            Mpz maximum;
            if (a.min_coeff.empty() && maximum.set_str(a.max_coeff) && maximum.sign() > 0 &&
                mpz_cmp_ui(maximum.get(), a.coeff_mult) < 0)
                throw RunError("--max-coeff " + maximum.str() + " is below the first coefficient (coeff_mult = " +
                               std::to_string(a.coeff_mult) + ")");
        }
        if (a.min_coeff.empty())
            a.min_coeff = std::to_string(a.coeff_mult);
    }
    if (a.num_polys < 0)
        a.num_polys = positive(row, "num_polys");
    if (a.qmax < 0) {
        a.qmax = positive(row, "stage1_qmax");
        if (a.qmax > kStage1QLimit)
            throw RunError("stage1_qmax exceeds the stage 1 limit");
        if (a.qmin > a.qmax)
            throw RunError("--qmin " + std::to_string(a.qmin) + " exceeds stage1_qmax " + std::to_string(a.qmax) +
                           (a.qmax == 0xffffffffLL ? " (2^32 - 1)" : "") + "; supply --qmax to search higher");
    }
    if (a.p_scale == 0) {
        if (const Json *v = row.find("p_scale")) {
            const double ps = v->as_double();
            if (!s1::is_valid_p_scale(ps))
                throw RunError("p_scale must be finite and in (1, 1000]");
            a.p_scale = ps;
        }
    }
    if (a.p_max_mult < 0) {
        if (const Json *v = row.find("p_max_mult")) {
            const long long pm = v->as_int();
            if (!s1::is_valid_p_max_mult(pm))
                throw RunError("p_max_mult must be from 1 to 1024");
            a.p_max_mult = pm;
        }
    }
    /* Offset planes per progression. A tier that slices must pin this: with the automatic
       expansion only a search_coefficient call's tail batch gets extra planes, so slicing
       would change the hit set (measurements/20270101_slice_parity/). Stage 1 refuses the
       pair rather than pinning silently, so a tier naming q_slices names aprog too. */
    if (a.aprog < 0) {
        if (const Json *v = row.find("aprog")) {
            const long long ap = v->as_int();
            if (ap < 1 || ap > 5)
                throw RunError("aprog must be from 1 to 5");
            a.aprog = ap;
        }
    }
    /* Sub-coefficient work units: slices of each coefficient's special-q window, so the
       run can stop partway through one (STANDALONE_PLAN.md, M8 Piece 1). */
    if (a.q_slices < 0) {
        if (const Json *v = row.find("q_slices")) {
            const long long qs = v->as_int();
            if (!s1::is_valid_q_slices(qs))
                throw RunError("q_slices must be from 1 to 1024");
            a.q_slices = qs;
        }
    }
}

void sieve_defaults(const Json &row, PipelineSettings &s, const std::set<std::string> &given)
{
    if (!given.count("lattice"))
        s.lattice = std::to_string(positive(row, "logI")) + "," + std::to_string(positive(row, "J"));
    if (!given.count("qband"))
        s.qband = std::to_string(positive(row, "qmin")) + "," + std::to_string(positive(row, "qmax")) +
                  "," + std::to_string(positive(row, "points"));
    if (given.count("params"))
        return;

    int log_i;
    long j;
    double qmin;
    if (!parse_lattice(s.lattice, log_i, j))
        throw RunError("invalid logI or J in sieve tier");
    if (!parse_qband(s.qband, qmin))
        throw RunError("invalid qmin, qmax or points in sieve tier");
    // score_bounds uses 2^(2I-1) * qmin. Match the actual rectangle, including half-step I.
    const double effective_i = (log_i + std::log2(static_cast<double>(j)) + 1) / 2;
    char params[128];
    snprintf(params, sizeof params, "job:%lld,%lld,%.17g,%.17g",
             positive(row, "lpbr"), positive(row, "lpba"), effective_i, qmin);
    s.params = params;
}

} // namespace

Json number_run_settings(const std::string &dir, const std::string &defaults, Stage1Args a,
                         PipelineSettings &s, const PipelineExec &x, const std::set<std::string> &given)
{
    a.require_explicit_qmax(); // An absolute window can only be requested with a command-line cap.
    const fs::path root(dir), snapshot = root / "selection.json";
    const bool resumed = fs::exists(snapshot);
    Json selection = resumed ? load(snapshot) : Json::object();
    Json stage1, pipeline;
    if (resumed) {
        stage1 = selection.at("stage1");
        pipeline = selection.at("pipeline");
        if (a.n.empty()) // 'run --run-dir DIR' can also resume a positional run
            a.n = stage1.at("n").number_text();
    } else {
        // An explicit 'run' started before this entry point has these files only.
        if (fs::exists(root / "stage1/settings.json"))
            stage1 = load(root / "stage1/settings.json");
        if (fs::exists(root / "settings.json"))
            pipeline = load(root / "settings.json");
    }
    if (!pipeline.is_null()) {
        require_run_policy(pipeline.at("policy").as_string(), kCanonicalV1);
        inherit_pipeline_settings(pipeline, s, given);
    }

    if (stage1.is_null() || pipeline.is_null()) {
        const bool murphy_only = (given.count("lattice") && s.lattice.empty()) ||
                                 (given.count("qband") && s.qband.empty());
        if (pipeline.is_null() && murphy_only && !given.count("params"))
            throw std::invalid_argument("an empty --lattice or --qband requires explicit --params for MurphyE scoring");
        const fs::path file = defaults.empty()
            ? fs::read_symlink("/proc/self/exe").parent_path() / "polyselect-defaults.json"
            : fs::path(defaults);
        const Json config = load(file);
        std::string context = "search";
        try {
            const Json &search = tier(config.at("search"), a.n.size());
            context = "search tier through C" + search.at("through_digits").number_text();
            selection.set("source", Json::string(fs::canonical(file).string()));
            if (const Json *ref = search.find("reference"))
                selection.set("reference", Json::string(ref->as_string()));
            if (stage1.is_null())
                search_defaults(search, a);
            if (pipeline.is_null()) {
                inherit_pipeline_settings(search, s, given, true);
                const std::string bad = check_funnel_settings(s, given);
                if (!bad.empty())
                    throw RunError(bad);
                if (!murphy_only) {
                    context = "sieve";
                    const Json &sieve = tier(config.at("sieve"), a.n.size());
                    context = "sieve tier through C" + sieve.at("through_digits").number_text();
                    sieve_defaults(sieve, s, given);
                }
            }
        } catch (const std::exception &e) {
            throw RunError(file.string() + " (" + context + "): " + e.what());
        }
    } else if (!resumed) {
        selection.set("source", Json::string("saved run settings"));
    }
    const std::string bad = check_pipeline_settings(s, x);
    if (!bad.empty())
        throw std::invalid_argument(bad);
    const Json effective = pipeline_settings_json(s, kCanonicalV1);
    if (!pipeline.is_null() && pipeline != effective)
        throw RunError("scoring or search settings differ from this run; use another --run-dir");
    selection.set("stage1", number_stage1_settings(a, stage1.is_null() ? nullptr : &stage1));
    selection.set("pipeline", effective);
    return selection;
}

void print_number_settings(FILE *out, const std::string &dir, const Json &settings)
{
    const Json &stage1 = settings.at("stage1"), &pipeline = settings.at("pipeline");
    const Json &c = stage1.at("coefficients"), &q = stage1.at("audit");
    std::string coeffs;
    if (const Json *list = c.find("list")) {
        const auto &values = list->items();
        coeffs = values.size() == 1 ? values.front().number_text() : "list of " + std::to_string(values.size());
    } else {
        coeffs = c.at("min").number_text() + ".." + c.at("max").number_text();
        if (c.at("multiplier").as_int())
            coeffs += ", multiplier " + c.at("multiplier").number_text();
    }
    /* The granularity the run commits, stops and resumes at. Printed whether or not there
       is a hit target: slicing costs per-slice setup (about 6.2 s at C217) and changes
       where a resume picks up even on a full coefficient range. */
    const Json *slices = q.find("q_slices");
    const std::string grain = slices ? slices->number_text() + " slices a coefficient"
                                     : "whole coefficients";
    const std::string stop = (stage1.at("num_polys").as_int() == 0 ? "full coefficient range"
                                                                   : "hit target " +
                                  stage1.at("num_polys").number_text()) +
                             " (" + grain + ")";
    const bool absolute = q.has("qmax_absolute") || q.has("bound");
    const std::string &top = q.at(q.has("qmax_absolute") ? "qmax_absolute" : "qmax").number_text();
    fprintf(out, "C%zu  run directory %s\n", stage1.at("n").number_text().size(), dir.c_str());
    const fs::path snapshot = fs::path(dir) / "selection.json";
    if (fs::exists(snapshot))
        fprintf(out, "Saved settings %s\n", snapshot.c_str());
    fprintf(out, "Settings source %s\n", settings.at("source").as_string().c_str());
    std::string prog;
    if (const Json *p = stage1.find("progression"))
        prog = ", p mult " + p->at("p_max_mult").number_text() + " scale " + p->at("p_scale").number_text();
    const bool quarter = q.has("aprog_quarter");
    if (q.at(quarter ? "aprog_quarter" : "aprog").as_int())
        prog += ", aprog " + q.at(quarter ? "aprog_quarter" : "aprog").number_text() +
                (quarter ? " (quarter window)" : "");
    fprintf(out, "Stage 1: a_d %s, q %s..%s (%s)%s, %s\n",
            coeffs.c_str(), q.at("qmin").number_text().c_str(), top.c_str(),
            absolute ? "absolute" : "also bounded per coefficient", prog.c_str(), stop.c_str());
    /* the Murphy phase's cell count only when it has one of its own (murphy_rerank),
       and the depth gap cutoff only when depth is enabled with one (depth_gap) */
    std::string depth_desc;
    const long long depth_seeds = pipeline.at("depth_seeds").as_int();
    if (depth_seeds > 0) {
        if (const Json *g = pipeline.find("depth_gap")) {
            char buf[64];
            snprintf(buf, sizeof buf, "up to %lld depth families (gap %.4g%%)", depth_seeds, g->as_double() * 100.0);
            depth_desc = buf;
        }
    }
    if (depth_desc.empty())
        depth_desc = std::to_string(depth_seeds) + " depth families";
    std::string cells;
    if (const Json *n = pipeline.find("murphy_rerank"))
        cells = " of " + n->number_text() + " cells";
    fprintf(out, "Funnel: %lld effort-%lld inputs, %lld parents, %s, %lld Murphy families%s\n",
            pipeline.at("extract").as_int(), pipeline.at("resopt_effort").as_int(), pipeline.at("seeds").as_int(),
            depth_desc.c_str(), pipeline.at("murphy_seeds").as_int(), cells.c_str());
    fprintf(out, "Sieve scoring: --params %s", pipeline.at("params").as_string().c_str());
    if (!pipeline.at("lattice").as_string().empty())
        fprintf(out, "  --lattice %s  --qband %s",
                pipeline.at("lattice").as_string().c_str(), pipeline.at("qband").as_string().c_str());
    fputc('\n', out);
    if (const Json *ref = settings.find("reference"))
        fprintf(out, "Reference: %s\n", ref->as_string().c_str());
}

} // namespace ps

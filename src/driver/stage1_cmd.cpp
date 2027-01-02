/* polyselect stage1: msieve's GPU stage 1 (-np1 with the Gerbicz engine, as the user
 * runs it with -nps) into a run directory.
 *
 *   polyselect stage1 --run-dir DIR [--policy P] [--n N] [--min-coeff A] [--max-coeff B]
 *                     [--coeff-mult M | --coeff-list FILE] [--num-polys K]
 *                     [--stage1-norm X] [--qmin Q] [--qmax Q] [--no-q-bound] [--aprog K] [--dev N]
 *                     [--checkpoint-batches N] [--cpu-reference] [--allow-other-build]
 *
 * The work unit is one leading coefficient a_d; the run's sequence of them is fixed by
 * its settings (stage1/settings.json, written by the first run; a rerun resumes and
 * must not change them): msieve's a_d sieve over [min, max] with its multiplier (60
 * from 121 to 200 digits), or the coefficients of a list file in its order. Each
 * finished unit goes into stage1/hits.log (src/stage1/hitlog.h) as one fsynced block.
 * A rerun continues with the units the log doesn't have, including any saved prefix
 * of the next unit (stage1/in-progress.log). --checkpoint-batches controls how
 * often that prefix is saved. --num-polys K stops at the
 * first unit at which the published total reaches K, and later units are never
 * published. Like msieve's num_polys= it ends the search at a target count, but it
 * counts the polynomials written (msieve counts valid collisions, including those
 * stage 2's |c3| filter then drops), and its stop doesn't depend on timing.
 *
 * When the sequence is done (or stopped), stage1/hits.ms holds every published hit in
 * msieve's .ms format, units in sequence order and each unit's polynomials in bytewise
 * order of their text, and stage1/summary.json the counts; polyselect import takes
 * hits.ms. --qmin/--qmax/--aprog are msieve-s's stage1_qmin/qmax/aprog audit controls,
 * which bound the work for tests and parity slices. A --qmax above 2^32 - 1 also lifts
 * msieve's 2^32 - 1 clamp on special-q up to it (64-bit special-q, this project's; the
 * coefficient's size formula still bounds it). --no-q-bound (this project's) makes an
 * explicit --qmax absolute: each coefficient searches the whole window, past the size
 * formula's bound too; the run's settings record it by naming the window's top
 * "qmax_absolute" in "audit" in place of "qmax", so a build from before the flag, which
 * would apply the bound, refuses the run (even with --allow-other-build) instead of
 * searching less than its window. The default, the formula's bound, writes "qmax" as
 * before. --cpu-reference runs the exact host reference instead of the GPU (for tests;
 * slow). --policy names the ordering policy of a run directory this starts (stage 1
 * itself doesn't depend on it; polyselect import then ranks by it).
 *
 * Ctrl-C once finishes the coefficient in progress. Twice stops at the next batch
 * and saves the checked prefix if checkpoint writes are enabled. With writes
 * disabled, a rerun can use only a previously saved prefix. Exit status 0 when the
 * sequence is done, 3 when interrupted (rerun to continue), 1 for a problem with the
 * input or the run, 2 for a GPU or I/O failure. */
#include <signal.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "core/sha256.h"
#include "core/diagnostic.h"
#include "driver/build_info.h"
#include "driver/commands.h"
#include "driver/json.h"
#include "driver/progress.h"
#include "driver/rundir.h"
#include "driver/stage1_run.h"
#include "stage1/coeff.h"
#include "stage1/hitlog.h"
#include "stage1/partial.h"
#include "stage1/search.h"
#include "stage1/stage1_gpu.h"

namespace {

/* The cooperative filter's record geometry for the coefficient's log line. Only that filter
   has a record geometry: the packed path walks the batch itself, so on a run that never ran
   the cooperative one there is nothing to report, and saying "slices 1" there would read as
   "slicing did not engage" when the concept does not apply at all. Hence the explicit n/a,
   which is also what a lane that gave the filter up for the whole coefficient prints.
   `slices` is 1 << slice_bits, since the field is a shift: 1 means one pass over each key,
   and anything above it means the filter is making that many passes over every key. */
std::string filter_geometry(const ps::s1::BatchStats &e)
{
    if (!e.filter_record_size)
        return "record n/a (no cooperative-filter batch)";
    char buf[128];
    std::snprintf(buf, sizeof buf, "record %u entries, slices %u, chunk %u", e.filter_record_size,
                  1u << e.filter_slice_bits, e.filter_chunk_records);
    return buf;
}

} // namespace

namespace ps {

std::atomic<int> g_stage1_interrupts{0};
std::atomic<bool> g_stage1_hard_stop{false};

const char *const kStage1Usage =
    "  [--n N] [--min-coeff A] [--max-coeff B] [--coeff-mult M | --coeff-list FILE] [--num-polys K]\n"
    "  [--stage1-norm X] [--qmin Q] [--qmax Q] [--no-q-bound] [--aprog K] [--dev N] [--lanes K]\n"
    "  [--q-slices S (1..1024; sub-coefficient units, needs --aprog)]\n"
    "  [--p-scale X (1..1000)] [--p-max-mult M (1..1024)]\n"
    "  [--offset-alpha 0.50|0.25 (requires --aprog 1)]\n"
    "  [--gpu-wait poll|block] [--checkpoint-batches N (default 4096, 0 skips checkpoint writes)]\n"
    "  [--packed-filter (the pre-2026-12-22 selection pass: same hits, about 1.19-1.32x slower)]\n";

namespace {

void usage(FILE *f)
{
    fprintf(f, "usage: polyselect stage1 --run-dir DIR [--policy legacy-v1|canonical-v1]\n%s"
               "  [--cpu-reference] [--allow-other-build]\n",
            kStage1Usage);
}

extern "C" void on_sigint(int)
{
    const int n = ++g_stage1_interrupts;
    if (n >= 2)
        g_stage1_hard_stop = true;
    if (n >= 3)
        signal(SIGINT, SIG_DFL);
}

/* the longest decimal integer at the start of s, after blanks (gmp_sscanf's "%Zd") */
bool leading_integer(const std::string &s, Mpz &out)
{
    size_t i = 0;
    while (i < s.size() && isspace((unsigned char)s[i]))
        i++;
    size_t j = i;
    if (j < s.size() && (s[j] == '-' || s[j] == '+'))
        j++;
    const size_t d = j;
    while (j < s.size() && isdigit((unsigned char)s[j]))
        j++;
    if (j == d)
        return false;
    return out.set_str(s.substr(i, j - i));
}

bool parse_integer(const std::string &s, Mpz &out)
{
    return !s.empty() && out.set_str(s);
}

std::string time_stamp()
{
    const time_t now = time(nullptr);
    struct tm tm;
    localtime_r(&now, &tm);
    char buf[32];
    strftime(buf, sizeof buf, "%Y-%m-%d %H:%M:%S", &tm);
    return buf;
}

/* the run's settings: stage1/settings.json, fixed by the first run */
Json make_settings(const Stage1Args &a, Mpz &n, double &norm, const Json *inherited_coeffs = nullptr)
{
    a.require_explicit_qmax();
    if (a.offset_alpha_percent >= 0 && a.aprog != 1)
        throw RunError("--offset-alpha requires --aprog 1");
    if (!parse_integer(a.n, n) || mpz_sgn(n.get()) <= 0)
        throw RunError("--n must be a positive integer");
    const size_t digits = mpz_sizeinbase(n.get(), 10);
    norm = 0;
    if (!a.stage1_norm.empty()) {
        char *end = nullptr;
        norm = strtod(a.stage1_norm.c_str(), &end);
        if (*end || !(norm > 0) || !std::isfinite(norm))
            throw RunError("--stage1-norm must be a positive number");
    } else {
        norm = s1::default_stage1_norm(n);
        if (norm == 0)
            throw RunError("no default stage 1 norm for a " + std::to_string(digits) +
                           "-digit n (msieve's table covers 100 to 220 digits); give --stage1-norm");
    }
    Json s = Json::object();
    s.set("n", Json::integer(n));
    s.set("degree", Json::integer((long long)s1::kDegree));
    s.set("stage1_norm", Json::number(norm));
    Json coeffs = Json::object();
    if (inherited_coeffs) {
        coeffs = *inherited_coeffs;
    } else if (!a.coeff_list.empty()) {
        if (!a.min_coeff.empty() || !a.max_coeff.empty() || a.coeff_mult >= 0)
            throw RunError("--coeff-list replaces --min-coeff, --max-coeff and --coeff-mult");
        std::ifstream in(a.coeff_list);
        if (!in)
            throw RunError(a.coeff_list + ": can't open");
        Json list = Json::array();
        for (std::string line; std::getline(in, line);) {
            Mpz v;
            if (line.empty() || line[0] == '\r' || !leading_integer(line, v))
                continue;
            if (mpz_sgn(v.get()) <= 0)
                throw RunError(a.coeff_list + ": coefficient " + v.str() + " isn't a positive integer");
            list.push(Json::integer(v));
        }
        if (list.items().empty())
            throw RunError(a.coeff_list + ": no coefficients");
        coeffs.set("list", list);
    } else {
        if (a.coeff_mult == 0 || a.coeff_mult > 0xffffffffLL)
            throw RunError("--coeff-mult must be from 1 to 4294967295");
        Mpz lo, hi;
        if (a.min_coeff.empty())
            mpz_set_ui(lo.get(), 1);
        else if (!parse_integer(a.min_coeff, lo) || mpz_sgn(lo.get()) <= 0)
            throw RunError("--min-coeff must be a positive integer");
        if (a.max_coeff.empty())
            mpz_set_d(hi.get(), pow(mpz_get_d(n.get()), 1.0 / (double)(s1::kDegree * (s1::kDegree - 1))) / 3.0);
        else if (!parse_integer(a.max_coeff, hi) || mpz_sgn(hi.get()) <= 0)
            throw RunError("--max-coeff must be a positive integer");
        if (mpz_cmp(lo.get(), hi.get()) > 0)
            throw RunError("maximum coefficient " + hi.str() + " is below the effective minimum " + lo.str());
        coeffs.set("min", Json::integer(lo));
        coeffs.set("max", Json::integer(hi));
        coeffs.set("multiplier", Json::integer(a.coeff_mult > 0 ? a.coeff_mult : 0));
    }
    s.set("coefficients", coeffs);
    s.set("num_polys", Json::integer(a.num_polys > 0 ? a.num_polys : 0));
    Json q = Json::object();
    const long long qmin = a.qmin > 0 ? a.qmin : 1, qmax = a.qmax > 0 ? a.qmax : 0xffffffffLL;
    /* an empty window would commit every unit with no hits, for good */
    if (qmin > qmax)
        throw RunError("--qmin " + std::to_string(qmin) + " is above --qmax " + std::to_string(qmax) +
                       (a.qmax > 0 ? "" : " (msieve's 2^32 - 1: a window above it needs --qmax)"));
    q.set("qmin", Json::integer(qmin));
    /* without the bound the top is named qmax_absolute, a key older builds don't read: they
       stop at a missing "qmax" rather than apply the bound to the units left. The default
       writes "qmax", so older runs' settings stand */
    q.set(a.no_q_bound ? "qmax_absolute" : "qmax", Json::integer(qmax));
    /* Replace the required aprog key for the quarter window so older builds
       fail closed even with --allow-other-build. */
    q.set(a.offset_alpha_percent == 25 ? "aprog_quarter" : "aprog", Json::integer(a.aprog > 0 ? a.aprog : 0));
    /* Sub-coefficient units. Recorded only above 1, so a run that does not slice keeps the
       settings -- and so the checkpoint identity -- it had before this setting existed.
       A sliced search must pin aprog: with the automatic expansion only a batch below a
       third of the batch size gets extra offset planes, and that is the tail, one per
       search_coefficient call, so slicing gives each slice its own and the hit set becomes
       a function of the partition (measurements/20270101_slice_parity/). Refused rather
       than pinned silently: on the jobs slicing is for, quietly changing the offsets
       searched is a quality change nobody asked for. */
    const long long q_slices = a.q_slices > 0 ? a.q_slices : 1;
    if (!s1::is_valid_q_slices(q_slices))
        throw RunError("--q-slices must be from 1 to 1024");
    if (q_slices > 1) {
        if (a.aprog <= 0)
            throw RunError("--q-slices above 1 needs an explicit --aprog: with the automatic offset planes a "
                           "sliced search does not find the same hits as an unsliced one "
                           "(measurements/20270101_slice_parity/)");
        q.set("q_slices", Json::integer(q_slices));
    }
    s.set("audit", q);
    Json batch = Json::object();
    s1::SearchOptions dflt;
    batch.set("entries32", Json::integer((long long)dflt.max_entries32));
    batch.set("entries64", Json::integer((long long)dflt.max_entries64));
    s.set("batch", batch);
    /* Record non-msieve progression range values in settings.json so they enter the
       checkpoint identity and archived runs remain traceable, while keeping msieve
       64 / 2.4 settings byte-identical to pre-existing runs even if defaults later move. */
    const double p_scale = a.p_scale > 0 ? a.p_scale : s1::compiled_p_scale();
    const long long p_max_mult = a.p_max_mult >= 0 ? a.p_max_mult : (long long)s1::compiled_p_max_mult();
    if (!s1::is_valid_p_scale(p_scale))
        throw RunError("p_scale must be finite and in (1, 1000]");
    if (!s1::is_valid_p_max_mult(p_max_mult))
        throw RunError("p_max_mult must be from 1 to 1024");
    if (p_scale != s1::kMsievePScale || (uint32_t)p_max_mult != s1::kMsievePMaxMult) {
        Json prog = Json::object();
        prog.set("p_scale", Json::number(p_scale));
        prog.set("p_max_mult", Json::integer(p_max_mult));
        s.set("progression", prog);
    }
    return s;
}

/* the units: the a_d sequence the settings fix */
std::vector<std::string> unit_sequence(const Json &s, const Mpz &n)
{
    std::vector<std::string> ads;
    const Json &c = s.at("coefficients");
    if (const Json *list = c.find("list")) {
        for (const Json &v : list->items())
            ads.push_back(v.number_text());
        return ads;
    }
    const Mpz lo = c.at("min").as_mpz(), hi = c.at("max").as_mpz();
    s1::AdSequence seq(n, lo, hi, (uint32_t)c.at("multiplier").as_int());
    Mpz ad;
    while (seq.next(ad))
        ads.push_back(ad.str());
    if (ads.empty())
        throw RunError("no leading coefficient from " + lo.str() + " to " + hi.str() + " passes msieve's a_d rule");
    return ads;
}

bool any_given(const Stage1Args &a)
{
    return !a.n.empty() || !a.min_coeff.empty() || !a.max_coeff.empty() || !a.coeff_list.empty() ||
           !a.stage1_norm.empty() || a.num_polys >= 0 || a.coeff_mult >= 0 || a.qmin >= 0 || a.qmax >= 0 ||
           a.aprog >= 0 || a.offset_alpha_percent >= 0 || a.p_scale > 0 || a.p_max_mult >= 0 ||
           a.no_q_bound || a.q_slices >= 0;
}

const char *saved_aprog_key(const Json &audit)
{
    if (audit.has("offset_alpha_percent"))
        throw RunError("unsafe pilot offset settings: start the search in a new run directory");
    if (const Json *quarter = audit.find("aprog_quarter")) {
        if (audit.has("aprog") || quarter->as_int() != 1)
            throw RunError("invalid quarter-offset setting");
        return "aprog_quarter";
    }
    return "aprog";
}

} // namespace

void Stage1Args::require_explicit_qmax() const
{
    if (no_q_bound && qmax <= 0)
        throw RunError("--no-q-bound makes --qmax absolute, so it needs an explicit --qmax");
}

Json number_stage1_settings(Stage1Args a, const Json *saved)
{
    Mpz n;
    double norm;
    if (!saved)
        return make_settings(a, n, norm);
    if (!parse_integer(a.n, n) || n.str() != saved->at("n").number_text())
        throw RunError("the saved run is for a different N; use another --run-dir");

    const Json &coeffs = saved->at("coefficients");
    const bool inherit_coeffs = a.coeff_list.empty() && a.min_coeff.empty() && a.max_coeff.empty() && a.coeff_mult < 0;
    if (!inherit_coeffs && a.coeff_list.empty() && !coeffs.has("list")) {
        if (a.min_coeff.empty()) a.min_coeff = coeffs.at("min").number_text();
        if (a.max_coeff.empty()) a.max_coeff = coeffs.at("max").number_text();
        if (a.coeff_mult < 0 && coeffs.at("multiplier").as_int() != 0)
            a.coeff_mult = coeffs.at("multiplier").as_int();
    }
    const Json &audit = saved->at("audit");
    const char *aprog_key = saved_aprog_key(audit);
    const bool absolute = audit.has("qmax_absolute") || (audit.has("bound") && audit.at("bound").as_string() == "none");
    if (a.qmin < 0) a.qmin = audit.at("qmin").as_int();
    if (a.qmax < 0) {
        a.qmax = audit.at(audit.has("qmax_absolute") ? "qmax_absolute" : "qmax").as_int();
        a.no_q_bound = absolute;
    } else if (absolute && !a.no_q_bound) {
        throw RunError("this run has an absolute q window; give --no-q-bound with --qmax to repeat its cap");
    }
    if (a.aprog < 0) a.aprog = audit.at(aprog_key).as_int();
    if (a.q_slices < 0)
        a.q_slices = audit.has("q_slices") ? audit.at("q_slices").as_int() : 1;
    if (a.offset_alpha_percent < 0 && audit.has("aprog_quarter"))
        a.offset_alpha_percent = 25;
    if (a.stage1_norm.empty()) a.stage1_norm = saved->at("stage1_norm").number_text();
    if (a.num_polys < 0) a.num_polys = saved->at("num_polys").as_int();
    const Json *saved_prog = saved->find("progression");
    if (a.p_scale == 0)
        a.p_scale = saved_prog ? saved_prog->at("p_scale").as_double() : s1::kMsievePScale;
    if (a.p_max_mult < 0)
        a.p_max_mult = saved_prog ? saved_prog->at("p_max_mult").as_int() : (long long)s1::kMsievePMaxMult;
    Json wanted = make_settings(a, n, norm, inherit_coeffs ? &coeffs : nullptr);
    wanted.set("batch", saved->at("batch"));
    Json expected = *saved;
    if (audit.has("bound") && absolute) { // original --no-q-bound settings
        Json q = Json::object();
        q.set("qmin", audit.at("qmin"));
        q.set("qmax_absolute", audit.at("qmax"));
        q.set(aprog_key, audit.at(aprog_key));
        if (const Json *sl = audit.find("q_slices"))
            q.set("q_slices", *sl);
        expected.set("audit", q);
    }
    if (wanted != expected)
        throw RunError("stage 1 settings differ from this run; use another --run-dir");
    return *saved;
}

int parse_stage1_arg(int argc, char **argv, int &i, Stage1Args &a, const char *cmd, const char *cpu_flag)
{
    const bool has = i + 1 < argc;
    const std::string s = argv[i];
    auto num = [&](long long &v) {
        char *end = nullptr;
        const char *value = argv[++i];
        errno = 0;
        v = strtoll(value, &end, 10);
        return end != value && *end == 0 && !errno && v >= 0;
    };
    bool ok = true;
    if (s == "--n" && has)
        a.n = argv[++i];
    else if (s == "--min-coeff" && has)
        a.min_coeff = argv[++i];
    else if (s == "--max-coeff" && has)
        a.max_coeff = argv[++i];
    else if (s == "--coeff-list" && has)
        a.coeff_list = argv[++i];
    else if (s == "--stage1-norm" && has)
        a.stage1_norm = argv[++i];
    else if (s == "--coeff-mult" && has)
        ok = num(a.coeff_mult);
    else if (s == "--num-polys" && has)
        ok = num(a.num_polys);
    else if (s == "--checkpoint-batches" && has)
        ok = num(a.checkpoint_batches);
    else if (s == "--qmin" && has)
        ok = num(a.qmin) && a.qmin >= 1 && a.qmin <= kStage1QLimit;
    else if (s == "--qmax" && has)
        ok = num(a.qmax) && a.qmax >= 1 && a.qmax <= kStage1QLimit;
    else if (s == "--no-q-bound")
        a.no_q_bound = true;
    else if (s == "--aprog" && has)
        /* 0 is "automatic", the value an unpinned run records -- the only way back once a
           defaults tier pins it (a sliced tier must) */
        ok = num(a.aprog) && a.aprog >= 0 && a.aprog <= 5;
    else if (s == "--q-slices" && has)
        ok = num(a.q_slices) && s1::is_valid_q_slices(a.q_slices);
    else if (s == "--p-scale" && has) {
        char *end = nullptr;
        const char *value = argv[++i];
        errno = 0;
        const double v = strtod(value, &end);
        ok = end != value && *end == 0 && !errno && s1::is_valid_p_scale(v);
        if (ok)
            a.p_scale = v;
    } else if (s == "--p-max-mult" && has)
        ok = num(a.p_max_mult) && s1::is_valid_p_max_mult(a.p_max_mult);
    else if (s == "--offset-alpha" && has) {
        const std::string alpha = argv[++i];
        ok = alpha == "0.50" || alpha == "0.25";
        if (ok)
            a.offset_alpha_percent = alpha == "0.25" ? 25 : 50;
    } else if (s == "--dev" && has)
        a.dev = atoi(argv[++i]);
    else if (s == "--lanes" && has) {
        long long k;
        ok = num(k) && k >= 1 && k <= 8;
        a.lanes = (unsigned)k; /* not a run setting: the hits don't depend on it */
    } else if (s == "--gpu-wait" && has) {
        const std::string w = argv[++i];
        ok = w == "poll" || w == "block";
        a.gpu_wait = w == "poll" ? 1 : 0; /* nor this */
    } else if (cpu_flag && s == cpu_flag)
        a.cpu = true;
    else if (s == "--test-caps")
        a.test_caps = true; /* tiny engine capacities: every replay path runs */
    else if (s == "--packed-filter")
        a.packed_filter = true; /* the pre-Bloom selection pass; same hits, different speed */
    else if (s == "--test-reverse" && has)
        a.test_reverse = atoi(argv[++i]); /* the next K units, last first */
    else
        return 0;
    if (!ok) {
        diagnostic("%s: invalid value '%s' for %s\n", cmd, argv[i], s.c_str());
        return -1;
    }
    return 1;
}

Stage1Interrupts::Stage1Interrupts()
{
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint;
    sigaction(SIGINT, &sa, &old_);
}

Stage1Interrupts::~Stage1Interrupts()
{
    sigaction(SIGINT, &old_, nullptr);
}

Stage1Job::Stage1Job(RunDir &run, Stage1Args a, const Json *resolved) : run_(run), a_(std::move(a))
{
    /* settings: fixed by the first run */
    const std::string settings_rel = "stage1/settings.json";
    struct stat st;
    Json settings;
    const bool have = !stat(run_.path(settings_rel).c_str(), &st);
    if (have) {
        settings = Json::parse(read_file(run_.path(settings_rel)));
        n_ = settings.at("n").as_mpz();
        norm_ = settings.at("stage1_norm").as_double();
        if (resolved && *resolved != settings)
            throw RunError("saved stage 1 settings differ from the resolved run settings");
        if (!resolved && any_given(a_)) {
            Stage1Args b = a_;
            if (b.n.empty())
                b.n = n_.str();
            Mpz n2;
            double norm2;
            /* arguments a new run would refuse (--no-q-bound without --qmax) don't match
               either: the mismatch, with the reason */
            bool same = false;
            std::string why;
            try {
                same = make_settings(b, n2, norm2) == settings;
            } catch (const RunError &e) {
                why = std::string(" (") + e.what() + ")";
            }
            if (!same)
                throw RunError("this run's stage 1 settings (" + run_.path(settings_rel) + ") differ from the arguments" +
                               why + "; rerun without them to resume, or use a new run directory");
        }
        ads_ = unit_sequence(settings, n_);
    } else {
        if (resolved) {
            settings = *resolved;
            n_ = settings.at("n").as_mpz();
            norm_ = settings.at("stage1_norm").as_double();
        } else {
            if (a_.n.empty())
                throw RunError("--n N is needed to start stage 1");
            settings = make_settings(a_, n_, norm_);
        }
        ads_ = unit_sequence(settings, n_); /* refuses an empty sequence before it is fixed */
        new_settings_ = settings.dump() + "\n";
    }
    checkpoint_identity_ = sha256_hex(settings.dump() + "\n" + source_hash());
    target_ = (uint64_t)settings.at("num_polys").as_int();
    so_.stage1_norm = norm_;
    const Json &audit = settings.at("audit");
    const char *aprog_key = saved_aprog_key(audit);
    so_.qmin = (uint64_t)audit.at("qmin").as_int();
    if (const Json *top = audit.find("qmax_absolute")) {
        so_.qmax = (uint64_t)top->as_int();
        so_.q_bound = false;
    } else {
        so_.qmax = (uint64_t)audit.at("qmax").as_int();
    }
    so_.aprog = (uint32_t)audit.at(aprog_key).as_int();
    so_.quarter_offset = audit.has("aprog_quarter");
    if (const Json *sl = audit.find("q_slices")) {
        const long long v = sl->as_int();
        if (!s1::is_valid_q_slices(v) || v == 1)
            throw RunError(run_.path(settings_rel) + ": q_slices must be from 2 to 1024 (1 is left out)");
        if (so_.aprog == 0)
            throw RunError(run_.path(settings_rel) + ": q_slices needs a pinned aprog");
        slices_ = (uint32_t)v;
    }
    /* --no-q-bound's first record (2026-11-24, before qmax_absolute): "bound": "none" */
    if (const Json *bound = audit.find("bound")) {
        if (bound->as_string() != "none")
            throw RunError(run_.path(settings_rel) + ": unknown special-q bound '" + bound->as_string() + "'");
        so_.q_bound = false;
    }
    so_.max_entries32 = (uint64_t)settings.at("batch").at("entries32").as_int();
    so_.max_entries64 = (uint64_t)settings.at("batch").at("entries64").as_int();
    if (const Json *prog = settings.find("progression")) {
        const double ps = prog->at("p_scale").as_double();
        const long long pm = prog->at("p_max_mult").as_int();
        if (!s1::is_valid_p_scale(ps) || !s1::is_valid_p_max_mult(pm))
            throw RunError(run_.path(settings_rel) + ": invalid progression range settings");
        so_.p_scale = ps;
        so_.p_max_mult = (uint32_t)pm;
    } else {
        /* Absent in pre-existing runs and msieve 64 / 2.4 runs: pin explicitly to the
           frozen msieve constants so resuming an old run keeps its original range even
           if kDefaultPScale / kDefaultPMaxMult later change. */
        so_.p_scale = s1::kMsievePScale;
        so_.p_max_mult = s1::kMsievePMaxMult;
    }
    /* Sub-coefficient units: one entry per (coefficient, slice), the coefficient's own a_d
       repeated, so unit idx is coefficient idx / slices_ and slice idx % slices_. The a_d
       string stays bare on purpose -- hits.log's H/D frames, e0.log's "E <idx> <a_d>"
       header and everything that reads them keep their format, and the slice shows in
       settings.json and the coefficient's log line instead. */
    if (slices_ > 1) {
        std::vector<std::string> expanded;
        expanded.reserve(ads_.size() * slices_);
        for (const std::string &ad : ads_)
            for (uint32_t k = 0; k < slices_; k++)
                expanded.push_back(ad);
        ads_ = std::move(expanded);
    }
    if (!have)
        check_window_reaches();
}

/* a new run's q window must reach some unit's special-q range: otherwise every unit
   would commit with no hits, and the fixed settings could never search them. The scan
   stops at the first unit it reaches. A unit it misses, in a run where others are
   reached, is committed with no hits and named on stdout (run). */
void Stage1Job::check_window_reaches() const
{
    uint64_t widest = 0;
    /* ads_ repeats each a_d once per slice; the window reaching a coefficient is a property
       of the coefficient, so step over one entry per coefficient */
    for (size_t k = 0; k < ads_.size(); k += slices_) {
        const std::string &ad = ads_[k];
        s1::Coeff c;
        if (!c.high_coeff.set_str(ad) || mpz_sgn(c.high_coeff.get()) <= 0)
            return; /* run refuses it, with its unit */
        s1::coeff_bounds(c, n_, norm_);
        const s1::CoeffRanges r = s1::coefficient_ranges(c, so_);
        if (r.q_lo <= r.q_hi)
            return;
        const uint64_t top = so_.qmax > 0xffffffffull ? r.q_formula : r.special_q_max;
        widest = std::max(widest, top);
    }
    throw RunError("the q window " + std::to_string(so_.qmin) + " - " + std::to_string(so_.qmax) +
                   " misses every unit's special-q range: the widest reaches " + std::to_string(widest) +
                   (so_.qmax > 0xffffffffull ? " (the size formula's bound)"
                                             : " (msieve's clamp at 2^32 - 1, or the size formula's bound if lower)"));
}

void Stage1Job::open()
{
    run_.make_dirs("stage1");
    run_.make_dirs("logs");
    if (!new_settings_.empty()) {
        run_.write_atomic("stage1/settings.json", new_settings_);
        new_settings_.clear();
    }
    log_.reset(fopen(run_.path("logs/stage1.log").c_str(), "a"));
    if (!log_)
        throw std::runtime_error(run_.path("logs/stage1.log") + ": " + strerror(errno));
    fprintf(log_.get(), "[%s] polyselect stage1 (build %s): %zu units, stage 1 norm %.2e\n", time_stamp().c_str(),
            source_hash(), ads_.size(), norm_);

    hits_ = std::make_unique<s1::HitLog>(run_.path("stage1/hits.log"));
    if (hits_->truncated()) {
        fprintf(log_.get(), "hits.log: dropped a torn tail of %llu bytes\n", (unsigned long long)hits_->truncated());
        run_.say("hits.log: dropped a torn tail of %llu bytes (that unit is redone)\n",
               (unsigned long long)hits_->truncated());
    }
    for (const auto &u : hits_->units())
        if (u.first >= ads_.size() || u.second.ad != ads_[u.first])
            throw RunError("stage1/hits.log has unit " + std::to_string(u.first) + " (a_d " + u.second.ad +
                           "), which isn't in this run's sequence");
    if (hits_->stopped() && (hits_->stop_idx() >= ads_.size() || hits_->stop_ad() != ads_[hits_->stop_idx()]))
        throw RunError("stage1/hits.log stops at unit " + std::to_string(hits_->stop_idx()) + " (a_d " +
                       hits_->stop_ad() + "), which isn't in this run's sequence");
}

int Stage1Job::run(const std::function<void(const s1::HitLog &)> &on_publish)
{
    s1::HitLog &hits = *hits_;
    /* the target count's stop, decided as the published frontier advances */
    auto decide_stop = [&] {
        uint64_t s_idx;
        if (!hits.stopped() && hits.first_reaching(target_, s_idx)) {
            hits.write_stop(s_idx, ads_[s_idx]);
            run_.say("reached %llu polynomials at a_d %s; stopping\n", (unsigned long long)target_, ads_[s_idx].c_str());
        }
    };
    decide_stop();
    /* " [k/S]" for a sliced run, empty otherwise, so logs/stage1.log keeps the exact
       "coeff <a_d>: ..." shape it has always had when nothing is sliced and existing
       parsers of it are untouched. 1-based, to read as "slice 1 of 64". */
    auto slice_tag = [&](uint64_t idx) {
        if (slices_ <= 1)
            return std::string();
        return " [" + std::to_string(idx % slices_ + 1) + "/" + std::to_string(slices_) + "]";
    };
    s1::PartialCoeff partial(run_.path("stage1"), checkpoint_identity_);
    if (partial.truncated()) {
        const auto bytes = (unsigned long long)partial.truncated();
        fprintf(log_.get(), "stage 1 checkpoint: dropped a torn tail of %llu bytes\n", bytes);
        fflush(log_.get());
        run_.say("stage 1 checkpoint: dropped a torn tail of %llu bytes\n", bytes);
    }
    if (partial.saved()) {
        const uint64_t unit = partial.unit();
        if (unit >= ads_.size())
            throw RunError("stage1/in-progress.log: checkpoint unit is outside this run's sequence; move the file "
                           "aside to restart the coefficient");
        if (hits.units().count(unit) || (hits.stopped() && unit > hits.stop_idx()))
            partial.discard();
        else
            partial.check_compatible();
    }
    auto add_checkpoint = [&](Json &e) {
        if (partial.saved()) {
            const auto &pos = partial.position();
            Json p = Json::object();
            p.set("unit", Json::integer((long long)partial.unit()));
            p.set("batches", Json::integer((long long)pos.batches));
            p.set("roots", Json::integer((long long)pos.roots));
            p.set("total_roots", Json::integer((long long)pos.total));
            p.set("hits", Json::integer((long long)partial.records()));
            e.set("checkpoint", p);
        }
    };
    if (on_publish)
        on_publish(hits);

    /* the units still to do, in sequence order (the reverse test mode takes the next K
       last first) */
    std::vector<uint64_t> todo;
    for (uint64_t i = 0; i < ads_.size(); i++)
        if (!hits.units().count(i) && (!hits.stopped() || i <= hits.stop_idx()))
            todo.push_back(i);
    if (a_.test_reverse > 1)
        std::reverse(todo.begin(), todo.begin() + std::min<size_t>(todo.size(), (size_t)a_.test_reverse));
    if (partial.saved()) {
        const auto saved = std::find(todo.begin(), todo.end(), partial.unit());
        if (saved == todo.end())
            throw std::logic_error("stage 1: saved coefficient is not pending");
        std::rotate(todo.begin(), saved, saved + 1);
    } else if (todo.empty()) {
        partial.discard();
    }

    std::unique_ptr<s1::CollisionBackend> backend;
    if (!todo.empty()) {
        if (a_.cpu) {
            /* one lane unless asked: each holds a batch's arrays, a gigabyte or two */
            const unsigned lanes = a_.lanes ? a_.lanes : 1;
            backend = s1::make_host_backend(lanes);
            run_.say("stage 1 on the CPU (the exact host reference, %u lane%s)\n", lanes, lanes == 1 ? "" : "s");
        } else {
            s1::Stage1GpuOptions go;
            go.dev = a_.dev;
            if (a_.lanes)
                go.lanes = a_.lanes;
            if (a_.gpu_wait >= 0)
                go.poll_waits = a_.gpu_wait == 1;
            go.max_entries32 = so_.max_entries32;
            go.max_entries64 = so_.max_entries64;
            go.bloom_filter = !a_.packed_filter;
            if (a_.test_caps) {
                go.caps.found = 4;
                go.caps.candidates = 64;
                go.caps.bucket_start = 8;
                go.caps.hash_words_max = 64;
                go.caps.hash_bits_max = 24; /* the emit's runs then hold unequal keys too */
            }
            s1::Stage1GpuOpen opened = s1::open_stage1_gpu(go);
            if (!opened.backend)
                throw std::runtime_error("stage 1 needs the GPU: " + opened.why);
            backend = std::move(opened.backend);
            char lanes[160];
            if (opened.lanes < go.lanes)
                snprintf(lanes, sizeof lanes, "%u lane%s of %u: the free memory holds no more at about %zu MiB each",
                         opened.lanes, opened.lanes == 1 ? "" : "s", go.lanes, opened.lane_mb);
            else
                snprintf(lanes, sizeof lanes, "%u lane%s", opened.lanes, opened.lanes == 1 ? "" : "s");
            strncat(lanes, go.poll_waits ? ", polling waits" : ", blocking waits", sizeof lanes - strlen(lanes) - 1);
            /* always, not only when --packed-filter asked for it: a run that fell back to
               the packed path would otherwise produce a log byte-identical to one that did
               not, while running 1.19-1.32x slower with different dedup and matched */
            if (!opened.filter.empty()) {
                strncat(lanes, ", ", sizeof lanes - strlen(lanes) - 1);
                strncat(lanes, opened.filter.c_str(), sizeof lanes - strlen(lanes) - 1);
                strncat(lanes, " filter", sizeof lanes - strlen(lanes) - 1);
                if (a_.packed_filter && opened.filter == "packed")
                    strncat(lanes, " (asked for)", sizeof lanes - strlen(lanes) - 1);
                else if (!a_.packed_filter && opened.filter == "packed") {
                    /* the device's actual reason, not a guess: cooperative launch is only
                       one of the three, and the one every card since Pascal passes */
                    strncat(lanes, " (", sizeof lanes - strlen(lanes) - 1);
                    strncat(lanes, opened.filter_why.empty() ? "this GPU cannot run the filter"
                                                             : opened.filter_why.c_str(),
                            sizeof lanes - strlen(lanes) - 1);
                    strncat(lanes, ")", sizeof lanes - strlen(lanes) - 1);
                }
            }
            run_.say("stage 1 on %s, %s\n", opened.device.c_str(), lanes);
            fprintf(log_.get(), "GPU: %s, %s%s\n", opened.device.c_str(), lanes,
                    a_.test_caps ? " (test capacities)" : "");
        }
    }

    Stage1Interrupts interrupts;
    bool interrupted = false;
    uint64_t skipped = 0; /* units the q window missed, this invocation */
    /* the coefficient whose "skipped" line has already been said, so a sliced run names it
       once rather than once a slice; UINT64_MAX is "none yet" */
    uint64_t missed_said = UINT64_MAX;
    for (uint64_t idx : todo) {
        if (hits.stopped() && idx > hits.stop_idx())
            continue;
        if (g_stage1_interrupts.load() || g_stage1_hard_stop.load()) {
            interrupted = true;
            break;
        }
        auto report_status = [&] {
            Json e = Json::object();
            e.set("a_d", Json::string(ads_[idx]));
            e.set("unit", Json::integer((long long)idx));
            e.set("units", Json::integer((long long)ads_.size()));
            if (slices_ > 1) {
                /* 1-based, to match logs/stage1.log's "[k/S]" tag: a reader who sees
                   slice 3 can grep "[3/8]" and land on it. (unit stays 0-based: it is the
                   global unit index, not a slice number.) */
                e.set("slice", Json::integer((long long)(idx % slices_ + 1)));
                e.set("slices", Json::integer((long long)slices_));
            }
            add_checkpoint(e);
            run_.status("stage1", e);
        };
        report_status();
        RunProgress *ui = run_.progress();
        std::function<void(uint64_t, uint64_t, double)> report;
        const std::string &ad = ads_[idx];
        s1::SearchCheckpoint checkpoint;
        if (partial.saved()) {
            checkpoint.position = partial.position();
            checkpoint.saved = partial.read();
            const auto p = checkpoint.position;
            const auto replays = checkpoint.saved.engine;
            const auto count = (unsigned long long)partial.records();
            checkpoint.on_resume = [&, p, replays, count] {
                run_.say("[%s] coeff %s%s: resumed at batch %llu, %llu/%llu special-q roots, %llu %s saved\n",
                         time_stamp().c_str(), ad.c_str(), slice_tag(idx).c_str(), (unsigned long long)p.batches,
                         (unsigned long long)p.roots,
                         (unsigned long long)p.total, count, count == 1 ? "polynomial" : "polynomials");
                fprintf(log_.get(), "coeff %s%s: restored batch %llu; saved replays (bucket/candidate/found) %u/%u/%u, "
                                    "hash caps/cuts %u/%u; timing and non-replay engine counters cover this invocation\n",
                        ad.c_str(), slice_tag(idx).c_str(), (unsigned long long)p.batches, replays.bucket_grows, replays.candidate_grows,
                        replays.found_grows, replays.hash_caps, replays.hash_cuts);
                fflush(log_.get());
            };
        }
        checkpoint.interval = (uint64_t)a_.checkpoint_batches;
        checkpoint.save = [&](const s1::SearchPosition &p, const s1::CoeffResult &res) {
            partial.save(idx, p, res);
            const auto count = (unsigned long long)partial.records();
            fprintf(log_.get(), "[%s] coeff %s%s: checkpointed batch %llu, %llu/%llu special-q roots, %llu %s saved\n",
                    time_stamp().c_str(), ad.c_str(), slice_tag(idx).c_str(), (unsigned long long)p.batches, (unsigned long long)p.roots,
                    (unsigned long long)p.total, count, count == 1 ? "polynomial" : "polynomials");
            fflush(log_.get());
            report_status();
        };
        const std::string tag = slice_tag(idx); /* " [k/S]", or empty when nothing is sliced */
        if (ui) {
            ui->update(RunProgress::stage1, "Stage 1", true, "a_d=%s%s, preparing special-q roots", ad.c_str(),
                       tag.c_str());
            report = [&](uint64_t done, uint64_t total, double seconds) {
                if (!total)
                    return;
                const bool complete = done >= total;
                const double percent = complete ? 100.0 : std::min(99.9, 100.0 * done / total);
                const uint64_t restored = checkpoint.position.roots;
                if (!complete && (done <= restored || seconds < 0.5)) {
                    ui->update(RunProgress::stage1, "Stage 1", false, "a_d=%s%s %.1f%%, estimating ETA",
                               ad.c_str(), tag.c_str(), percent);
                    return;
                }
                double eta = complete ? 0.0 : seconds * (total - done) / (done - restored);
                const char *unit = "s";
                int precision = 0;
                /* Promote a rounded 60 s or 60 min to the next unit. */
                if (eta >= 3570) {
                    eta /= 3600;
                    unit = "h";
                    precision = 1;
                } else if (eta >= 59.5) {
                    eta /= 60;
                    unit = "min";
                }
                ui->update(RunProgress::stage1, "Stage 1", complete, "a_d=%s%s %.1f%%, ETA %.*f %s",
                           ad.c_str(), tag.c_str(), percent, precision, eta, unit);
            };
        }
        s1::Coeff c;
        if (!c.high_coeff.set_str(ads_[idx]) || mpz_sgn(c.high_coeff.get()) <= 0)
            throw RunError("a_d " + ads_[idx] + " isn't a positive integer");
        s1::coeff_bounds(c, n_, norm_);
        /* This unit's special-q window. The slice is cut from CoeffRanges' effective
           [q_lo, q_hi], so it is already inside the size formula's bound and the audit
           window; feeding it back as qmin/qmax returns it unchanged whatever q_bound says,
           since a subset of the bounded window is its own bound. */
        s1::SearchOptions so = so_;
        s1::QSlice win;
        if (slices_ > 1) {
            const s1::CoeffRanges r = s1::coefficient_ranges(c, so_);
            win = s1::q_slice(r, (uint32_t)(idx % slices_), slices_);
            if (win.empty) {
                /* no special-q in this slice. Two quite different reasons, and the operator
                   needs to be able to tell them apart: either the window misses this
                   coefficient's special-q range outright, which is what the unsliced path
                   reports as "skipped" and counts, or the window is simply narrower than
                   slices_ so this one slice got none of it. Commit it empty either way --
                   calling the search with an impossible window would mean a qmax below its
                   qmin. */
                const bool missed = r.q_lo > r.q_hi;
                hits.commit_unit(idx, ads_[idx], {});
                partial.discard();
                if (ui) /* the progress line is already open: close it before run_.say prints */
                    ui->finish(RunProgress::stage1);
                if (missed) {
                    /* Count every unit, so the closing "N units skipped" is in the same
                       units as the message, but say why once a coefficient rather than
                       repeating it 128 times at the C220 tier. */
                    skipped++;
                    if (missed_said != idx / slices_) {
                        missed_said = idx / slices_;
                        run_.say("[%s] coeff %s: skipped: the q window %llu - %llu misses its special-q range (1 - "
                                 "%llu, or to the formula's %llu with --qmax above 2^32 - 1); all %u slices "
                                 "committed with no hits\n",
                                 time_stamp().c_str(), ads_[idx].c_str(), (unsigned long long)so_.qmin,
                                 (unsigned long long)so_.qmax, (unsigned long long)r.special_q_max,
                                 (unsigned long long)r.q_formula, slices_);
                        fprintf(log_.get(), "coeff %s: skipped, all %u slices committed with no hits\n",
                                ads_[idx].c_str(), slices_);
                    }
                } else {
                    run_.say("[%s] coeff %s%s: no special-q in this slice; committed with no hits\n",
                             time_stamp().c_str(), ads_[idx].c_str(), slice_tag(idx).c_str());
                    fprintf(log_.get(), "coeff %s%s: empty slice, committed with no hits\n", ads_[idx].c_str(),
                            slice_tag(idx).c_str());
                }
                fflush(log_.get());
                /* the normal path's order: the stop is recorded before the frontier is
                   published, so an out-of-order commit (--test-reverse) filling a gap
                   cannot publish past a stop this unit has just caused */
                decide_stop();
                if (on_publish)
                    on_publish(hits);
                continue;
            }
            so.qmin = win.q_lo;
            so.qmax = win.q_hi;
        }
        s1::CoeffResult res;
        fprintf(log_.get(), "[%s] ", time_stamp().c_str());
        const bool completed = s1::search_coefficient(n_, c, *backend, so, res, log_.get(),
                                                       &g_stage1_hard_stop, report, &checkpoint);
        if (ui)
            ui->finish(RunProgress::stage1);
        if (!completed) {
            fprintf(log_.get(), "coeff %s%s: stopped at batch %llu; durable batch %llu\n", ad.c_str(),
                    slice_tag(idx).c_str(),
                    (unsigned long long)res.batches, (unsigned long long)partial.position().batches);
            interrupted = true;
            break;
        }
        hits.commit_unit(idx, ads_[idx], res.records);
        partial.discard();
        if (res.skipped) {
            const s1::CoeffRanges r = s1::coefficient_ranges(c, so_);
            run_.say("[%s] coeff %s: skipped: the q window %llu - %llu misses its special-q range (1 - %llu, or to the "
                   "formula's %llu with --qmax above 2^32 - 1); committed with no hits\n",
                   time_stamp().c_str(), ads_[idx].c_str(), (unsigned long long)so_.qmin,
                   (unsigned long long)so_.qmax, (unsigned long long)r.special_q_max,
                   (unsigned long long)r.q_formula);
            skipped++;
        }
        run_.say("[%s] coeff %s%s: found %zu polys (%llu valid collisions; %llu published)\n", time_stamp().c_str(),
               ads_[idx].c_str(), slice_tag(idx).c_str(), res.records.size(), (unsigned long long)res.valid,
               (unsigned long long)hits.published_polys());
        fprintf(log_.get(),
                "coeff %s%s: %zu polys in %.1f s; %llu batches, %llu q roots of %llu, %llu collisions "
                "(peak %llu per batch), %llu admitted, %llu valid, %llu not coprime, %llu failed "
                "Kleinjung's check, %llu over the norm, %llu expansions failed; engine %.3f s%s, "
                "candidates %llu dedup %llu matched %llu, max bucket %u; replays: %u bucket, %u "
                "candidate, %u found; hash caps %u, hash cuts %u; filter fallbacks %u; planes max %u (%llu multi); %s\n",
                ads_[idx].c_str(), slice_tag(idx).c_str(), res.records.size(), res.seconds,
                (unsigned long long)res.batches,
                (unsigned long long)res.qroots_done, (unsigned long long)res.qroots_total,
                (unsigned long long)res.found, (unsigned long long)res.found_peak, (unsigned long long)res.admitted,
                (unsigned long long)res.valid, (unsigned long long)res.not_coprime, (unsigned long long)res.crap,
                (unsigned long long)res.filtered, (unsigned long long)res.expand_failed, res.engine.engine_ms / 1000.0,
                backend->lanes() > 1 ? " (each batch's, summed: the lanes overlap)" : "",
                (unsigned long long)res.engine.candidates, (unsigned long long)res.engine.dedup,
                (unsigned long long)res.engine.matched, res.engine.bucket_max, res.engine.bucket_grows,
                res.engine.candidate_grows, res.engine.found_grows, res.engine.hash_caps,
                res.engine.hash_cuts, res.engine.filter_fallbacks, res.max_aprog_vals,
                (unsigned long long)res.multi_plane_batches, filter_geometry(res.engine).c_str());
        fflush(log_.get());
        decide_stop();
        if (on_publish)
            on_publish(hits);
    }
    backend.reset(); /* the GPU's buffers go before whatever runs next */
    if (skipped) {
        run_.say("%llu unit%s skipped: the q window misses %s special-q range\n", (unsigned long long)skipped,
               skipped == 1 ? "" : "s", skipped == 1 ? "its" : "their");
    }
    if (interrupted && !g_stage1_interrupts.load())
        return 3; /* stopped by its caller, which says why */
    if (interrupted) {
        Json e = Json::object();
        e.set("units_done", Json::integer((long long)hits.units().size()));
        add_checkpoint(e);
        run_.status("stage1 interrupted", e);
        if (partial.saved())
            run_.say("stage 1 checkpoint: last durable batch %llu at a_d %s\n",
                     (unsigned long long)partial.position().batches, ads_[partial.unit()].c_str());
        run_.say("stage 1 interrupted; rerun the same command to continue\n");
        return 3;
    }
    return 0;
}

uint64_t Stage1Job::export_results()
{
    /* the published hits, a unit at a time (a large run's file is several hundred MB), to
       a temporary name, synced, then renamed */
    const s1::HitLog &hits = *hits_;
    const uint64_t published = hits.published();
    uint64_t polys = 0;
    const std::string n_line = "n: " + n_.str() + "\n";
    const std::string ms_path = run_.path("stage1/hits.ms"), tmp_path = ms_path + ".tmp";
    const Json stopped_at = hits.stopped() ? Json::string(ads_[hits.stop_idx()]) : Json();
    /* With slices the a_d alone does not say where the run stopped -- at C217's 128 slices
       it names a 24-hour coefficient -- so a sliced run also records the slice. A separate
       key, so stopped_at keeps meaning "the a_d" for everything that already reads it.
       1-based, like the log's "[k/S]" tag and report_status's "slice". */
    const Json stopped_at_slice =
        hits.stopped() && slices_ > 1 ? Json::integer((long long)(hits.stop_idx() % slices_ + 1)) : Json();

    /* kept if an earlier export has the same units and its hits.ms is intact: a resume
       after stage 1 doesn't rewrite a file of several hundred MB */
    struct stat st;
    if (!stat(run_.path("stage1/summary.json").c_str(), &st) && !stat(ms_path.c_str(), &st)) {
        Json old;
        bool same = false;
        try {
            old = Json::parse(read_file(run_.path("stage1/summary.json")));
            same = old.at("n") == Json::integer(n_) && old.at("units").as_int() == (long long)ads_.size() &&
                   old.at("units_published").as_int() == (long long)published && old.at("stopped_at") == stopped_at &&
                   (slices_ <= 1 || (old.find("stopped_at_slice") && *old.find("stopped_at_slice") == stopped_at_slice)) &&
                   sha256_file(ms_path) == old.at("hits_sha256").as_string();
        } catch (const std::exception &) {
            same = false; /* exported again */
        }
        if (same) {
            run_.status("stage1 complete", old);
            run_.say("stage 1 complete: %s polynomials from %llu units in %s\n", old.at("polynomials").number_text().c_str(),
                   (unsigned long long)published, ms_path.c_str());
            return (uint64_t)old.at("polynomials").as_int();
        }
    }

    Sha256 ms_sha;
    {
        FILE *out = fopen(tmp_path.c_str(), "wb");
        if (!out)
            throw std::runtime_error(tmp_path + ": " + strerror(errno));
        bool ok = true;
        for (uint64_t i = 0; i < published && ok; i++) {
            std::string block;
            for (const std::string &r : hits.read_unit(hits.units().at(i))) {
                block += n_line + r + "\n";
                polys++;
            }
            ms_sha.update(block);
            ok = fwrite(block.data(), 1, block.size(), out) == block.size();
        }
        if (fclose(out) || !ok)
            throw std::runtime_error(tmp_path + ": write error");
    }
    sync_path(tmp_path, false);
    if (rename(tmp_path.c_str(), ms_path.c_str()))
        throw std::runtime_error(ms_path + ": " + strerror(errno));
    sync_path(run_.path("stage1"), true);
    Json sum = Json::object();
    sum.set("n", Json::integer(n_));
    sum.set("units", Json::integer((long long)ads_.size()));
    sum.set("units_published", Json::integer((long long)published));
    sum.set("polynomials", Json::integer((long long)polys));
    sum.set("stopped_at", stopped_at);
    if (slices_ > 1)
        sum.set("stopped_at_slice", stopped_at_slice);
    sum.set("hits_sha256", Json::string(ms_sha.hex()));
    run_.write_atomic("stage1/summary.json", sum.dump() + "\n");
    run_.status("stage1 complete", sum);
    run_.say("stage 1 complete: %llu polynomials from %llu units in %s\n", (unsigned long long)polys,
           (unsigned long long)published, run_.path("stage1/hits.ms").c_str());
    return polys;
}

int cmd_stage1(int argc, char **argv)
{
    Stage1Args a;
    std::string run_dir, policy;
    bool allow_other_build = false;
    for (int i = 1; i < argc; i++) {
        const std::string s = argv[i];
        const bool has = i + 1 < argc;
        if (s == "--run-dir" && has) {
            run_dir = argv[++i];
            continue;
        }
        if (s == "--policy" && has) {
            policy = argv[++i];
            continue;
        }
        if (s == "--allow-other-build") {
            allow_other_build = true;
            continue;
        }
        if (s == "-h" || s == "--help") {
            usage(stdout);
            return 0;
        }
        const int r = parse_stage1_arg(argc, argv, i, a, "polyselect stage1", "--cpu-reference");
        if (r == 1)
            continue;
        if (r == 0)
            fprintf(stderr, "polyselect stage1: bad argument '%s'\n", argv[i]);
        usage(stderr);
        return 2;
    }
    if (run_dir.empty()) {
        usage(stderr);
        return 2;
    }

    try {
        RunDir run(run_dir);
        try {
            check_run_config(run, policy, source_hash(), allow_other_build);
            Stage1Job job(run, a);
            job.open();
            if (job.run() == 3)
                return 3;
            job.export_results();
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
        fprintf(stderr, "polyselect stage1: %s\n", e.what());
        return 1;
    } catch (const std::exception &e) {
        fprintf(stderr, "polyselect stage1: %s\n", e.what());
        return 2;
    }
}

} // namespace ps

/* polyselect stage1: msieve's GPU stage 1 (-np1 with the Gerbicz engine, as the user
 * runs it with -nps) into a run directory.
 *
 *   polyselect stage1 --run-dir DIR [--n N] [--min-coeff A] [--max-coeff B]
 *                     [--coeff-mult M | --coeff-list FILE] [--num-polys K]
 *                     [--stage1-norm X] [--qmin Q] [--qmax Q] [--aprog K] [--dev N]
 *                     [--cpu-reference] [--allow-other-build]
 *
 * The work unit is one leading coefficient a_d; the run's sequence of them is fixed by
 * its settings (stage1/settings.json, written by the first run; a rerun resumes and
 * must not change them): msieve's a_d sieve over [min, max] with its multiplier (60
 * from 121 to 200 digits), or the coefficients of a list file in its order. Each
 * finished unit goes into stage1/hits.log (src/stage1/hitlog.h) as one fsynced block.
 * A rerun continues with the units the log doesn't have. --num-polys K stops at the
 * first unit at which the published total reaches K, and later units are never
 * published. Like msieve's num_polys= it ends the search at a target count, but it
 * counts the polynomials written (msieve counts valid collisions, including those
 * stage 2's |c3| filter then drops), and its stop doesn't depend on timing.
 *
 * When the sequence is done (or stopped), stage1/hits.ms holds every published hit in
 * msieve's .ms format, units in sequence order and each unit's polynomials in bytewise
 * order of their text, and stage1/summary.json the counts; polyselect import takes
 * hits.ms. --qmin/--qmax/--aprog are msieve-s's stage1_qmin/qmax/aprog audit controls,
 * which bound the work for tests and parity slices. --cpu-reference runs the exact host
 * reference instead of the GPU (for tests; slow).
 *
 * Ctrl-C once: finish the coefficient in progress, then stop; twice: stop at the next
 * batch (that coefficient is redone on the rerun). Exit status 0 when the sequence is
 * done, 3 when interrupted (rerun to continue), 1 for a problem with the input or the
 * run, 2 for a GPU or I/O failure. */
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
#include "driver/build_info.h"
#include "driver/commands.h"
#include "driver/json.h"
#include "driver/rundir.h"
#include "stage1/coeff.h"
#include "stage1/hitlog.h"
#include "stage1/search.h"
#include "stage1/stage1_gpu.h"

namespace ps {

namespace {

struct Stage1Args {
    std::string run_dir, n, min_coeff, max_coeff, coeff_list, stage1_norm;
    long long num_polys = -1;
    long long coeff_mult = -1, qmin = -1, qmax = -1, aprog = -1;
    int dev = 0;
    bool cpu = false, allow_other_build = false, test_caps = false;
    int test_reverse = 0;
};

void usage(FILE *f)
{
    fprintf(f, "usage: polyselect stage1 --run-dir DIR [--n N] [--min-coeff A] [--max-coeff B]\n"
               "                         [--coeff-mult M | --coeff-list FILE] [--num-polys K]\n"
               "                         [--stage1-norm X] [--qmin Q] [--qmax Q] [--aprog K] [--dev N]\n"
               "                         [--cpu-reference] [--allow-other-build]\n");
}

std::atomic<int> g_interrupts{0};
std::atomic<bool> g_hard_stop{false};

extern "C" void on_sigint(int)
{
    const int n = ++g_interrupts;
    if (n >= 2)
        g_hard_stop = true;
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
Json make_settings(const Stage1Args &a, Mpz &n, double &norm)
{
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
    if (!a.coeff_list.empty()) {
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
            throw RunError("--min-coeff " + lo.str() + " is above --max-coeff " + hi.str());
        if (a.coeff_mult == 0 || a.coeff_mult > 0xffffffffLL)
            throw RunError("--coeff-mult must be from 1 to 4294967295");
        coeffs.set("min", Json::integer(lo));
        coeffs.set("max", Json::integer(hi));
        coeffs.set("multiplier", Json::integer(a.coeff_mult > 0 ? a.coeff_mult : 0));
    }
    s.set("coefficients", coeffs);
    s.set("num_polys", Json::integer(a.num_polys > 0 ? a.num_polys : 0));
    Json q = Json::object();
    q.set("qmin", Json::integer(a.qmin > 0 ? a.qmin : 1));
    q.set("qmax", Json::integer(a.qmax > 0 ? a.qmax : 0xffffffffLL));
    q.set("aprog", Json::integer(a.aprog > 0 ? a.aprog : 0));
    s.set("audit", q);
    Json batch = Json::object();
    s1::SearchOptions dflt;
    batch.set("entries32", Json::integer((long long)dflt.max_entries32));
    batch.set("entries64", Json::integer((long long)dflt.max_entries64));
    s.set("batch", batch);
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

} // namespace

int cmd_stage1(int argc, char **argv)
{
    Stage1Args a;
    for (int i = 1; i < argc; i++) {
        const bool has = i + 1 < argc;
        const std::string s = argv[i];
        auto num = [&](long long &v) {
            char *end = nullptr;
            v = strtoll(argv[++i], &end, 10);
            return *end == 0 && v >= 0;
        };
        bool ok = true;
        if (s == "--run-dir" && has)
            a.run_dir = argv[++i];
        else if (s == "--n" && has)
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
        else if (s == "--qmin" && has)
            ok = num(a.qmin) && a.qmin >= 1 && a.qmin <= 0xffffffffLL;
        else if (s == "--qmax" && has)
            ok = num(a.qmax) && a.qmax >= 1 && a.qmax <= 0xffffffffLL;
        else if (s == "--aprog" && has)
            ok = num(a.aprog) && a.aprog >= 1 && a.aprog <= 5;
        else if (s == "--dev" && has)
            a.dev = atoi(argv[++i]);
        else if (s == "--cpu-reference")
            a.cpu = true;
        else if (s == "--allow-other-build")
            a.allow_other_build = true;
        else if (s == "--test-caps")
            a.test_caps = true; /* tiny engine capacities: every replay path runs */
        else if (s == "--test-reverse" && has)
            a.test_reverse = atoi(argv[++i]); /* the next K units, last first */
        else if (s == "-h" || s == "--help") {
            usage(stdout);
            return 0;
        } else
            ok = false;
        if (!ok) {
            fprintf(stderr, "polyselect stage1: bad argument '%s'\n", argv[i]);
            usage(stderr);
            return 2;
        }
    }
    if (a.run_dir.empty()) {
        usage(stderr);
        return 2;
    }

    try {
        RunDir run(a.run_dir);
        try {
            check_run_config(run, "legacy-v1", source_hash(), a.allow_other_build);
            run.make_dirs("stage1");
            run.make_dirs("logs");

            /* settings: fixed by the first run */
            const std::string settings_rel = "stage1/settings.json";
            struct stat st;
            Json settings;
            Mpz n;
            double norm = 0;
            const bool have = !stat(run.path(settings_rel).c_str(), &st);
            const bool given = !a.n.empty() || !a.min_coeff.empty() || !a.max_coeff.empty() ||
                               !a.coeff_list.empty() || !a.stage1_norm.empty() || a.num_polys >= 0 ||
                               a.coeff_mult >= 0 || a.qmin >= 0 || a.qmax >= 0 || a.aprog >= 0;
            if (have) {
                settings = Json::parse(read_file(run.path(settings_rel)));
                n = settings.at("n").as_mpz();
                norm = settings.at("stage1_norm").as_double();
                if (given) {
                    if (a.n.empty())
                        a.n = n.str();
                    Mpz n2;
                    double norm2;
                    const Json want = make_settings(a, n2, norm2);
                    if (want != settings)
                        throw RunError("this run's stage 1 settings (" + run.path(settings_rel) +
                                       ") differ from the arguments; rerun without them to resume, or use a new "
                                       "run directory");
                }
            }
            std::vector<std::string> ads;
            if (have) {
                ads = unit_sequence(settings, n);
            } else {
                if (a.n.empty())
                    throw RunError("--n N is needed to start stage 1");
                settings = make_settings(a, n, norm);
                ads = unit_sequence(settings, n); /* refuses an empty sequence before it is fixed */
                run.write_atomic(settings_rel, settings.dump() + "\n");
            }
            const uint64_t target = (uint64_t)settings.at("num_polys").as_int();
            s1::SearchOptions so;
            so.stage1_norm = norm;
            so.qmin = (uint32_t)settings.at("audit").at("qmin").as_int();
            so.qmax = (uint32_t)settings.at("audit").at("qmax").as_int();
            so.aprog = (uint32_t)settings.at("audit").at("aprog").as_int();
            so.max_entries32 = (uint64_t)settings.at("batch").at("entries32").as_int();
            so.max_entries64 = (uint64_t)settings.at("batch").at("entries64").as_int();

            FILE *log = fopen(run.path("logs/stage1.log").c_str(), "a");
            if (!log)
                throw std::runtime_error(run.path("logs/stage1.log") + ": " + strerror(errno));
            std::unique_ptr<FILE, int (*)(FILE *)> log_closer(log, fclose);
            fprintf(log, "[%s] polyselect stage1 (build %s): %zu units, stage 1 norm %.2e\n", time_stamp().c_str(),
                    source_hash(), ads.size(), norm);

            s1::HitLog hits(run.path("stage1/hits.log"));
            if (hits.truncated()) {
                fprintf(log, "hits.log: dropped a torn tail of %llu bytes\n", (unsigned long long)hits.truncated());
                printf("hits.log: dropped a torn tail of %llu bytes (that unit is redone)\n",
                       (unsigned long long)hits.truncated());
            }
            for (const auto &u : hits.units())
                if (u.first >= ads.size() || u.second.ad != ads[u.first])
                    throw RunError("stage1/hits.log has unit " + std::to_string(u.first) + " (a_d " + u.second.ad +
                                   "), which isn't in this run's sequence");
            if (hits.stopped() && (hits.stop_idx() >= ads.size() || hits.stop_ad() != ads[hits.stop_idx()]))
                throw RunError("stage1/hits.log stops at unit " + std::to_string(hits.stop_idx()) + " (a_d " +
                               hits.stop_ad() + "), which isn't in this run's sequence");

            /* the units still to do, in sequence order (the reverse test mode takes the
               next K last first) */
            std::vector<uint64_t> todo;
            for (uint64_t i = 0; i < ads.size(); i++)
                if (!hits.units().count(i))
                    todo.push_back(i);
            if (a.test_reverse > 1)
                std::reverse(todo.begin(), todo.begin() + std::min<size_t>(todo.size(), (size_t)a.test_reverse));

            std::unique_ptr<s1::CollisionBackend> backend;
            uint64_t stop_idx = 0;
            const bool stopping = hits.stopped() || hits.first_reaching(target, stop_idx);
            if (hits.stopped())
                stop_idx = hits.stop_idx();
            bool pending = false;
            for (uint64_t i : todo)
                if (!stopping || i <= stop_idx)
                    pending = true;
            if (pending) {
                if (a.cpu) {
                    backend = s1::make_host_backend();
                    printf("stage 1 on the CPU (the exact host reference)\n");
                } else {
                    s1::Stage1GpuOptions go;
                    go.dev = a.dev;
                    go.max_entries32 = so.max_entries32;
                    go.max_entries64 = so.max_entries64;
                    if (a.test_caps) {
                        go.caps.found = 4;
                        go.caps.candidates = 64;
                        go.caps.values = 64;
                        go.caps.arena_width = 2;
                        go.caps.bucket_start = 8;
                        go.caps.hash_words_max = 64;
                    }
                    s1::Stage1GpuOpen opened = s1::open_stage1_gpu(go);
                    if (!opened.backend)
                        throw std::runtime_error("stage 1 needs the GPU: " + opened.why);
                    backend = std::move(opened.backend);
                    printf("stage 1 on %s\n", opened.device.c_str());
                    fprintf(log, "GPU: %s%s\n", opened.device.c_str(), a.test_caps ? " (test capacities)" : "");
                }
                fflush(stdout);
            }

            struct sigaction sa;
            memset(&sa, 0, sizeof sa);
            sa.sa_handler = on_sigint;
            sigaction(SIGINT, &sa, nullptr);

            bool interrupted = false;
            for (uint64_t idx : todo) {
                if (hits.stopped() && idx > hits.stop_idx())
                    continue;
                uint64_t s_idx;
                if (!hits.stopped() && hits.first_reaching(target, s_idx)) {
                    hits.write_stop(s_idx, ads[s_idx]);
                    printf("reached %llu polynomials at a_d %s; stopping\n", (unsigned long long)target,
                           ads[s_idx].c_str());
                    if (idx > s_idx)
                        continue;
                }
                if (g_interrupts.load()) {
                    interrupted = true;
                    break;
                }
                run.status("stage1", [&] {
                    Json e = Json::object();
                    e.set("a_d", Json::string(ads[idx]));
                    e.set("unit", Json::integer((long long)idx));
                    e.set("units", Json::integer((long long)ads.size()));
                    return e;
                }());
                s1::Coeff c;
                if (!c.high_coeff.set_str(ads[idx]) || mpz_sgn(c.high_coeff.get()) <= 0)
                    throw RunError("a_d " + ads[idx] + " isn't a positive integer");
                s1::coeff_bounds(c, n, norm);
                s1::CoeffResult res;
                fprintf(log, "[%s] ", time_stamp().c_str());
                if (!s1::search_coefficient(n, c, *backend, so, res, log, &g_hard_stop)) {
                    fprintf(log, "coeff %s: stopped; it is redone on the rerun\n", ads[idx].c_str());
                    interrupted = true;
                    break;
                }
                hits.commit_unit(idx, ads[idx], res.records);
                printf("[%s] coeff %s: found %zu polys (%llu valid collisions; %llu published)\n",
                       time_stamp().c_str(), ads[idx].c_str(), res.records.size(), (unsigned long long)res.valid,
                       (unsigned long long)hits.published_polys());
                fflush(stdout);
                fprintf(log,
                        "coeff %s: %zu polys in %.1f s; %llu batches, %llu q roots of %llu, %llu collisions "
                        "(peak %llu per batch), %llu admitted, %llu valid, %llu not coprime, %llu failed "
                        "Kleinjung's check, %llu over the norm, %llu expansions failed; engine %.3f s, "
                        "candidates %llu dedup %llu matched %llu, max bucket %u; replays: %u bucket, %u "
                        "candidate, %u value, %u found; hash caps %u, arena fallbacks %u\n",
                        ads[idx].c_str(), res.records.size(), res.seconds, (unsigned long long)res.batches,
                        (unsigned long long)res.qroots_done, (unsigned long long)res.qroots_total,
                        (unsigned long long)res.found, (unsigned long long)res.found_peak,
                        (unsigned long long)res.admitted, (unsigned long long)res.valid,
                        (unsigned long long)res.not_coprime, (unsigned long long)res.crap,
                        (unsigned long long)res.filtered, (unsigned long long)res.expand_failed,
                        res.engine.engine_ms / 1000.0, (unsigned long long)res.engine.candidates,
                        (unsigned long long)res.engine.dedup, (unsigned long long)res.engine.matched,
                        res.engine.bucket_max, res.engine.bucket_grows, res.engine.candidate_grows,
                        res.engine.value_grows, res.engine.found_grows, res.engine.hash_caps,
                        res.engine.arena_fallbacks);
                fflush(log);
            }
            if (!interrupted && !hits.stopped()) {
                uint64_t s_idx;
                if (hits.first_reaching(target, s_idx))
                    hits.write_stop(s_idx, ads[s_idx]);
            }
            signal(SIGINT, SIG_DFL);
            if (interrupted) {
                Json e = Json::object();
                e.set("units_done", Json::integer((long long)hits.units().size()));
                run.status("stage1 interrupted", e);
                printf("stage 1 interrupted; rerun the same command to continue\n");
                return 3;
            }

            /* done: export the published hits, a unit at a time (a large run's file is
               several hundred MB) to a temporary name, synced, then renamed */
            const uint64_t published = hits.published();
            uint64_t polys = 0;
            const std::string n_line = "n: " + n.str() + "\n";
            const std::string ms_path = run.path("stage1/hits.ms"), tmp_path = ms_path + ".tmp";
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
            sync_path(run.path("stage1"), true);
            Json sum = Json::object();
            sum.set("n", Json::integer(n));
            sum.set("units", Json::integer((long long)ads.size()));
            sum.set("units_published", Json::integer((long long)published));
            sum.set("polynomials", Json::integer((long long)polys));
            sum.set("stopped_at", hits.stopped() ? Json::string(ads[hits.stop_idx()]) : Json());
            sum.set("hits_sha256", Json::string(ms_sha.hex()));
            run.write_atomic("stage1/summary.json", sum.dump() + "\n");
            run.status("stage1 complete", sum);
            printf("stage 1 complete: %llu polynomials from %llu units in %s\n", (unsigned long long)polys,
                   (unsigned long long)published, run.path("stage1/hits.ms").c_str());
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

// M2: size optimization against CADO, on both host paths: the exact host path
// (sopt/sopt_exact.h) and the fixed-width port with its exact fallback
// (sopt/sopt_batch.h). Built again with -DPS_TEST_GPU as test_sopt_gpu (Makefile), it
// checks the GPU path (sopt/sopt_gpu.h) instead. Stock mode checks CADO's
// coefficients, skew and stats on the following samples. Recovery mode checks
// added candidates against GMP and the stock objective:
//   - the 1,001 C188 effort-0 pairs of fixtures/numeric/c188_e0_sample.txt;
//   - the four polys s23_sopt sent to CADO (fixtures/sopt_fallback/);
//   - a slice of the c146 acceptance set at effort 0 and 50 (the full set is
//     tests/gate_sopt.sh).
// The constructed quarter-rotation fixture checks a changed result on all paths.
// --audit-gate GOT CADO EFFORT COUNT PREFIX compares a larger gate's pairs against
// CADO or, for inputs with added rational rotations, against the GMP recovery path
// and the stock objective. PREFIX=1 allows more reference pairs after COUNT.
// At most PS_TEST_THREADS threads (default 4).

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "core/poly.h"
#include "score/stats.h"
#include "sopt/sopt.h"
#include "sopt/sopt_batch.h"
#include "sopt/sopt_exact.h"
#include "sopt/sopt_output.h"
#include "sopt/sopt_port_host.h"
#ifdef PS_TEST_GPU
#include <memory>

#include "sopt/sopt_gpu.h"
#endif

using namespace ps;

namespace {

enum class Path { exact, port, gpu };

const char *path_name(Path p)
{
    return p == Path::exact ? "exact" : p == Path::port ? "port" : "gpu";
}

#ifdef PS_TEST_GPU
/* the batch the GPU device is opened with; smaller than an input, it makes run() split */
size_t gpu_batch = 4096;
#endif

/* every raw input optimized on one path; errors as "error: ..." in got */
std::vector<PolyPair> optimize(const std::vector<PolyPair> &raws, unsigned effort, Path path, bool recover_roots,
                               std::vector<std::string> &errors, size_t &fallbacks);

void check_rotation_recovery()
{
    using namespace ps::dev;
    // u, s and t all vanish. CADO kept rotation zero in this case.
    double zero_roots[DP_MAX];
    CHECK(stock_rotation_roots(zero_roots, 1, 5, 10, 10, 1, 1) == 1 && zero_roots[0] == 0.0);
    using A = SzRotationArith<8>;
    A::T a, b, c;
    double roots[DP_MAX] = {17.0};
    unsigned n = 1;
    A::set_si(a, 1);
    A::set_si(b, 0);
    A::set_si(c, 1);
    CHECK(append_rotation_roots<A>(roots, n, DP_MAX, a, b, c) && n == 1 && roots[0] == 17.0);
    A::set_si(c, -4);
    CHECK(append_rotation_roots<A>(roots, n, DP_MAX, a, b, c) && n == 3);
    CHECK(roots[0] == 17.0 && roots[1] == -2.0 && roots[2] == 2.0);
    double rationals[DP_MAX * sopt_rationals_per_root];
    unsigned nr = 0;
    append_rotation_rationals(rationals, nr, roots[1]);
    append_rotation_rationals(rationals, nr, roots[1]);
    CHECK(nr == 1 && rationals[0] == -2.0);
    n = 0;
    CHECK(!append_rotation_roots<A>(roots, n, 1, a, b, c) && n == 1);

    // x^2 - 1e10*x has one root at the positive bound. Shifting its constant
    // by -1 moves that root outside by less than one binary64 ulp.
    A::set_si(b, -10000000000L);
    A::set_si(c, 0);
    n = 0;
    CHECK(append_rotation_roots<A>(roots, n, DP_MAX, a, b, c) && n == 2);
    CHECK(roots[0] == 0.0 && roots[1] == 1e10);
    A::set_si(c, -1);
    n = 0;
    CHECK(append_rotation_roots<A>(roots, n, DP_MAX, a, b, c) && n == 1 && roots[0] < 0.0);
    A::set_si(b, 10000000000L);
    n = 0;
    CHECK(append_rotation_roots<A>(roots, n, DP_MAX, a, b, c) && n == 1 && roots[0] > 0.0);

    A::set_si(b, -2);
    A::set_si(c, 1);
    n = 0;
    CHECK(append_rotation_roots<A>(roots, n, DP_MAX, a, b, c) && n == 1 && roots[0] == 1.0);
    A::set_si(a, 0);
    CHECK(append_rotation_roots<A>(roots, n, DP_MAX, a, b, c) && n == 2 && roots[1] == 0.5);

    Int<2> f[6] = {}, g[2] = {};
    set_si(f[5], INT64_C(1) << 61);
    set_si(g[0], -(INT64_C(1) << 61));
    set_si(g[1], 1);
    n = 0;
    CHECK(!recover_port_rotation_roots(roots, n, DP_MAX, f, g));
}

int threads()
{
    const char *s = getenv("PS_TEST_THREADS");
    const int t = s ? atoi(s) : 4;
    return t > 0 ? t : 1;
}

std::vector<PolyPair> optimize(const std::vector<PolyPair> &raws, unsigned effort, Path path, bool recover_roots,
                               std::vector<std::string> &errors, size_t &fallbacks)
{
    std::vector<PolyPair> opts = raws;
    errors.assign(raws.size(), std::string());
    fallbacks = 0;
#ifdef PS_TEST_GPU
    if (path == Path::gpu) {
        /* one device at a time (each sizes its buffers from the free VRAM), reopened
         * when the options change; a GPU that can't be used fails the test */
        static std::unique_ptr<SoptGpu> device;
        static unsigned device_effort;
        static size_t device_batch;
        static bool device_recovers;
        if (!device || device_effort != effort || device_batch != gpu_batch || device_recovers != recover_roots) {
            device.reset();
            SoptGpuOptions options;
            options.recover_roots = recover_roots;
            SoptGpuOpen opened = SoptGpu::open(effort, gpu_batch, options);
            fputs(opened.report.c_str(), stderr);
            if (!opened.gpu) {
                fprintf(stderr, "test_sopt: GPU unusable: %s\n", opened.why.c_str());
                exit(1);
            }
            device = std::move(opened.gpu);
            device_effort = effort;
            device_batch = gpu_batch;
            device_recovers = recover_roots;
            fprintf(stderr, "test_sopt: %s\n", device->describe().c_str());
        }
        /* all at once: run() splits them into chunks of device->batch() itself */
        SoptBatchStats st;
        try {
            device->run(raws, opts, errors, threads(), st);
        } catch (const std::exception &e) {
            fprintf(stderr, "test_sopt: GPU failure: %s\n", e.what());
            exit(1);
        }
        fallbacks = st.fallbacks.size();
        return opts;
    }
#endif
    if (path == Path::port) {
        SoptBatchStats st;
        sopt_batch_cpu(raws, opts, errors, effort, threads(), st, recover_roots);
        fallbacks = st.fallbacks.size();
        return opts;
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads())
    for (size_t i = 0; i < raws.size(); i++) {
        try {
            size_optimization(opts[i].f, opts[i].g, raws[i].f, raws[i].g, effort, recover_roots);
        } catch (const std::exception &e) {
            errors[i] = e.what();
        }
    }
    return opts;
}

struct Pair {
    unsigned long index = 0;
    std::string raw_text; /* the echoed raw block, '# ' removed */
    std::string text;     /* the whole pair as printed, leading blank line included */
};

/* the pairs of an s23_sopt output file */
std::vector<Pair> read_pairs(const std::string &path)
{
    std::ifstream in(path);
    std::vector<Pair> out;
    std::string line;
    int part = 0; /* 1: raw block, 2: optimized block */
    while (std::getline(in, line)) {
        if (line.rfind("### Input raw polynomial (", 0) == 0) {
            out.emplace_back();
            out.back().index = strtoul(line.c_str() + 26, nullptr, 10);
            out.back().text = "\n" + line + "\n";
            part = 1;
            continue;
        }
        if (out.empty() || part == 0)
            continue;
        if (line.rfind("### Size-optimized", 0) == 0)
            part = 2;
        else if (part == 1 && line.rfind("# ", 0) == 0 && line.rfind("# skew:", 0) != 0)
            out.back().raw_text += line.substr(2) + "\n";
        if (!line.empty())
            out.back().text += line + "\n";
        if (part == 2 && line.rfind("# side ", 0) == 0)
            part = 0;
    }
    return out;
}

PolyPair parse(const std::string &text, ReadMode mode = ReadMode::Cado)
{
    std::istringstream in(text);
    PolyPair p;
    std::string err;
    if (read_poly_block(in, p, err, mode) != 1) {
        fprintf(stderr, "bad block: %s\n%s", err.c_str(), text.c_str());
        exit(1);
    }
    return p;
}

void check_quarter_rotation(Path path)
{
    std::ifstream in("fixtures/numeric/missed-quarter-rotation.poly");
    PolyPair raw;
    std::string error;
    if (read_poly_block(in, raw, error, ReadMode::Cado) != 1) {
        CHECK(false);
        return;
    }
    std::vector<std::string> errors;
    size_t fallbacks;
    const PolyPair opt = optimize({raw}, 0, path, true, errors, fallbacks).front();
    CHECK(errors.front().empty() && fallbacks == 0);
    PolyPair scored = opt;
    set_skewness_if_undefined(scored);
    // Only the root above 1/4 proposes the rotation 1/2. The old merge gave 42.533.
    CHECK(std::fabs(compute_expected_stats(scored).exp_E - 39.606) < 0.001);
    PolyPair exact = raw;
    size_optimization(exact.f, exact.g, raw.f, raw.g, 0);
    CHECK(format_sopt_pair(0, raw, opt, false) == format_sopt_pair(0, raw, exact, false));
}

struct GatePair {
    std::string text, raw;
    size_t opt = std::string::npos;
};

bool read_gate_pair(std::istream &in, GatePair &pair, size_t index)
{
    std::string line;
    if (!std::getline(in, line))
        return false;
    const std::string number = std::to_string(index);
    if (!line.empty() || !std::getline(in, line) || line != "### Input raw polynomial (" + number + ") ###")
        throw std::runtime_error("bad raw header at pair " + number);
    pair = {};
    pair.text = "\n" + line + "\n";
    while (std::getline(in, line)) {
        pair.text += line + "\n";
        if (pair.opt == std::string::npos) {
            if (line == "### Size-optimized polynomial (" + number + ") ###")
                pair.opt = pair.text.size();
            else if (line.rfind("# ", 0) != 0)
                break;
            else if (line.rfind("# skew:", 0) != 0)
                pair.raw += line.substr(2) + "\n";
        } else if (line.rfind("# side 1 lognorm ", 0) == 0) {
            return true;
        } else if (line.empty()) {
            break;
        }
    }
    throw std::runtime_error("incomplete pair " + number);
}

/* A changed stock pair must have a new rational candidate. Audit even when the
 * extra candidates happen to leave the winning polynomial unchanged. */
bool has_added_rational(const PolyPair &raw)
{
    using namespace ps::dev;
    if (raw.f.deg() != 5 || raw.g.deg() != 1)
        throw std::runtime_error("sopt gate requires a quintic and linear pair");
    double roots[DP_MAX];
    const auto &f = raw.f.c;
    const auto &g = raw.g.c;
    const unsigned stock = stock_rotation_roots(roots, mpz_get_d(f[5]), mpz_get_d(f[4]), mpz_get_d(f[3]),
                                               mpz_get_d(f[2]), mpz_get_d(g[1]), mpz_get_d(g[0]));
    unsigned n = stock;
    recover_host_rotation_roots(roots, n, raw.f, raw.g);
    double rationals[DP_MAX * sopt_rationals_per_root];
    unsigned nr = 0;
    for (unsigned i = 0; i < stock; ++i)
        append_rotation_rationals(rationals, nr, roots[i]);
    const unsigned stock_rationals = nr;
    for (unsigned i = stock; i < n; ++i)
        append_rotation_rationals(rationals, nr, roots[i]);
    return nr > stock_rationals;
}

void print_pair_difference(size_t index, const std::string &got, const std::string &want, const char *reference)
{
    std::istringstream got_in(got), want_in(want);
    std::string actual, expected;
    for (size_t line = 1;; ++line) {
        const bool a = static_cast<bool>(std::getline(got_in, actual));
        const bool b = static_cast<bool>(std::getline(want_in, expected));
        if (!a && !b)
            return;
        if (a != b || actual != expected) {
            fprintf(stderr, "sopt pair %zu, line %zu:\n- %s: %s\n+ output: %s\n", index, line,
                    reference, b ? expected.c_str() : "<end of pair>", a ? actual.c_str() : "<end of pair>");
            return;
        }
    }
}

double recovery_delta(PolyPair stock, PolyPair opt, double objective)
{
    const double stock_obj = L2_skew_lognorm(stock.f) + expected_rotation_gain(stock.f, stock.g);
    if (!std::isfinite(stock_obj) || !std::isfinite(objective) || objective > stock_obj + 1e-12)
        throw std::runtime_error("sopt objective worsened against stock");
    stock.skew = opt.skew = 0;
    set_skewness_if_undefined(stock);
    set_skewness_if_undefined(opt);
    const double delta = compute_expected_stats(opt).exp_E - compute_expected_stats(stock).exp_E;
    if (!std::isfinite(delta))
        throw std::runtime_error("non-finite full-precision exp_E difference");
    return delta;
}

bool report_exp_e(const char *name, const std::vector<double> &deltas)
{
    size_t better = 0, worse = 0;
    double worst = 0.0, total = 0.0;
    /* Sum in input order regardless of how the per-pair audit was scheduled. */
    for (double delta : deltas) {
        better += delta < 0;
        worse += delta > 0;
        worst = std::max(worst, delta);
        total += delta;
    }
    printf("%s: full-precision exp_E %zu improved, %zu worsened, largest regression %.9g nats, sum %+.9g nats\n",
           name, better, worse, worst, total);
    if (worst > 0.005)
        fprintf(stderr, "%s: WARNING: individual full-precision exp_E regression %.9g nats exceeds 0.005\n",
                name, worst);
    if (total > 1e-12)
        fprintf(stderr, "%s: FAILED: aggregate full-precision exp_E worsened by %.9g nats\n", name, total);
    return total <= 1e-12;
}

int audit_gate(const char *got_path, const char *want_path, unsigned effort, size_t count, bool prefix)
{
    std::ifstream got_in(got_path), want_in(want_path);
    std::string header;
    if (!std::getline(got_in, header) || !std::getline(want_in, header))
        throw std::runtime_error("missing sopt output header");

    struct Affected { size_t index; PolyPair raw, stock; std::string output; };
    std::vector<Affected> affected;
    GatePair got, want;
    size_t changed = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!read_gate_pair(got_in, got, i) || !read_gate_pair(want_in, want, i))
            throw std::runtime_error("too few sopt pairs");
        if (got.opt != want.opt || got.text.compare(0, got.opt, want.text, 0, want.opt)) {
            print_pair_difference(i, got.text, want.text, "CADO");
            throw std::runtime_error("raw bytes differ at pair " + std::to_string(i));
        }
        PolyPair raw = parse(want.raw);
        const bool differs = got.text != want.text;
        if (has_added_rational(raw))
            affected.push_back({i, std::move(raw), parse(want.text.substr(want.opt), ReadMode::Strict),
                                std::move(got.text)});
        else if (differs) {
            print_pair_difference(i, got.text, want.text, "CADO");
            throw std::runtime_error("stock bytes differ without recovery at pair " + std::to_string(i));
        }
        changed += differs;
    }
    if (got_in.peek() != EOF || (!prefix && want_in.peek() != EOF))
        throw std::runtime_error("extra sopt output after " + std::to_string(count) + " pairs");

    size_t errors = 0;
    std::vector<double> deltas(affected.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads()) reduction(+ : errors)
    for (size_t i = 0; i < affected.size(); ++i) {
        const auto &p = affected[i];
        try {
            PolyPair opt = p.raw;
            const double obj = size_optimization(opt.f, opt.g, p.raw.f, p.raw.g, effort);
            const std::string expected = format_sopt_pair(p.index, p.raw, opt, false);
            if (expected != p.output) {
                print_pair_difference(p.index, p.output, expected, "GMP");
                throw std::runtime_error("output differs from GMP");
            }
            deltas[i] = recovery_delta(p.stock, opt, obj);
        } catch (const std::exception &e) {
            fprintf(stderr, "sopt pair %zu: %s\n", p.index, e.what());
            ++errors;
        }
    }
    printf("gate_sopt: %zu pairs, %zu stock-byte matches, %zu recovery cases audited against GMP and the stock objective\n",
           count, count - changed, affected.size());
    const bool quality_ok = report_exp_e("gate_sopt", deltas);
    return errors != 0 || !quality_ok;
}

bool same_coefficients(const ZPoly &a, const ZPoly &b)
{
    return std::equal(a.c.begin(), a.c.end(), b.c.begin(), b.c.end(),
                      [](const Mpz &x, const Mpz &y) { return mpz_cmp(x, y) == 0; });
}

void check_recovery(const char *name, const std::vector<PolyPair> &raws, const std::vector<PolyPair> &stock,
                    unsigned effort, Path path)
{
    const std::string label = std::string(name) + " recovery (" + path_name(path) + ")";
    std::vector<std::string> errors;
    size_t fallbacks = 0;
    const auto recovered = optimize(raws, effort, path, true, errors, fallbacks);
    std::vector<double> deltas(raws.size());
    size_t bad = 0, affected = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads()) reduction(+ : bad, affected)
    for (size_t i = 0; i < raws.size(); ++i) {
        try {
            if (!errors[i].empty())
                throw std::runtime_error(errors[i]);
            const bool added = has_added_rational(raws[i]);
            PolyPair exact;
            if (added) {
                ++affected;
                const auto &raw = raws[i];
                exact = raw;
                const double obj = size_optimization(exact.f, exact.g, raw.f, raw.g, effort);
                deltas[i] = recovery_delta(stock[i], exact, obj);
            }
            const PolyPair &want = added ? exact : stock[i];
            if (!same_coefficients(recovered[i].f, want.f) || !same_coefficients(recovered[i].g, want.g))
                throw std::runtime_error(added ? "recovered coefficients differ from GMP"
                                               : "coefficients differ without an added rational");
        } catch (const std::exception &e) {
            fprintf(stderr, "%s pair %zu: %s\n", label.c_str(), i, e.what());
            ++bad;
        }
    }
    printf("%s: %zu/%zu affected inputs at effort %u; %zu exact fallbacks\n", label.c_str(), affected, raws.size(),
           effort, fallbacks);
    const bool quality_ok = report_exp_e(label.c_str(), deltas);
    CHECK(bad == 0 && quality_ok);
}

/* Compare the stock pairs to CADO before auditing recovery. */
void check_pairs(const char *name, const std::vector<Pair> &pairs, unsigned effort, Path path,
                 size_t expect_fallbacks)
{
    std::vector<PolyPair> raws;
    for (const Pair &p : pairs)
        raws.push_back(parse(p.raw_text));
    std::vector<std::string> errors;
    size_t fallbacks = 0;
    const std::vector<PolyPair> opts = optimize(raws, effort, path, false, errors, fallbacks);
    std::vector<std::string> got(pairs.size());
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads())
    for (size_t i = 0; i < pairs.size(); i++) {
        try {
            got[i] = errors[i].empty() ? format_sopt_pair(pairs[i].index, raws[i], opts[i], false)
                                       : "error: " + errors[i];
        } catch (const std::exception &e) {
            got[i] = std::string("error: ") + e.what();
        }
    }
    int bad = 0;
    for (size_t i = 0; i < pairs.size(); i++)
        if (got[i] != pairs[i].text && bad++ < 3)
            fprintf(stderr, "%s (%s) pair %lu:\n--- CADO%s--- port%s", name, path_name(path),
                    pairs[i].index, pairs[i].text.c_str(), got[i].c_str());
    CHECK(bad == 0 && !pairs.empty());
    CHECK(fallbacks == expect_fallbacks);
    printf("%s (%s): %zu polynomials at effort %u%s; %zu exact fallbacks\n", name, path_name(path),
           pairs.size(), effort, bad ? "" : ", all identical to CADO", fallbacks);
    if (bad == 0 && !pairs.empty())
        check_recovery(name, raws, opts, effort, path);
}

/* c146 acceptance rows: raw polynomial and CADO's results, as fields of the TSV */
void check_c146(size_t rows_e0, size_t rows_e50, Path path)
{
    std::string n;
    std::ifstream("fixtures/c146/n.txt") >> n;
    FILE *in = popen("gzip -dc fixtures/c146/sopt_sample.tsv.gz", "r");
    CHECK(in != nullptr);
    std::vector<std::vector<std::string>> rows;
    char buf[8192];
    std::vector<std::string> cols;
    while (fgets(buf, sizeof buf, in)) {
        std::string line(buf);
        if (!line.empty() && line.back() == '\n')
            line.pop_back();
        std::vector<std::string> f;
        std::istringstream s(line);
        std::string x;
        while (std::getline(s, x, '\t'))
            f.push_back(x);
        if (cols.empty())
            cols = f;
        else
            rows.push_back(f);
    }
    pclose(in);
    auto col = [&](const std::string &name) {
        for (size_t i = 0; i < cols.size(); i++)
            if (cols[i] == name)
                return i;
        fprintf(stderr, "c146 fixture: no column %s\n", name.c_str());
        exit(1);
    };
    for (unsigned effort : {0u, 50u}) {
        const std::string e = effort ? "e50_" : "e0_";
        std::vector<size_t> pick;
        for (size_t i = 0; i < rows.size() && pick.size() < (effort ? rows_e50 : rows_e0); i++)
            if (!effort || !rows[i][col("e50_Y0")].empty())
                pick.push_back(i);
        std::vector<std::string> want(pick.size()), got(pick.size());
        std::vector<PolyPair> raws(pick.size());
        for (size_t k = 0; k < pick.size(); k++) {
            const auto &r = rows[pick[k]];
            std::string raw = "n: " + n + "\nY0: " + r[col("raw_Y0")] + "\nY1: " + r[col("Y1")] + "\n";
            for (int i = 0; i <= 5; i++)
                raw += "c" + std::to_string(i) + ": " + r[col("raw_c" + std::to_string(i))] + "\n";
            raws[k] = parse(raw);
        }
        std::vector<std::string> errors;
        size_t fallbacks = 0;
        const std::vector<PolyPair> opts = optimize(raws, effort, path, false, errors, fallbacks);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads())
        for (size_t k = 0; k < pick.size(); k++) {
            const auto &r = rows[pick[k]];
            /* CADO's result as sopt prints it: Y0, c0..c5, skew, stats */
            std::string w = r[col(e + "Y0")];
            for (int i = 0; i <= 5; i++)
                w += " " + r[col(e + "c" + std::to_string(i))];
            /* the fixture keeps the printed stats as Python floats ("-2.1"); print them
             * back as sopt did (%1.3f skew, %1.2f stats) */
            auto v = [&](const char *c) { return strtod(r[col(e + c)].c_str(), nullptr); };
            char ws[256];
            snprintf(ws, sizeof ws, " %1.3f %1.2f %1.2f %1.2f %1.2f %s", v("skew"), v("lognorm"),
                     v("exp_E"), v("alpha"), v("proj"), r[col(e + "rroots")].c_str());
            want[k] = w + ws;
            try {
                if (!errors[k].empty())
                    throw std::runtime_error(errors[k]);
                PolyPair o = opts[k];
                o.skew = 0;
                set_skewness_if_undefined(o);
                const PolyStats st = compute_expected_stats(o);
                char s[256];
                snprintf(s, sizeof s, " %1.3f %1.2f %1.2f %1.2f %1.2f %u", o.skew, st.lognorm, st.exp_E,
                         st.alpha, st.alpha_proj, st.nrroots);
                std::string g = o.g.c[0].str();
                for (int i = 0; i <= 5; i++)
                    g += " " + o.f.c[i].str();
                got[k] = g + s;
            } catch (const std::exception &ex) {
                got[k] = std::string("error: ") + ex.what();
            }
        }
        int bad = 0;
        for (size_t k = 0; k < pick.size(); k++)
            if (want[k] != got[k] && bad++ < 3)
                fprintf(stderr, "c146 row %zu effort %u (%s):\n  CADO %s\n  port %s\n", pick[k], effort,
                        path_name(path), want[k].c_str(), got[k].c_str());
        CHECK(bad == 0 && !pick.empty());
        printf("c146 (%s): %zu polynomials at effort %u%s; %zu exact fallbacks\n", path_name(path),
               pick.size(), effort, bad ? "" : ", all identical to CADO", fallbacks);
        if (bad == 0 && !pick.empty())
            check_recovery("c146", raws, opts, effort, path);
    }
}

/* |g0| < |f5|: CADO's integer skew truncates to 0 and its sopt aborts; ours is 1
 * (sopt/sopt_skew.h), so every path optimizes the pair, the port without falling back,
 * and they agree */
void check_skew_floor(Path path)
{
    const PolyPair raw = parse("n: 243457\nY0: -3\nY1: 1\nc0: 19\nc1: 17\nc2: 13\nc3: -11\nc4: 7\n"
                               "c5: 1000\n");
    std::vector<std::string> errors, want_errors;
    size_t fallbacks = 0, unused = 0;
    for (unsigned effort : {0u, 50u}) {
        const std::vector<PolyPair> want = optimize({raw}, effort, Path::exact, true, want_errors, unused);
        const std::vector<PolyPair> got = optimize({raw}, effort, path, true, errors, fallbacks);
        CHECK(want_errors[0].empty() && errors[0].empty());
        CHECK(format_sopt_pair(0, raw, got[0], false) == format_sopt_pair(0, raw, want[0], false));
        CHECK(fallbacks == 0);
    }
    printf("skew_floor (%s): |g0| < |f5| optimized at effort 0 and 50, as on the exact path\n",
           path_name(path));
}

} // namespace

int main(int argc, char **argv)
{
    if (argc == 7 && std::string(argv[1]) == "--audit-gate") {
        try {
            return audit_gate(argv[2], argv[3], std::stoul(argv[4]), std::stoull(argv[5]), std::stoi(argv[6]) != 0);
        } catch (const std::exception &e) {
            fprintf(stderr, "gate_sopt: %s\n", e.what());
            return 1;
        }
    }
    check_rotation_recovery();
    /* test_sopt [E0_ROWS E50_ROWS [exact|port|gpu]]: the c146 slice sizes (default 200
     * and 20) and which path runs (default exact and port; gpu, and only gpu, in
     * test_sopt_gpu) */
    const size_t e0 = argc > 1 ? (size_t)atol(argv[1]) : 200, e50 = argc > 2 ? (size_t)atol(argv[2]) : 20;
#ifdef PS_TEST_GPU
    std::vector<Path> paths{Path::gpu};
#else
    std::vector<Path> paths{Path::exact, Path::port};
#endif
    if (argc > 3) {
        const std::string a = argv[3];
        if (a == "exact")
            paths = {Path::exact};
        else if (a == "port")
            paths = {Path::port};
#ifdef PS_TEST_GPU
        else if (a == "gpu")
            paths = {Path::gpu};
#endif
        else {
            fprintf(stderr, "test_sopt: unknown path %s\n", a.c_str());
            return 2;
        }
    }
    std::vector<Pair> fallback;
    for (const char *f : {"c180_1040095", "c188_423956", "c188_816790", "c188_829261"}) {
        const auto v = read_pairs(std::string("fixtures/sopt_fallback/") + f + ".sopt_e0.txt");
        fallback.insert(fallback.end(), v.begin(), v.end());
    }
    const auto sample = read_pairs("fixtures/numeric/c188_e0_sample.txt");
    for (Path path : paths) {
        /* the port flags all four fallback polys (that's why they are fixtures) */
        check_pairs("sopt_fallback", fallback, 0, path, path == Path::exact ? 0 : 4);
        check_pairs("c188_e0_sample", sample, 0, path, 0);
        check_c146(e0, e50, path);
        check_skew_floor(path);
        check_quarter_rotation(path);
#ifdef PS_TEST_GPU
        if (path == Path::gpu) {
            /* run() over more polys than the device's batch, in chunks; and over none */
            gpu_batch = 300;
            check_pairs("c188_e0_sample, chunks of 300", sample, 0, path, 0);
            std::vector<std::string> errors;
            size_t fallbacks = 0;
            CHECK(optimize({}, 0, path, true, errors, fallbacks).empty() && errors.empty());
            gpu_batch = 4096;
        }
#endif
    }
    return check_done("test_sopt");
}

// M2: size optimization against CADO, on both host paths: the exact host path
// (sopt/sopt_exact.h) and the fixed-width port with its exact fallback
// (sopt/sopt_batch.h). Built again with -DPS_TEST_GPU as test_sopt_gpu (Makefile), it
// checks the GPU path (sopt/sopt_gpu.h) instead. Each output must be the text s23_sopt printed (CADO's result:
// coefficients, skew and stats line):
//   - the 1,001 C188 effort-0 pairs of fixtures/numeric/c188_e0_sample.txt;
//   - the four polys s23_sopt sent to CADO (fixtures/sopt_fallback/);
//   - a slice of the c146 acceptance set at effort 0 and 50 (the full set is
//     tests/gate_sopt.sh).
// At most PS_TEST_THREADS threads (default 4).

#include <omp.h>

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
#include "sopt/sopt_batch.h"
#include "sopt/sopt_exact.h"
#include "sopt/sopt_output.h"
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
std::vector<PolyPair> optimize(const std::vector<PolyPair> &raws, unsigned effort, Path path,
                               std::vector<std::string> &errors, size_t &fallbacks);

int threads()
{
    const char *s = getenv("PS_TEST_THREADS");
    const int t = s ? atoi(s) : 4;
    return t > 0 ? t : 1;
}

std::vector<PolyPair> optimize(const std::vector<PolyPair> &raws, unsigned effort, Path path,
                               std::vector<std::string> &errors, size_t &fallbacks)
{
    std::vector<PolyPair> opts = raws;
    errors.assign(raws.size(), std::string());
    fallbacks = 0;
#ifdef PS_TEST_GPU
    if (path == Path::gpu) {
        /* one device at a time (each sizes its buffers from the free VRAM), reopened
         * when the effort changes; a GPU that can't be used fails the test */
        static std::unique_ptr<SoptGpu> device;
        static unsigned device_effort;
        static size_t device_batch;
        if (!device || device_effort != effort || device_batch != gpu_batch) {
            device.reset();
            SoptGpuOpen opened = SoptGpu::open(effort, gpu_batch, SoptGpuOptions());
            fputs(opened.report.c_str(), stderr);
            if (!opened.gpu) {
                fprintf(stderr, "test_sopt: GPU unusable: %s\n", opened.why.c_str());
                exit(1);
            }
            device = std::move(opened.gpu);
            device_effort = effort;
            device_batch = gpu_batch;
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
        sopt_batch_cpu(raws, opts, errors, effort, threads(), st);
        fallbacks = st.fallbacks.size();
        return opts;
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads())
    for (size_t i = 0; i < raws.size(); i++) {
        try {
            size_optimization(opts[i].f, opts[i].g, raws[i].f, raws[i].g, effort);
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

PolyPair parse(const std::string &text)
{
    std::istringstream in(text);
    PolyPair p;
    std::string err;
    if (read_poly_block(in, p, err, ReadMode::Cado) != 1) {
        fprintf(stderr, "bad block: %s\n%s", err.c_str(), text.c_str());
        exit(1);
    }
    return p;
}

/* optimize every raw input and compare the printed pair */
void check_pairs(const char *name, const std::vector<Pair> &pairs, unsigned effort, Path path,
                 size_t expect_fallbacks)
{
    std::vector<PolyPair> raws;
    for (const Pair &p : pairs)
        raws.push_back(parse(p.raw_text));
    std::vector<std::string> errors;
    size_t fallbacks = 0;
    const std::vector<PolyPair> opts = optimize(raws, effort, path, errors, fallbacks);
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
        const std::vector<PolyPair> opts = optimize(raws, effort, path, errors, fallbacks);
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
        const std::vector<PolyPair> want = optimize({raw}, effort, Path::exact, want_errors, unused);
        const std::vector<PolyPair> got = optimize({raw}, effort, path, errors, fallbacks);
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
#ifdef PS_TEST_GPU
        if (path == Path::gpu) {
            /* run() over more polys than the device's batch, in chunks; and over none */
            gpu_batch = 300;
            check_pairs("c188_e0_sample, chunks of 300", sample, 0, path, 0);
            std::vector<std::string> errors;
            size_t fallbacks = 0;
            CHECK(optimize({}, 0, path, errors, fallbacks).empty() && errors.empty());
            gpu_batch = 4096;
        }
#endif
    }
    return check_done("test_sopt");
}

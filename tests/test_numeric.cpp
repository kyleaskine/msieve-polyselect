// M1 gate: the scoring core reproduces CADO's values in fixtures/numeric/ bit for bit
// (tools/reference/ref_dump wrote them from the CADO build the goldens came from), and
// the e0 stats lines of the C188 sample character for character. Also msieve SVN 839's E
// at its best skew against the aliquot tracker's skewopt (tools/skewopt_golden.py).
//
// Runs on at most PS_TEST_THREADS threads (default 4): the user's stage 1 host thread
// is sensitive to CPU contention.

#include <omp.h>

#include <cmath>
#include <cstdio>
#include <exception>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "core/poly.h"
#include "score/alpha.h"
#include "score/msieve_poly.h"
#include "score/murphy.h"
#include "score/rho.h"
#include "score/stats.h"

using namespace ps;

namespace {

struct Dump {
    std::vector<std::string> cols;
    std::vector<std::vector<std::string>> rows;
    double Bf = 0, Bg = 0, area = 0;
};

Dump read_dump(const std::string &path)
{
    Dump d;
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(1);
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("#index", 0) == 0 || line.rfind("#x", 0) == 0 || line.rfind("#logK", 0) == 0) {
            std::istringstream s(line.substr(1));
            std::string c;
            while (std::getline(s, c, '\t'))
                d.cols.push_back(c);
        } else if (line.rfind("# MurphyE Bf ", 0) == 0) {
            char bf[64], bg[64], area[64];
            if (sscanf(line.c_str(), "# MurphyE Bf %63s Bg %63s area %63s", bf, bg, area) == 3) {
                d.Bf = strtod(bf, nullptr);
                d.Bg = strtod(bg, nullptr);
                d.area = strtod(area, nullptr);
            }
        } else if (!line.empty() && line[0] != '#') {
            std::vector<std::string> row;
            std::istringstream s(line);
            std::string c;
            while (std::getline(s, c, '\t'))
                row.push_back(c);
            d.rows.push_back(row);
        }
    }
    return d;
}

std::vector<PolyPair> read_polys(const std::vector<std::string> &paths)
{
    std::vector<PolyPair> out;
    for (const std::string &path : paths) {
        std::ifstream in(path);
        if (!in) {
            fprintf(stderr, "cannot open %s\n", path.c_str());
            exit(1);
        }
        PolyPair p;
        std::string err;
        int r;
        while ((r = read_poly_block(in, p, err, ReadMode::Cado)) > 0)
            out.push_back(p);
        if (r < 0) {
            fprintf(stderr, "%s: %s\n", path.c_str(), err.c_str());
            exit(1);
        }
    }
    return out;
}

/* every value the dump has a column for, computed by the port */
std::map<std::string, double> compute(PolyPair p, bool keep_skew, const Dump &d)
{
    std::map<std::string, double> v;
    if (!keep_skew)
        p.skew = 0;
    set_skewness_if_undefined(p);
    const PolyStats st = compute_expected_stats(p);
    const double L2s = L2_skewness(p.f);
    const double n = L2_lognorm(p.f, L2s);
    v["nrroots"] = st.nrroots;
    v["skew"] = p.skew;
    v["L2_skew"] = L2s;
    v["lognorm"] = st.lognorm;
    v["lognorm_at_L2_skew"] = n;
    v["alpha_f"] = st.alpha;
    v["alpha_g"] = get_alpha(p.g, ALPHA_BOUND);
    v["alpha_proj_B"] = st.alpha_proj;
    v["alpha_proj_100"] = get_alpha_projective(p.f, ALPHA_BOUND_SMALL);
    v["alpha_affine_B"] = get_alpha_affine(p.f, ALPHA_BOUND);
    double S = 1.0;
    for (int i = 0; i < 3; i++) {
        RotationSpace r{0, 0};
        if (2 * i < p.f.deg()) {
            expected_growth(r, p.f, p.g, i, n + NORM_MARGIN, L2s);
            S *= r.kmax - r.kmin + 1.0;
        }
        v["kmin" + std::to_string(i)] = r.kmin;
        v["kmax" + std::to_string(i)] = r.kmax;
    }
    v["expected_alpha_logS"] = expected_alpha(log(S));
    v["rotation_gain"] = expected_rotation_gain(p.f, p.g);
    v["exp_E"] = st.exp_E;
    for (const std::string &c : d.cols)
        if (c.rfind("murphy_K", 0) == 0)
            v[c] = murphy_e(p, d.Bf, d.Bg, d.area, atoi(c.c_str() + 8));
    return v;
}

int threads()
{
    const char *s = getenv("PS_TEST_THREADS");
    const int t = s ? atoi(s) : 4;
    return t > 0 ? t : 1;
}

/* compare every column of every row; report per-column mismatch counts */
void check_polys(const char *name, const std::string &dump_path,
                 const std::vector<std::string> &poly_paths, bool keep_skew)
{
    const Dump d = read_dump(dump_path);
    const std::vector<PolyPair> polys = read_polys(poly_paths);
    CHECK(d.rows.size() == polys.size());
    if (d.rows.size() != polys.size()) {
        fprintf(stderr, "%s: %zu dump rows, %zu polynomials\n", name, d.rows.size(), polys.size());
        return;
    }
    std::vector<std::map<std::string, double>> got(polys.size());
    std::vector<std::string> errors(polys.size());
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads())
    for (size_t i = 0; i < polys.size(); i++) {
        try {
            got[i] = compute(polys[i], keep_skew, d);
        } catch (const std::exception &e) {
            errors[i] = e.what();
        }
    }
    std::map<std::string, int> bad;
    int shown = 0, failed = 0;
    for (size_t i = 0; i < polys.size(); i++) {
        if (!errors[i].empty()) {
            if (failed++ < 5)
                fprintf(stderr, "%s row %zu: %s\n", name, i, errors[i].c_str());
            continue;
        }
        if (d.rows[i].size() != d.cols.size()) {
            CHECK(d.rows[i].size() == d.cols.size());
            continue;
        }
        for (size_t c = 1; c < d.cols.size(); c++) {
            const std::string &col = d.cols[c];
            const double want = strtod(d.rows[i][c].c_str(), nullptr);
            const double have = got[i].at(col);
            if (!same_bits(want, have)) {
                bad[col]++;
                if (shown++ < 12)
                    fprintf(stderr, "%s row %zu %s: CADO %a port %a\n", name, i, col.c_str(), want,
                            have);
            }
        }
    }
    CHECK(failed == 0);
    for (auto &kv : bad) {
        fprintf(stderr, "%s: column %s differs in %d of %zu rows\n", name, kv.first.c_str(),
                kv.second, polys.size());
        check_failures++;
    }
    printf("%s: %zu polynomials x %zu columns%s\n", name, polys.size(), d.cols.size() - 1,
           bad.empty() && !failed ? ", all bit-identical" : "");
}

/* the e0 stats lines s23_sopt printed (CADO's cado_poly_fprintf_stats), as text */
void check_stats_text(const std::string &path)
{
    std::vector<std::string> printed;
    {
        std::ifstream in(path);
        std::string line;
        bool out = false;
        while (std::getline(in, line)) {
            if (line.rfind("### Size-optimized", 0) == 0)
                out = true;
            else if (line.rfind("### Input", 0) == 0)
                out = false;
            else if (out && line.rfind("# side ", 0) == 0)
                printed.push_back(line + "\n");
        }
    }
    const std::vector<PolyPair> polys = read_polys({path});
    CHECK(printed.size() == polys.size());
    std::vector<std::string> mine(polys.size()), printed_poly(polys.size());
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads())
    for (size_t i = 0; i < polys.size(); i++) {
        try {
            PolyPair p = polys[i];
            p.skew = 0;
            set_skewness_if_undefined(p);
            mine[i] = format_stats(compute_expected_stats(p));
            char *buf = nullptr;
            size_t len = 0;
            FILE *mem = open_memstream(&buf, &len);
            print_cado_poly(mem, p);
            fclose(mem);
            printed_poly[i].assign(buf, len);
            free(buf);
        } catch (const std::exception &e) {
            mine[i] = std::string("error: ") + e.what();
        }
    }
    /* s23_sopt printed each output block with CADO's cado_poly_fprintf */
    std::vector<std::string> blocks;
    {
        std::ifstream in(path);
        std::string line, cur;
        bool out = false;
        while (std::getline(in, line)) {
            if (line.rfind("### Size-optimized", 0) == 0) {
                out = true;
                cur.clear();
            } else if (line.rfind("### Input", 0) == 0)
                out = false;
            else if (out && line.rfind("# side ", 0) == 0) {
                blocks.push_back(cur);
                out = false;
            } else if (out)
                cur += line + "\n";
        }
    }
    CHECK(blocks.size() == polys.size());
    int bad_poly = 0;
    for (size_t i = 0; i < polys.size() && i < blocks.size(); i++)
        if (printed_poly[i] != blocks[i] && bad_poly++ < 3)
            fprintf(stderr, "print_cado_poly row %zu:\n  CADO\n%s  port\n%s", i, blocks[i].c_str(),
                    printed_poly[i].c_str());
    CHECK(bad_poly == 0);
    printf("c188 e0 output blocks (print_cado_poly): %zu%s\n", polys.size(),
           bad_poly ? "" : ", all identical");
    int bad = 0;
    for (size_t i = 0; i < polys.size() && i < printed.size(); i++)
        if (mine[i] != printed[i]) {
            if (bad++ < 5)
                fprintf(stderr, "stats text row %zu:\n  CADO %s  port %s", i, printed[i].c_str(),
                        mine[i].c_str());
        }
    CHECK(bad == 0);
    printf("c188 e0 stats text: %zu lines%s\n", polys.size(), bad ? "" : ", all identical");
}

/* dp_mul against CADO's double_poly_mul: t*t with t = f mod x^4, and f*g. The skewness
 * columns can't tell a fused product from an unfused one (one factor is linear). */
void check_dpoly_mul(const std::string &dump_path, const std::string &poly_path)
{
    const Dump d = read_dump(dump_path);
    const std::vector<PolyPair> polys = read_polys({poly_path});
    CHECK(d.rows.size() == polys.size() && d.cols.size() == 15);
    if (d.rows.size() != polys.size() || d.cols.size() != 15)
        return;
    for (const auto &row : d.rows)
        if (row.size() != 15) {
            CHECK(row.size() == 15);
            return;
        }
    int bad = 0;
    for (size_t i = 0; i < polys.size() && i < d.rows.size(); i++) {
        const DPoly F = dpoly_from(polys[i].f), G = dpoly_from(polys[i].g);
        DPoly T = F, tt, fg;
        dp_cleandeg(T, 3);
        dp_mul(tt, T, T);
        dp_mul(fg, F, G);
        for (int k = 0; k <= 6; k++) {
            const double want_tt = strtod(d.rows[i][1 + k].c_str(), nullptr);
            const double want_fg = strtod(d.rows[i][8 + k].c_str(), nullptr);
            const double have_tt = k <= tt.deg ? tt.c[k] : 0.0, have_fg = fg.c[k];
            if ((!same_bits(want_tt, have_tt) || !same_bits(want_fg, have_fg)) && bad++ < 5)
                fprintf(stderr, "dp_mul row %zu k %d: CADO %a %a port %a %a\n", i, k, want_tt,
                        want_fg, have_tt, have_fg);
        }
    }
    CHECK(bad == 0);
    printf("dp_mul: %zu products%s\n", 2 * polys.size(), bad ? "" : ", all bit-identical");
}

/* a one-argument function over the x column of a grid dump */
template <typename F> void check_grid(const char *name, const std::string &path, F fn)
{
    const Dump d = read_dump(path);
    int bad = 0;
    for (const auto &row : d.rows) {
        if (row.size() < 2) {
            CHECK(row.size() >= 2);
            continue;
        }
        const double x = strtod(row[0].c_str(), nullptr), want = strtod(row[1].c_str(), nullptr);
        const double have = fn(x);
        if (!same_bits(want, have) && bad++ < 5)
            fprintf(stderr, "%s(%a): CADO %a port %a\n", name, x, want, have);
    }
    CHECK(bad == 0 && !d.rows.empty());
    printf("%s: %zu points%s\n", name, d.rows.size(), bad ? "" : ", all bit-identical");
}

/* msieve SVN 839's E at its best skew (src/score/msieve_poly.cpp) against the aliquot
   tracker's skewopt on every polynomial of fixtures/numeric/skewopt.tsv
   (tools/skewopt_golden.py), its printed text character for character */
void check_skewopt(const std::string &tsv)
{
    std::ifstream in(tsv);
    CHECK((bool)in);
    struct Row {
        std::string file, skew, e;
        int block;
    };
    std::vector<Row> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#' || line.rfind("file\t", 0) == 0)
            continue;
        std::istringstream ss(line);
        Row r;
        ss >> r.file >> r.block >> r.skew >> r.e;
        rows.push_back(r);
    }
    std::map<std::string, std::vector<PolyPair>> polys;
    for (const Row &r : rows)
        if (!polys.count(r.file)) {
            std::ifstream pin(r.file);
            PolyPair p;
            std::string err;
            int k;
            while ((k = read_poly_block(pin, p, err, ReadMode::Strict)) > 0)
                polys[r.file].push_back(p);
            if (k < 0)
                fprintf(stderr, "%s: %s\n", r.file.c_str(), err.c_str());
            CHECK(k == 0);
        }
    std::vector<std::string> have(rows.size());
#pragma omp parallel for schedule(dynamic) num_threads(threads())
    for (size_t i = 0; i < rows.size(); i++) {
        const std::vector<PolyPair> &v = polys[rows[i].file];
        if ((size_t)rows[i].block >= v.size())
            continue;
        const msieve839::Analysis a = msieve839::best_skew(v[rows[i].block].f, v[rows[i].block].g);
        char buf[96];
        snprintf(buf, sizeof buf, "%.5f %.8e", a.skew, a.e);
        have[i] = buf;
    }
    int bad = 0;
    for (size_t i = 0; i < rows.size(); i++) {
        const std::string want = rows[i].skew + " " + rows[i].e;
        if (have[i] != want && bad++ < 5)
            fprintf(stderr, "skewopt %s block %d: tracker %s, port %s\n", rows[i].file.c_str(), rows[i].block,
                    want.c_str(), have[i].c_str());
    }
    CHECK(bad == 0 && !rows.empty());
    printf("skewopt: %zu polynomials%s\n", rows.size(), bad ? "" : ", best skew and E as the tracker prints them");
}

} // namespace

int main()
{
    const std::string N = "fixtures/numeric/";
    check_grid("dickman_rho", N + "dickman_rho.dump.tsv", [](double x) { return dickman_rho(x); });
    check_grid("expected_alpha", N + "expected_alpha.dump.tsv",
               [](double x) { return expected_alpha(x); });
    check_dpoly_mul(N + "dpoly_mul.dump.tsv", N + "c188_e0_sample.txt");
    check_polys("c188_e0_sample", N + "c188_e0_sample.dump.tsv", {N + "c188_e0_sample.txt"}, false);
    check_polys("sopt_fallback", N + "sopt_fallback.dump.tsv",
                {"fixtures/sopt_fallback/c180_1040095.sopt_e0.txt",
                 "fixtures/sopt_fallback/c188_423956.sopt_e0.txt",
                 "fixtures/sopt_fallback/c188_816790.sopt_e0.txt",
                 "fixtures/sopt_fallback/c188_829261.sopt_e0.txt"},
                false);
    check_polys("c188_final", N + "c188_final.dump.tsv", {N + "c188_final.poly"}, true);
    check_polys("c194_final", N + "c194_final.dump.tsv", {N + "c194_final.poly"}, true);
    check_stats_text(N + "c188_e0_sample.txt");
    check_skewopt(N + "skewopt.tsv");
    return check_done("test_numeric");
}

// legacy-v1 text rules against the Python reference: repr(float) on 22k values
// (fixtures/policy/float_repr.tsv, written by tools/policy_goldens.py), cado_poly_text
// rewriting the golden runs' scores/final.poly byte for byte, an msieve_ms_line from
// the C188 run, and content normalization.

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "core/poly.h"
#include "policy/legacy_v1.h"
#include "score/stats.h"

using namespace ps;

namespace {

void check_float_repr()
{
    std::ifstream in("fixtures/policy/float_repr.tsv");
    CHECK(in.good());
    std::string line;
    int n = 0, bad = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        const size_t tab = line.find('\t');
        const double x = strtod(line.substr(0, tab).c_str(), nullptr);
        const std::string want = line.substr(tab + 1), have = py_float_repr(x);
        n++;
        if (want != have && bad++ < 8)
            fprintf(stderr, "repr(%a): Python %s port %s\n", x, want.c_str(), have.c_str());
    }
    CHECK(bad == 0 && n > 20000);
    printf("py_float_repr: %d values%s\n", n, bad ? "" : ", all identical to Python");
}

/* gpu_pipeline.py writes score pools as '\n'.join(cado_poly_text(row)) */
void check_poly_text(const std::string &path)
{
    std::ifstream in(path);
    std::stringstream whole;
    whole << in.rdbuf();
    const std::string want = whole.str();
    std::istringstream blocks(want);
    PolyPair p;
    std::string err, have;
    int r, n = 0;
    while ((r = read_poly_block(blocks, p, err, ReadMode::Strict)) > 0) {
        if (n++)
            have += "\n";
        have += cado_poly_text(p, true);
    }
    CHECK(r == 0 && n > 300);
    CHECK(have == want);
    printf("cado_poly_text: %s, %d polynomials%s\n", path.c_str(), n,
           have == want ? ", byte-identical" : " DIFFER");
}

/* the first line of the C188 run's pipeline/resopt_msieve_sorted.ms and its
 * polynomial from pipeline/resopt_output.txt */
void check_ms_line()
{
    const char *poly = "n: 10853022400234339628541630780419541874592072864346207074696886454553515207"
                       "304572996059929771889969774298549799299273829405433805547976775299577722236"
                       "678081255850553085143475951798036515427\n"
                       "Y0: -2461437005710274327460612864358215848\n"
                       "Y1: 148424444714941876990879\n"
                       "c0: -1916446599929605493354720477855251786772105\n"
                       "c1: -363203282106790481076938253594757255\n"
                       "c2: 99622435016171191809129780731\n"
                       "c3: 2419837373106773538727\n"
                       "c4: 189252031509830\n"
                       "c5: -600600\n"
                       "skew: 16661903.942\n";
    const std::string want =
        "-600600 189252031509830 2419837373106773538727 99622435016171191809129780731 "
        "-363203282106790481076938253594757255 -1916446599929605493354720477855251786772105 "
        "148424444714941876990879 -2461437005710274327460612864358215848 -2.57 49.73 0";
    std::istringstream in(poly);
    PolyPair p;
    std::string err;
    CHECK(read_poly_block(in, p, err, ReadMode::Strict) == 1);
    p.skew = 0; /* as sopt's stats: the skew is recomputed */
    set_skewness_if_undefined(p);
    const PolyStats s = compute_expected_stats(p);
    const std::string have = msieve_ms_line(p, s.alpha_proj, s.exp_E);
    CHECK(have == want);
    if (have != want)
        fprintf(stderr, "msieve_ms_line:\n  reference %s\n  port      %s\n", want.c_str(),
                have.c_str());
    printf("msieve_ms_line: C188 example%s\n", have == want ? " identical" : " DIFFERS");
}

void check_normalize()
{
    std::istringstream in("n: 1000003\nY0: -7\nY1: 3\nc0: 12\nc1: -18\nc2: 30\nc3: 6\n");
    PolyPair p;
    std::string err;
    CHECK(read_poly_block(in, p, err, ReadMode::Strict) == 1);
    const Mpz c = normalize_content(p);
    CHECK(mpz_cmp_ui(c.get(), 6) == 0);
    CHECK(mpz_cmp_si(p.f.c[0].get(), 2) == 0 && mpz_cmp_si(p.f.c[1].get(), -3) == 0 &&
          mpz_cmp_si(p.f.c[2].get(), 5) == 0 && mpz_cmp_si(p.f.c[3].get(), 1) == 0);
    /* content sharing a factor with n is an error, as normalize_row raises */
    std::istringstream bad("n: 1000002\nY0: -7\nY1: 3\nc0: 12\nc1: -18\nc2: 30\nc3: 6\n");
    CHECK(read_poly_block(bad, p, err, ReadMode::Strict) == 1);
    bool threw = false;
    try {
        normalize_content(p);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);
    /* n missing or <= 1 is an error, as normalize_row raises */
    std::istringstream non("Y0: -7\nY1: 3\nc0: 12\nc1: -18\nc2: 30\nc3: 6\n");
    CHECK(read_poly_block(non, p, err, ReadMode::Strict) == 1);
    threw = false;
    try {
        normalize_content(p);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);
    /* a zero leading cN key still counts toward Python's degree */
    std::istringstream z("n: 1000003\nY0: -7\nY1: 3\nc0: 2\nc1: -3\nc2: 5\nc3: 1\nc4: 0\n");
    CHECK(read_poly_block(z, p, err, ReadMode::Strict) == 1);
    CHECK(p.f.deg() == 3 && p.declared_deg == 4);
    CHECK(cado_poly_text(p, false) == "n: 1000003\nY0: -7\nY1: 3\nc0: 2\nc1: -3\nc2: 5\nc3: 1\nc4: 0\n");
    CHECK(msieve_ms_line(p, -1.5, 30.25) == "0 1 5 -3 2 3 -7 -1.50 30.25 0");
    printf("normalize_content, declared degree: ok\n");
}

} // namespace

int main()
{
    check_float_repr();
    check_poly_text("fixtures/numeric/c188_final.poly");
    check_poly_text("fixtures/numeric/c194_final.poly");
    check_ms_line();
    check_normalize();
    return check_done("test_policy");
}

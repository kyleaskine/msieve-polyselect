// Core polynomial operations: exact translation (against direct evaluation, and
// round trip), the resultant check on every golden polynomial (Res(f, g) is a nonzero
// multiple of n and survives translation), and its failure on a perturbed poly.

#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "core/poly.h"
#include "score/alpha.h"
#include "score/scorer.h"

using namespace ps;

namespace {

std::vector<PolyPair> read_all(const std::string &path)
{
    std::ifstream in(path);
    std::vector<PolyPair> out;
    PolyPair p;
    std::string err;
    int r;
    while ((r = read_poly_block(in, p, err, ReadMode::Strict)) > 0)
        out.push_back(p);
    CHECK(r == 0);
    return out;
}

void eval(Mpz &out, const ZPoly &f, mpz_srcptr x)
{
    mpz_set_ui(out, 0);
    for (int i = f.deg(); i >= 0; i--) {
        mpz_mul(out, out, x);
        mpz_add(out, out, f.c[i]);
    }
}


int read_one(const std::string &text, PolyPair &p, std::string &err, ReadMode mode)
{
    std::istringstream in(text);
    return read_poly_block(in, p, err, mode);
}

/* the review's failure paths: reader modes, non-square-free input, bounds */
void check_failure_paths(const PolyPair &good)
{
    PolyPair p;
    std::string err;
    const std::string n = "n: " + good.n.str() + "\n";
    std::string body;
    body += "Y0: " + good.g.c[0].str() + "\nY1: " + good.g.c[1].str() + "\n";
    for (int i = 0; i <= good.f.deg(); i++)
        body += "c" + std::to_string(i) + ": " + good.f.c[i].str() + "\n";

    /* CADO mode ignores keys it doesn't use and accepts N */
    CHECK(read_one("type: gnfs\nN: " + good.n.str() + "\n" + body + "lpb0: 32\n", p, err,
                   ReadMode::Cado) == 1);
    CHECK(p.has_n && mpz_cmp(p.n, good.n) == 0);
    /* strict mode refuses an unknown key */
    CHECK(read_one(n + "type: gnfs\n" + body, p, err, ReadMode::Strict) == -1);
    /* CADO mode requires N and a consistent pair */
    CHECK(read_one(body, p, err, ReadMode::Cado) == -1);
    std::string off = n + body;
    off.replace(off.find("c0: "), 4, "c0: 1");
    CHECK(read_one(off, p, err, ReadMode::Cado) == -1);
    /* degree above MAX_DEGREE_F is refused in both modes */
    CHECK(read_one(n + body + "c7: 1\n", p, err, ReadMode::Strict) == -1);
    CHECK(read_one(n + body + "c7: 1\n", p, err, ReadMode::Cado) == -1);

    /* CADO mode divides the content out, as cado_poly_set_plist does; strict keeps it */
    std::string scaled = "Y0: " + good.g.c[0].str() + "\nY1: " + good.g.c[1].str() + "\n";
    for (int i = 0; i <= good.f.deg(); i++) {
        Mpz c;
        mpz_mul_ui(c, good.f.c[i], 6);
        scaled += "c" + std::to_string(i) + ": " + c.str() + "\n";
    }
    CHECK(read_one(n + scaled, p, err, ReadMode::Cado) == 1);
    for (int i = 0; i <= good.f.deg(); i++)
        CHECK(mpz_cmp(p.f.c[i], good.f.c[i]) == 0);
    CHECK(read_one(n + scaled, p, err, ReadMode::Strict) == 1);
    CHECK(mpz_cmp(p.f.c[0], good.f.c[0]) != 0);

    /* f = (x - 3)^2 (x^3 + 7x + 11): zero discriminant, where CADO's alpha never ends */
    PolyPair sq;
    CHECK(read_one("n: 7\nY0: -1\nY1: 1\nc0: 99\nc1: -3\nc2: -31\nc3: 16\nc4: -6\nc5: 1\n", sq,
                   err, ReadMode::Strict) == 1);
    bool threw = false;
    try {
        get_alpha(sq.f, ALPHA_BOUND);
    } catch (const AlphaRecursionError &) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        get_alpha(good.f, 1ul << 20);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw);

    /* the scorer reports a failing polynomial instead of terminating, and prints nothing */
    ScoreOptions o;
    o.C.K = 10;
    o.threads = 2;
    char *buf = nullptr;
    size_t len = 0;
    FILE *mem = open_memstream(&buf, &len);
    const ScoreResult r = score_polys({good, sq}, o, mem);
    fclose(mem);
    CHECK(r.errors.size() == 1 && r.errors[0].rfind("1: ", 0) == 0 && len == 0);
    free(buf);
    printf("core: reader modes, non-square-free alpha, prime bound and scorer errors ok\n");
}

} // namespace

int main()
{
    std::vector<PolyPair> polys;
    for (const char *path : {"fixtures/numeric/c188_final.poly", "fixtures/numeric/c194_final.poly",
                             "fixtures/numeric/c188_e0_sample.txt"}) {
        const auto v = read_all(path);
        polys.insert(polys.end(), v.begin(), v.end());
    }
    CHECK(polys.size() > 1600);
    int bad_res = 0, bad_eval = 0, bad_trip = 0;
    Mpz t, nt, x, xt, a, b;
    for (size_t i = 0; i < polys.size(); i++) {
        const PolyPair &p = polys[i];
        if (!resultant_divisible(p))
            bad_res++;
        mpz_set_si(t, (long)i * 7919 - 3000000);
        PolyPair q = p;
        translate_pair(q, t);
        if (!resultant_divisible(q))
            bad_res++;
        for (long xv : {-5L, 0L, 3L, 1000003L}) {
            mpz_set_si(x, xv);
            mpz_add(xt, x, t);
            eval(a, q.f, x);
            eval(b, p.f, xt);
            bad_eval += mpz_cmp(a, b) != 0;
        }
        mpz_neg(nt, t);
        translate_pair(q, nt);
        for (int k = 0; k <= p.f.deg(); k++)
            bad_trip += mpz_cmp(q.f.c[k], p.f.c[k]) != 0;
        bad_trip += mpz_cmp(q.g.c[0], p.g.c[0]) != 0 || mpz_cmp(q.g.c[1], p.g.c[1]) != 0;
    }
    CHECK(bad_res == 0);
    CHECK(bad_eval == 0);
    CHECK(bad_trip == 0);
    PolyPair broken = polys[0];
    mpz_add_ui(broken.f.c[0], broken.f.c[0], 1);
    CHECK(!resultant_divisible(broken));
    printf("core: %zu polynomials: resultant check, translation and round trip ok\n", polys.size());
    check_failure_paths(polys[0]);
    return check_done("test_core");
}

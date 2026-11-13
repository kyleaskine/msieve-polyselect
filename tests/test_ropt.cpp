// M3: the root optimization's pieces against independent references, on the seeds of
// fixtures/rsieve (msieve-s's RSIEVE_POLYS: c146, c161, c168 and c204 winners and sopt
// outputs, and the c168 content seeds s0051 and s0068). From msieve-s stage23_gpu/tests/test_rsieve.cpp,
// test_rselect.cpp, test_rscreen.cpp and test_murphy_cell.cpp:
//   - the sieve's tables against brute-force root counting (affine and projective, the
//     projective tables' periodicity included), and their projective part against CADO's
//     get_alpha_projective (M1's port) at several rotations;
//   - cpu_block's choice (which the GPU kernels make too) against an exhaustive sort;
//   - the refinement arithmetic (rscreen.h) against CADO's alpha and the cold size search,
//     and its guards;
//   - CADO's exact values for a cell (rs_exact_cell) against the polynomial written for it,
//     content cells included; the warm-started skewness against CADO's;
//   - the pool format's round trip and its refusals;
//   - MurphyE refinement: invalid cells skipped, refused inputs redone on the host with
//     the host's result, audit failures fatal; a job whose device fails mid-way (a fake
//     GPU) gives the host-only job's output byte for byte.
// Files go next to the test binary (the Makefile's $(BUILD)/tests).
// Built again with -DPS_TEST_GPU as test_ropt_gpu (Makefile), it runs small searches on
// the GPU and the CPU instead and requires the same pools and outputs byte for byte.

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "core/poly.h"
#include "ropt/murphy_cell.h"
#include "ropt/rblock.h"
#include "ropt/rhost.h"
#include "ropt/ropt.h"
#include "ropt/ropt_gpu.h"
#include "ropt/rscreen.h"
#include "score/alpha.h"
#include "sopt/gmp_bridge.h"

using namespace ps;
using namespace ps::ropt;

namespace {

const char *SEEDS[] = {
    "fixtures/rsieve/c146/winners/sopt.poly",      "fixtures/rsieve/c146/winners/msieve_best.poly",
    "fixtures/rsieve/c161/winners/sopt.poly",      "fixtures/rsieve/c161/winners/cado_orig_best.poly",
    "fixtures/rsieve/c168/winners/cado_best.poly", "fixtures/rsieve/c168/content/s0051.poly",
    "fixtures/rsieve/c168/content/s0068.poly",     "fixtures/rsieve/c204/A_msieve.poly",
    "fixtures/rsieve/c204/B_cado_orig.poly",
};

/* where the test writes its files: the binary's directory */
std::string OUT = ".";

std::string slurp(const std::string &path)
{
    std::ifstream in(path);
    return std::string((std::istreambuf_iterator<char>(in)), {});
}

PolyPair read_seed(const char *path)
{
    std::ifstream in(path);
    PolyPair p;
    std::string err;
    if (read_poly_block(in, p, err, ReadMode::Cado) != 1) {
        fprintf(stderr, "%s: no polynomial (%s)\n", path, err.c_str());
        exit(2);
    }
    return p;
}

uint64_t rng_state = 0x9e3779b97f4a7c15ull;
uint64_t next_rand()
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

/* |a - b|: 0 when equal (also both infinite), infinite when undefined */
double adiff(double a, double b)
{
    if (a == b)
        return 0;
    const double d = fabs(a - b);
    return std::isnan(d) ? INFINITY : d;
}

/* f + (u x + v) g exactly (GMP; the arithmetic under test is Int<16>'s) */
ZPoly rotated(const PolyPair &p, long u, long v)
{
    return rs_rotated(p, u, v);
}

/* tables against brute force, and their projective part against CADO */
void check_tables(const char *path, const PolyPair &P, const RsSeed &S, const std::vector<float> &PT)
{
    static float T[8192];
    const int64_t us[] = {0, 1, -1, 7, 90, 120, -5, 1234567, -987654321};
    long cells = 0, bad = 0;
    double worst = 0;
    for (int64_t u : us) {
        rs_line_tables(T, S, PT.data(), u);
        for (int j = 0; j < 1500; j++) {
            const int64_t v = j < 1000 ? -300 + j : (int64_t)(next_rand() >> 3) - (int64_t)(1ull << 60);
            const double d = fabs(rs_cell_score_brute(S, u, v) - rs_cell_score(T, S, v));
            worst = std::max(worst, d);
            cells++;
            if (d > 1e-4 && bad++ < 3)
                fprintf(stderr, "  %s: u %lld v %lld: table and brute force differ by %g\n", path, (long long)u,
                        (long long)v, d);
        }
    }
    CHECK(bad == 0);
    /* the projective part to level emax + 3 against CADO's full value: within 0.02, and
       its differences between rotations within 0.01 */
    const long rot[][2] = {{0, 0}, {1, 0}, {2, 1}, {3, 5}, {-7, 12345}, {90, -977}, {1234567, -98765}};
    double ours[7], cado[7], worst_abs = 0, worst_diff = 0;
    for (int r = 0; r < 7; r++) {
        double sum = 0;
        for (int i = 0; i < RS_NPRIMES; i++) {
            if (S.poff[i] == RS_NOPROJ)
                continue;
            const RsPrime &Pr = S.pr[i];
            double w[RS_WMAX];
            double q = Pr.p;
            for (uint32_t e = 1; e <= Pr.emax + RS_PROJ_EXTRA; e++, q *= Pr.p)
                w[e - 1] = log((double)Pr.p) / (q + q / Pr.p);
            const int64_t m = Pr.qproj;
            sum += rs_proj_value<double>(S, i, (uint64_t)(((rot[r][0] % m) + m) % m),
                                         (uint64_t)(((rot[r][1] % m) + m) % m), w);
        }
        ours[r] = -sum;
        cado[r] = get_alpha_projective(rotated(P, rot[r][0], rot[r][1]), RS_BOUND);
        worst_abs = std::max(worst_abs, fabs(ours[r] - cado[r]));
        worst_diff = std::max(worst_diff, fabs((ours[r] - ours[0]) - (cado[r] - cado[0])));
    }
    CHECK(worst_abs <= 0.02 && worst_diff <= 0.01);
    printf("%s: tables, %ld cells against brute force (worst %.1e); projective part against CADO within %.4f "
           "(differences %.4f)\n",
           path, cells, worst, worst_abs, worst_diff);
}

/* cpu_block against an exhaustive sort: long and short blocks, slopes, aw (0: every key
   ties, so the first k cells win), k from 1 to K_MAX */
void check_blocks(const char *path, const RsSeed &S, const std::vector<float> &PT, long &ties)
{
    std::vector<float> T(S.ntab), acc(1 << 16), sc, key;
    std::vector<uint32_t> ord;
    long bad = 0;
    for (int b = 0; b < 24; b++) {
        const int64_t u = (int64_t)(next_rand() % 201) - 100;
        const int64_t v0 = (int64_t)(next_rand() % 4000000000ull) - 2000000000;
        const uint32_t len = b % 3 == 0 ? 1 + (uint32_t)(next_rand() % 300) : (1u << 18) - (uint32_t)(next_rand() % 1000);
        const float aw = b % 6 == 5 ? 0.0f : b % 2 ? 1.0f : 1.3f;
        const float dL = b % 4 < 2 ? 0.0f : (float)((double)(next_rand() % 2000) * 1e-9 - 1e-6);
        const int k = 1 + (int)(next_rand() % K_MAX);
        const Blk B = {u, v0, len, 55.0f, dL};
        Hit got[K_MAX];
        cpu_block(S, PT.data(), B, k, aw, got, T, acc);
        rs_line_tables(T.data(), S, PT.data(), u);
        sc.assign(len, 0.0f);
        for (int i = 0; i < RS_NPRIMES; i++) {
            const int64_t q = S.pr[i].qmax;
            const float *Ti = T.data() + S.pr[i].off;
            uint32_t j = (uint32_t)(((v0 % q) + q) % q);
            for (uint32_t x = 0; x < len; x++) {
                sc[x] += Ti[j];
                if (++j == q)
                    j = 0;
            }
        }
        key.resize(len);
        for (uint32_t x = 0; x < len; x++)
            key[x] = aw * sc[x] - (B.L0 + B.dL * (float)x);
        ord.resize(len);
        std::iota(ord.begin(), ord.end(), 0u);
        std::stable_sort(ord.begin(), ord.end(), [&](uint32_t x, uint32_t y) { return key[x] > key[y]; });
        const int kk = std::min<int>(k, (int)len);
        bool ok = true;
        for (int m = 0; m < k; m++) {
            if (m < kk)
                ok &= got[m].u == u && got[m].v == v0 + (int64_t)ord[m] && got[m].key == key[ord[m]] &&
                      got[m].score == sc[ord[m]];
            else
                ok &= !(got[m].score > -INFINITY);
        }
        if (kk >= 1 && (uint32_t)kk < len && key[ord[kk - 1]] == key[ord[kk]])
            ties++;
        bad += !ok;
    }
    CHECK(bad == 0);
    printf("%s: 24 blocks against the exhaustive top k, %ld differ\n", path, bad);
}

/* the refinement arithmetic against CADO and the cold size search; CADO's exact values
   against the written polynomial; the warm-started skewness against CADO's */
void check_cells(const char *path, const PolyPair &P, const RsizePoly<RS_LP> &R, long &content_cells)
{
    double worst_alpha = 0, worst_a = 0, worst_l = 0, worst_w = 0;
    long alpha_checks = 0;
    for (int64_t u : {int64_t(-987654321), int64_t(-1), int64_t(0), int64_t(1), int64_t(7)})
        for (int64_t v : {int64_t(-174864538), int64_t(-3), int64_t(0), int64_t(2), int64_t(293874)}) {
            Int<RS_LP> f[6];
            bool ok = rs_rotate(f, R, u, v);
            int64_t t = 0, reference_t = 0;
            const double L = rs_screen_size(f, t, ok);
            const double reference_L = rs_size(R, u, v, reference_t, 1 << 10);
            CHECK(ok && L == reference_L && t == reference_t);
            double lc = 0;
            CHECK(rs_screen_primitive(f, lc));
            /* alpha by the arithmetic against CADO's at several bounds */
            ZPoly fr = rotated(P, (long)u, (long)v);
            Mpz c;
            zpoly_content(c, fr);
            if (mpz_cmp_ui(c.get(), 1) > 0)
                for (auto &x : fr.c)
                    mpz_divexact(x, x, c);
            CHECK(fabs(lc - (mpz_cmp_ui(c.get(), 1) > 0 ? log(mpz_get_d(c)) : 0.0)) < 1e-12);
            double alpha = 0;
            for (unsigned q = 2; q <= RS_SCREEN_MAX_BOUND; ++q) {
                if (rs_is_prime(q))
                    alpha += rs_screen_term(f, q, log(double(q)), ok);
                if (q != 2 && q != 31 && q != 200 && q != 2000)
                    continue;
                const double ref = get_alpha(fr, q);
                worst_alpha = std::max(worst_alpha, fabs(ref - alpha));
                CHECK(ok && fabs(ref - alpha) <= 1e-11);
                alpha_checks++;
            }
        }
    /* rs_exact_cell against the written polynomial: its CADO alpha and its lognorm, at u, v
       in -3..3 (content cells on the content seeds) */
    for (int u = -3; u <= 3; u++)
        for (int v = -3; v <= 3; v++) {
            int64_t t = 0;
            const RsExact x = rs_exact_cell(P, R, u, v, t, ALPHA_BOUND);
            PolyPair W;
            unsigned long content = 0;
            Int<RS_LP> fw[6];
            rs_written_poly(W, P, u, v, t, content);
            bool ok = content > 0;
            for (int i = 0; i <= RS_DEG && ok; i++)
                ok = dev::from_mpz(fw[i], W.f.c[i]);
            CHECK(ok);
            if (!ok)
                continue;
            Mpz wc;
            zpoly_content(wc, W.f);
            CHECK(mpz_cmp_ui(wc.get(), 1) == 0); /* written primitive */
            worst_a = std::max(worst_a, adiff(x.A, get_alpha(W.f, ALPHA_BOUND)));
            worst_l = std::max(worst_l, adiff(x.L, rs_cold_lognorm_at(fw, 0)));
            content_cells += content > 1;
        }
    CHECK(worst_a < 1e-9 && worst_l < 1e-9);
    /* the warm-started skewness against CADO's root isolation along t chains */
    for (int64_t u : {0, 1, -2, 5}) {
        RsLine Lw;
        rs_line_min(Lw, R, u, 0, 0, 1 << 20);
        for (int64_t dv : {0LL, 1000LL, -1000000LL, 1000000000LL}) {
            Int<RS_LP> fr[6];
            if (!rs_rotate(fr, R, u, Lw.v_min + dv))
                continue;
            double xh = 0;
            for (int64_t step = 1 << 20; step >= 1; step /= 4)
                for (int dir = -1; dir <= 1; dir += 2)
                    worst_w = std::max(worst_w, adiff(rs_lognorm_at(fr, Lw.t_min + dir * step, &xh),
                                                      rs_cold_lognorm_at(fr, Lw.t_min + dir * step)));
        }
    }
    CHECK(worst_w < 1e-13);
    printf("%s: refinement alpha against CADO's, %ld checks, worst %.1e; exact cells against the written "
           "polynomials, worst alpha %.1e, lognorm %.1e; warm skewness worst %.1e\n",
           path, alpha_checks, worst_alpha, worst_a, worst_l, worst_w);
}

void check_screen_guards()
{
    Int<RS_LP> f[6];
    for (auto &x : f)
        dev::set_zero(x);
    bool ok = true;
    dev::set_si(f[5], 1); /* x^5: an infinite lift, which must request the fallback, not hang */
    rs_screen_valuation(f, 2, ok);
    CHECK(!ok);
    dev::set_zero(f[5]);
    double lc = 0;
    CHECK(!rs_screen_primitive(f, lc)); /* the zero polynomial */
    dev::set_si(f[0], 1);
    dev::set_si(f[5], 1);
    int64_t t = INT64_MAX;
    ok = true;
    rs_screen_size(f, t, ok); /* the translation would overflow */
    CHECK(!ok);
    std::vector<uint32_t> primes;
    CHECK(rs_screen_primes(RS_SCREEN_MAX_BOUND, primes) && primes.size() == RS_SCREEN_MAX_PRIMES &&
          primes.front() == 2 && primes.back() == 1999);
    CHECK(!rs_screen_primes(RS_SCREEN_MAX_BOUND + 1, primes) && !rs_screen_primes(1, primes));
    CHECK(rs_screen_key(NAN, 0, 1.3) == INFINITY && rs_screen_key(1, -INFINITY, 1.3) == INFINITY &&
          rs_screen_key(1, 2, 1.5) == 4);
    printf("refinement guards: ok\n");
}

void check_pool(const PolyPair &P, const PolyPair &other)
{
    std::vector<RsCandidate> cells;
    for (int i = 0; i < 50; i++) {
        RsCandidate c{};
        c.h = {(float)(i * 0.37 - 5.123456789), 0, (int64_t)i - 25, (int64_t)(next_rand() >> 20) - (1ll << 42)};
        c.key = 48.0 + i / 7.0;
        c.L = 56.5 - i / 11.0;
        c.t = (int64_t)(next_rand() >> 30) - (1ll << 33);
        cells.push_back(c);
    }
    const std::string path = OUT + "/test_ropt.pool", path2 = OUT + "/test_ropt2.pool";
    CHECK(rs_pool_write(path, P, 1.3, cells, 40));
    std::vector<RsCandidate> back;
    CHECK(rs_pool_read(path, P, 1.3, back) && back.size() == 40);
    bool same = back.size() == 40;
    for (size_t i = 0; i < back.size() && same; i++)
        same = back[i].h.u == cells[i].h.u && back[i].h.v == cells[i].h.v && back[i].h.score == cells[i].h.score &&
               back[i].key == cells[i].key && back[i].L == cells[i].L && back[i].t == cells[i].t &&
               std::isnan(back[i].A);
    CHECK(same);
    /* written again, byte for byte */
    CHECK(rs_pool_write(path2, P, 1.3, back, back.size()));
    std::ifstream a(path), b(path2);
    const std::string sa((std::istreambuf_iterator<char>(a)), {}), sb((std::istreambuf_iterator<char>(b)), {});
    CHECK(sa == sb);
    /* another seed or weight doesn't read */
    CHECK(!rs_pool_read(path, other, 1.3, back) && !rs_pool_read(path, P, 1.0, back));
    /* a duplicate cell or a truncated file doesn't either */
    cells[1].h.u = cells[0].h.u;
    cells[1].h.v = cells[0].h.v;
    CHECK(rs_pool_write(path2, P, 1.3, cells, 3) && !rs_pool_read(path2, P, 1.3, back));
    {
        std::ofstream t(path2);
        t << sa.substr(0, sa.size() - 4);
    }
    CHECK(!rs_pool_read(path2, P, 1.3, back));
    printf("pool: round trip of 40 cells byte for byte; other seed, weight, duplicates and truncation refused\n");
}

/* MurphyE: invalid cells skipped; a device failure in a search batch or in the proposal's
   validation redone on the host with exactly the host's result; audit failures fatal */
void check_murphy(const PolyPair &p)
{
    RsizePoly<RS_LP> size;
    CHECK(rs_size_poly(size, p));
    MurphyConfig config;
    config.Bf = 17179869184.0;
    config.Bg = 8589934592.0;
    config.area = 3.4359738368e17;
    config.maxeval = 32;
    for (int i = 0; i < 3; i++) {
        MurphyCell c;
        c.refine(p, 0, 0, 0, i == 0 ? INFINITY : 1, i == 1 ? NAN : 1, i == 2 ? MurphyConfig{} : config, nullptr);
        CHECK(i == 2 ? (c.attempted && c.failed()) : (!c.attempted && !c.failed()));
    }
    struct Failing : MurphyEvaluator {
        int calls = 0, validations = 0;
        bool proposal = false, translated_failure = false, fatal = false, stopped = false;
        double original_g0 = 0;
        MurphyIntegralInput control{};
        bool cancelled() const override { return stopped; }
        bool evaluate(const MurphyIntegralInput *input, size_t n, double *output) override
        {
            ++calls;
            if (calls == 1)
                original_g0 = input[0].g[0];
            if (n == 1 && input[0].K == 64000) {
                if (++validations == 1)
                    control = input[0];
                if (proposal && validations == 2) {
                    for (int i = 0; i <= input[0].degree; ++i)
                        translated_failure |= input[0].f[i] != control.f[i];
                    for (int i = 0; i < 2; ++i)
                        translated_failure |= input[0].g[i] != control.g[i];
                    stopped = fatal;
                    return false;
                }
            }
            if (!proposal && calls == 4)
                return false;
            for (size_t i = 0; i < n; ++i)
                /* steer the proposal case to a nonzero translation */
                output[i] = proposal && input[i].K != 64000 ? (input[i].g[0] == original_g0 ? 1.0 : 2.0)
                                                            : murphy_integral_reference(input[i]);
            return true;
        }
    };
    PolyPair expected = p;
    const MurphyResult reference = murphy_refine(expected, config);
    CHECK(reference.valid);
    for (int mode = 0; mode < 3; ++mode) {
        Failing e;
        e.proposal = mode != 0;
        e.fatal = mode == 2;
        PolyPair recovered = p;
        const MurphyResult r = murphy_refine(recovered, config, &e);
        if (e.proposal)
            CHECK(e.validations == 2 && e.translated_failure);
        if (e.fatal)
            CHECK(!r.valid && !r.fallback && e.stopped);
        else
            CHECK(r.valid && r.fallback && !r.gpu && r.score == reference.score && r.skew == reference.skew &&
                  r.translation == reference.translation && e.calls >= 4);
        const PolyPair &want = e.fatal ? p : expected;
        bool same = mpz_cmp(want.n, recovered.n) == 0 && want.f.deg() == recovered.f.deg();
        for (int i = 0; same && i <= p.f.deg(); ++i)
            same = mpz_cmp(want.f.c[i], recovered.f.c[i]) == 0;
        for (int i = 0; same && i < 2; ++i)
            same = mpz_cmp(want.g.c[i], recovered.g.c[i]) == 0;
        CHECK(same);
    }
    struct Oracle : MurphyEvaluator {
        bool audit = false, stopped = false, fail_integral = false;
        int calls = 0;
        bool cancelled() const override { return stopped; }
        bool check_alpha(double supplied, double canonical) override
        {
            stopped = audit && fabs(supplied - canonical) > 1e-10;
            return !stopped;
        }
        bool evaluate(const MurphyIntegralInput *input, size_t n, double *output) override
        {
            ++calls;
            if (fail_integral && calls == 4) {
                stopped = true;
                return false;
            }
            for (size_t i = 0; i < n; ++i)
                output[i] = murphy_integral_reference(input[i]);
            return true;
        }
    } oracle;
    /* a wrong supplied alpha never changes the ranking (CADO's is used); the audit catches it
       before any integral */
    const double wrong_alpha = 123;
    PolyPair q = p;
    const MurphyResult canonical = murphy_refine(q, config, &oracle, &wrong_alpha);
    CHECK(canonical.valid && canonical.gpu && canonical.score == reference.score &&
          canonical.translation == reference.translation && canonical.skew == reference.skew);
    oracle.audit = true;
    oracle.calls = 0;
    q = p;
    const MurphyResult rejected_alpha = murphy_refine(q, config, &oracle, &wrong_alpha);
    CHECK(!rejected_alpha.valid && !rejected_alpha.fallback && oracle.stopped && oracle.calls == 0);
    oracle.stopped = false;
    oracle.audit = false;
    oracle.fail_integral = true;
    q = p;
    const MurphyResult rejected_integral = murphy_refine(q, config, &oracle);
    CHECK(!rejected_integral.valid && !rejected_integral.fallback && oracle.calls == 4 && oracle.stopped);
    CHECK(mpz_cmp(q.f.c[0], p.f.c[0]) == 0 && mpz_cmp(q.g.c[0], p.g.c[0]) == 0);
    /* a seed that fits Int<16> but whose translation doesn't: still written exactly */
    PolyPair big = p;
    mpz_set_ui(big.f.c[5], 1);
    mpz_mul_2exp(big.f.c[5], big.f.c[5], 500);
    CHECK(rs_size_poly(size, big));
    PolyPair written, want = big;
    unsigned long content = 0;
    rs_written_poly(written, big, 3, -5, LONG_MAX, content);
    want.f = rotated(big, 3, -5);
    translate_pair(want, Mpz(LONG_MAX));
    bool same = content == 1 && written.f.deg() == 5 && written.g.deg() == 1;
    for (int i = 0; same && i <= 5; ++i)
        same = mpz_cmp(written.f.c[i], want.f.c[i]) == 0;
    for (int i = 0; same && i < 2; ++i)
        same = mpz_cmp(written.g.c[i], want.g.c[i]) == 0;
    CHECK(same && mpz_sizeinbase(written.f.c[0], 2) > 512);
    printf("MurphyE: invalid cells skipped, host retries identical, audits fatal; written beyond Int<16>\n");
}

/* a device that fails after `budget` MurphyE evaluations (and sets *cancel after
   cancel_after of them, if given): no sieve, no refinement */
struct FakeGpu final : RoptGpu {
    struct Evaluator final : MurphyGpuEvaluator {
        std::atomic<long> *budget = nullptr, *cancel_after = nullptr;
        std::atomic<bool> *cancel = nullptr;
        bool evaluate(const MurphyIntegralInput *input, size_t n, double *output) override
        {
            if (cancel && cancel_after->fetch_sub(1) <= 0)
                cancel->store(true);
            if (cancelled())
                return false;
            if (budget->fetch_sub(1) <= 0) {
                fail_device();
                return false;
            }
            ++calls;
            integrals += n;
            for (size_t i = 0; i < n; ++i)
                output[i] = murphy_integral_reference(input[i]);
            return true;
        }
    };
    std::atomic<long> budget{0}, cancel_after{0};
    std::atomic<bool> *cancel = nullptr;
    std::vector<std::unique_ptr<Evaluator>> evaluators;
    std::string name() const override { return "fake"; }
    size_t sieve(const RsSeed &, const std::vector<float> &, const std::vector<Seg> &, int, int, float, int,
                 const std::function<void(const Hit *, size_t)> &, std::string &) override
    {
        throw std::runtime_error("FakeGpu has no sieve");
    }
    bool refine(const RsizePoly<RS_LP> &, std::vector<RsRefineCell> &, int, FILE *) override { return false; }
    std::vector<MurphyGpuEvaluator *> murphy_evaluators(size_t workers, bool) override
    {
        std::vector<MurphyGpuEvaluator *> out;
        while (evaluators.size() < workers) {
            evaluators.push_back(std::make_unique<Evaluator>());
            evaluators.back()->budget = &budget;
            evaluators.back()->cancel_after = &cancel_after;
            evaluators.back()->cancel = cancel;
        }
        for (auto &e : evaluators)
            out.push_back(e.get());
        return out;
    }
};

/* MurphyE jobs from a pool of nine cells around (0, 0): on the host; on a device that
   works; on one that fails part-way through, where every cell is redone on the host, so
   the output is the host job's byte for byte whichever cells had finished on the device
   (and the job's diagnostics say so, on the stream it was given). Then -murphy-check
   without a GPU, refused, and jobs cancelled part-way through MurphyE and before they
   start. */
void check_device_failure(const char *seed)
{
    const PolyPair P = read_seed(seed);
    std::vector<RsCandidate> cells;
    for (int u = -1; u <= 1; u++)
        for (int v = -1; v <= 1; v++) {
            RsCandidate c{};
            c.h = {0, 0, u, v};
            c.key = 50.0 + (double)cells.size();
            c.L = 50;
            cells.push_back(c);
        }
    const std::string pool = OUT + "/test_ropt_fail.pool";
    CHECK(rs_pool_write(pool, P, 1.3, cells, cells.size()));
    RoptOptions m;
    m.poly = seed;
    m.pool_in = pool;
    m.aw = 1.3;
    m.top = 3;
    m.refine = 4;
    m.rerank = 9;
    m.threads = 2;
    m.murphy = true;
    m.mc.Bf = 17179869184.0;
    m.mc.Bg = 8589934592.0;
    m.mc.area = 3.4359738368e17;
    m.mc.maxeval = 32;
    std::string out[3];
    for (int run = 0; run < 3; run++) {
        FakeGpu fake;
        fake.budget = run == 1 ? 1000000 : 7; /* run 0 is the host's */
        m.out = OUT + "/test_ropt_fail." + std::to_string(run) + ".poly";
        const std::string log_path = OUT + "/test_ropt_fail.log";
        const std::string diag_path = OUT + "/test_ropt_fail.diag";
        FILE *log = fopen(log_path.c_str(), "w"), *diag = fopen(diag_path.c_str(), "w");
        CHECK(log != nullptr && diag != nullptr);
        if (!log || !diag)
            return;
        CHECK(ropt_job(m, run ? &fake : nullptr, log, diag) == 0);
        fclose(log);
        fclose(diag);
        out[run] = slurp(m.out);
        const bool redone = slurp(log_path).find("all 9 cells redone on the host") != std::string::npos;
        CHECK(redone == (run == 2));
        const std::string said = slurp(diag_path);
        CHECK((said.find("redoing all 9 cells on the CPU") != std::string::npos) == (run == 2));
        CHECK(said.find("MurphyE 9/9 cells") != std::string::npos);
        for (auto &e : fake.evaluators)
            CHECK(!e->cancelled()); /* detached from the finished job's flags */
    }
    CHECK(!out[0].empty() && out[2] == out[0] && !out[1].empty());
    FILE *quiet = fopen("/dev/null", "w");
    CHECK(quiet != nullptr);
    if (!quiet)
        return;
    std::atomic<bool> stop{false};
    for (int when = 0; when < 2; when++) {
        FakeGpu fake;
        fake.budget = 1000000;
        fake.cancel_after = 3; /* during the MurphyE stage */
        fake.cancel = &stop;
        stop = when == 1;      /* before the job */
        m.out = OUT + "/test_ropt_fail.cancel.poly";
        bool threw = false;
        try {
            ropt_job(m, &fake, quiet, quiet, &stop);
        } catch (const RoptCancelled &) {
            threw = true;
        }
        CHECK(threw && stop.load());
        for (auto &e : fake.evaluators)
            CHECK(!e->cancelled());
    }
    m.murphy_check = true;
    CHECK(ropt_job(m, nullptr, quiet, quiet) == 2);
    fclose(quiet);
    printf("MurphyE job: a device failing part-way gives the host job's output byte for byte, said on the job's "
           "stream; -murphy-check without a GPU refused; cancelled jobs stop\n");
}

#ifdef PS_TEST_GPU

/* GPU against CPU on small searches: the same pool and output byte for byte (scalar and
   four-cell kernels, refinement), and MurphyE on the GPU with every integral and alpha
   audited against the host */
void check_gpu()
{
    RoptGpuOpen opened = RoptGpu::open(0);
    if (!opened.gpu) {
        fprintf(stderr, "test_ropt: GPU unusable: %s\n", opened.why.c_str());
        exit(1);
    }
    RoptGpu *gpu = opened.gpu.get();
    FILE *quiet = fopen("/dev/null", "w");
    CHECK(quiet != nullptr);
    if (!quiet)
        exit(check_done("test_ropt_gpu"));
    for (const char *path : {SEEDS[0], SEEDS[5], SEEDS[8]}) {
        RoptOptions o;
        o.poly = path;
        o.budget = 3;
        o.maxcells = 1e8;
        o.aw = 1.3;
        o.top = 3;
        o.refine = 200;
        o.threads = 2;
        o.launch_log2 = 20; /* many launches */
        o.umax = 20000;
        std::string out[2], pool[2];
        for (int g = 0; g < 2; g++) {
            o.out = OUT + "/test_ropt_gpu." + std::to_string(g) + ".poly";
            o.pool_out = OUT + "/test_ropt_gpu." + std::to_string(g) + ".pool";
            CHECK(ropt_job(o, g ? gpu : nullptr, quiet) == 0);
            out[g] = slurp(o.out);
            pool[g] = slurp(o.pool_out);
        }
        CHECK(!out[0].empty() && out[0] == out[1] && !pool[0].empty() && pool[0] == pool[1]);
        /* MurphyE on the GPU, audited, from the pool just written */
        RoptOptions m = o;
        m.pool_in = o.pool_out;
        m.pool_out.clear();
        m.out = OUT + "/test_ropt_gpu.murphy.poly";
        m.rerank = 32;
        m.refine = 8;
        m.murphy = m.murphy_check = true;
        m.mc.Bf = 17179869184.0;
        m.mc.Bg = 8589934592.0;
        m.mc.area = 3.4359738368e17;
        m.mc.maxeval = 32;
        CHECK(ropt_job(m, gpu, quiet) == 0 && !slurp(m.out).empty());
        printf("%s: GPU and CPU pools and outputs identical (1e8 cells); MurphyE on the GPU passes its audit\n", path);
    }
    /* the scalar kernel, which long blocks never use (one launch in the reference's 658
       searches): 4096-cell blocks, and k at its maximum */
    RoptOptions o;
    o.poly = SEEDS[3];
    o.budget = 3;
    o.maxcells = 3e7;
    o.aw = 1.3;
    o.top = 3;
    o.k = K_MAX;
    o.seg_log = 12;
    o.threads = 2;
    o.launch_log2 = 20;
    o.umax = 20000;
    std::string out[2], pool[2];
    for (int g = 0; g < 2; g++) {
        o.out = OUT + "/test_ropt_gpu.s" + std::to_string(g) + ".poly";
        o.pool_out = OUT + "/test_ropt_gpu.s" + std::to_string(g) + ".pool";
        FILE *log = fopen((OUT + "/test_ropt_gpu.log").c_str(), "w");
        CHECK(log != nullptr);
        if (!log)
            exit(check_done("test_ropt_gpu"));
        CHECK(ropt_job(o, g ? gpu : nullptr, log) == 0);
        fclose(log);
        out[g] = slurp(o.out);
        pool[g] = slurp(o.pool_out);
    }
    CHECK(slurp(OUT + "/test_ropt_gpu.log").find("GPU: 0 vector launches") != std::string::npos);
    CHECK(!out[0].empty() && out[0] == out[1] && !pool[0].empty() && pool[0] == pool[1]);
    printf("%s: scalar kernel (4096-cell blocks, k = %d): GPU and CPU pools and outputs identical\n", o.poly.c_str(),
           K_MAX);
    fclose(quiet);
}
#endif

} // namespace

int main(int, char **argv)
{
    const std::string self = argv[0];
    if (self.find('/') != std::string::npos)
        OUT = self.substr(0, self.rfind('/'));
#ifdef PS_TEST_GPU
    check_gpu();
    return check_done("test_ropt_gpu");
#endif
    long ties = 0, content_cells = 0;
    PolyPair first, second;
    for (const char *path : SEEDS) {
        const PolyPair P = read_seed(path);
        if (path == SEEDS[0])
            first = P;
        if (path == SEEDS[2])
            second = P;
        RsSeed S{};
        RsizePoly<RS_LP> R{};
        CHECK(rs_seed_from_poly(S, P) && rs_size_poly(R, P));
        std::vector<float> PT;
        rs_proj_tables(S, PT);
        check_tables(path, P, S, PT);
        check_blocks(path, S, PT, ties);
        check_cells(path, P, R, content_cells);
    }
    CHECK(content_cells > 0); /* the c168 content seeds supply some */
    printf("all seeds: %ld blocks with a tie at the k-th place, %ld content cells checked\n", ties, content_cells);
    check_screen_guards();
    check_pool(first, second);
    check_murphy(read_seed("fixtures/rsieve/c168/winners/cado_best.poly"));
    check_device_failure("fixtures/rsieve/c168/winners/cado_best.poly");
    return check_done("test_ropt");
}

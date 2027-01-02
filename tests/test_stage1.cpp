// Stage 1's host code: msieve's prime sieve and root finder against brute force, the
// coefficient parameters against msieve's log for the C157 golden (a_d = 420), the a_d
// sequence against its definition, the hit log (commit, reopen, torn tails, corruption,
// out-of-order commits, the stop), the host reference search on a small slice, and
// special-q above 2^32 (the wide arithmetic, the ranges, the factory's roots).
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "core/mpz.h"
#include "core/sha256.h"
#include "driver/framelog.h"
#include "driver/rundir.h"
#include "stage1/coeff.h"
#include "stage1/factory.h"
#include "stage1/ffroots.h"
#include "stage1/hitlog.h"
#include "stage1/partial.h"
#include "stage1/prime_sieve.h"
#include "stage1/search.h"
#include "stage1/trans_short.h"

using namespace ps;
using namespace ps::s1;

namespace {

/* R^2 mod p^2 for each p, the table begin_coefficient precomputes for the pp64
   transforms (trans.h's PpInfo). The tests build it the same way, so a transform here runs
   exactly the arithmetic the device runs. */
std::vector<uint64_t> pp_r2_of(const uint32_t *p, uint32_t num_p)
{
    std::vector<uint64_t> r(num_p);
    for (uint32_t i = 0; i < num_p; i++) {
        const uint64_t pp = (uint64_t)p[i] * p[i];
        r[i] = montmul64_r(pp, montmul32_w((uint32_t)pp));
    }
    return r;
}

std::string OUT = ".";

/* the C157 test number of the stage 1 golden (fixtures/stage1/c157_420.json) */
const char *kC157 = "16440616842746901242867675833505614423682491708885387545220837373012272209339827706733883150"
                    "52923055029604368272393930492824942994791875344456870684687976039";

/* the C194 test number of the stage 1 goldens (fixtures/stage1/c194_60060_q1e8.json): at
   a_d 60060 msieve's size formula allows special-q to 3.54 x 2^32 */
const char *kC194 = "243211985068057776568932367824052384207969887898249082474894541342566649166414071411884212701146"
                    "80207950937505084829133632982504635177836170943166874028631046043053628308795103246961660401417497";

bool is_prime(uint64_t n)
{
    if (n < 2)
        return false;
    for (uint64_t d = 2; d * d <= n; d++)
        if (n % d == 0)
            return false;
    return true;
}

void check_prime_sieve()
{
    struct Range {
        uint32_t lo, hi;
    };
    const Range ranges[] = {{1, 2000}, {2, 5000}, {100, 5000}, {65537, 400000}, {712666, 1710400}, {3999000000u, 3999100000u}};
    for (const Range &r : ranges) {
        PrimeSieve s(r.lo, r.hi);
        std::vector<uint32_t> got, want;
        for (;;) {
            const uint32_t p = s.next();
            if (p > r.hi)
                break;
            got.push_back(p);
        }
        /* msieve's sieve: 2 only when lo <= 1, then the odd primes from lo */
        for (uint64_t x = r.lo; x <= r.hi; x++)
            if (is_prime(x) && (x != 2 || r.lo <= 1))
                want.push_back((uint32_t)x);
        CHECK(got == want);
    }
    printf("prime sieve: msieve's ranges, 2 only from 1\n");
}

void check_roots()
{
    /* x^5 = N' mod p for the a_d = 420 coefficient: every root, each once */
    Coeff c;
    Mpz n;
    CHECK(n.set_str(kC157));
    mpz_set_ui(c.high_coeff.get(), 420);
    coeff_bounds(c, n, default_stage1_norm(n));
    unsigned primes = 0, with_roots = 0;
    for (uint32_t p = 2; p < 30000; p++) {
        if (!is_prime(p))
            continue;
        primes++;
        uint32_t roots[kFFMaxDegree];
        const uint32_t k = prime_roots(c, p, roots);
        const uint32_t nm = (uint32_t)mpz_fdiv_ui(c.trans_N.get(), p);
        std::set<uint32_t> want;
        if (nm)
            for (uint64_t x = 1; x < p; x++) {
                uint64_t y = 1;
                for (int i = 0; i < 5; i++)
                    y = y * x % p;
                if (y == nm)
                    want.insert((uint32_t)x);
            }
        std::set<uint32_t> got(roots, roots + k);
        CHECK(got.size() == k && got == want);
        with_roots += k > 0;
    }
    /* a quadratic factor through every branch of the square root (p = 3, 7, 5, 1 mod 8) */
    for (uint32_t p : {11u, 13u, 17u, 41u, 97u, 113u, 257u, 65537u}) {
        for (uint32_t r1 = 1; r1 < 6 && r1 < p; r1++) {
            const uint32_t r2 = p - 1 - r1;
            if (r1 == r2)
                continue;
            /* (x - r1)(x - r2) = x^2 - (r1 + r2) x + r1 r2 */
            const uint32_t coef[3] = {(uint32_t)((uint64_t)r1 * r2 % p), (uint32_t)((2 * (uint64_t)p - r1 - r2) % p), 1};
            uint32_t z[2];
            CHECK(roots_mod_p(z, coef, 2, p) == 2);
            CHECK(std::set<uint32_t>(z, z + 2) == std::set<uint32_t>({r1, r2}));
        }
    }
    printf("roots mod p: %u primes below 30000 (%u with roots) against brute force\n", primes, with_roots);
}

void check_coefficient()
{
    Mpz n;
    CHECK(n.set_str(kC157));
    const double norm = default_stage1_norm(n);
    char buf[32];
    snprintf(buf, sizeof buf, "%.2e", norm);
    CHECK(std::string(buf) == "7.12e+23"); /* msieve.log: "max stage 1 norm: 7.12e+23" */
    Coeff c;
    mpz_set_ui(c.high_coeff.get(), 420);
    coeff_bounds(c, n, norm);
    SearchOptions o;
    o.stage1_norm = norm;
    /* Pin msieve's progression range explicitly so this check keeps testing msieve
       parity even if the compiled defaults change. */
    o.p_max_mult = 64;
    o.p_scale = 2.4;
    const CoeffRanges r = coefficient_ranges(c, o);
    /* msieve's stdout: "coeff 420 norm 7.12e+23 specialq 1 - 135631423 other 712666 - 1710400" */
    snprintf(buf, sizeof buf, "%.2e", c.norm_max_effective);
    CHECK(std::string(buf) == "7.12e+23");
    CHECK(r.special_q_max == 135631423u && r.q_lo == 1 && r.q_hi == 135631423u);
    CHECK(r.p_min == 712666u && r.p_max == 1710400u);
    o.qmin = 1000;
    o.qmax = 5000;
    const CoeffRanges w = coefficient_ranges(c, o);
    CHECK(w.q_lo == 1000 && w.q_hi == 5000 && w.special_q_max == 135631423u);

    printf("coefficient: C157 a_d = 420 as msieve (norm 7.12e+23, q 1-135631423, p 712666-1710400)\n");
}

void check_progression_range_decouple()
{
    Mpz n;
    CHECK(n.set_str(kC157));
    const double norm = default_stage1_norm(n);
    Coeff c;
    mpz_set_ui(c.high_coeff.get(), 420);
    coeff_bounds(c, n, norm);

    SearchOptions base;
    base.stage1_norm = norm;
    const CoeffRanges r0 = coefficient_ranges(c, base);
    const uint32_t dflt_mult = compiled_p_max_mult();
    const double dflt_scale = compiled_p_scale();
    const uint32_t base_p = r0.p_max / dflt_mult;
    CHECK(base_p * dflt_mult == r0.p_max);

    /* Sweeping p_max_mult and p_scale must not shift special_q_max or q_formula. */
    for (uint32_t mult : {32u, 48u, 64u}) {
        for (double scale : {2.4, 4.0, 6.0}) {
            SearchOptions o = base;
            o.p_max_mult = mult;
            o.p_scale = scale;
            const CoeffRanges r = coefficient_ranges(c, o);
            CHECK(r.special_q_max == r0.special_q_max);
            CHECK(r.q_formula == r0.q_formula);
            CHECK(r.p_max == base_p * mult);
            CHECK(r.p_min == (uint32_t)((double)r.p_max / scale));
        }
    }

    /* Overflow guard: when base p_max reaches kMaxOther = 2^27, base * 64 would wrap
       uint32_t to 0 without the 64-bit clamp to kMaxPMax (0x7fffffff). */
    Coeff huge{};
    huge.p_size_max = 1e30;
    huge.m0 = 1e30;
    huge.coeff_max = 1.0;
    const CoeffRanges rh = coefficient_ranges(huge, base);
    CHECK(rh.p_max == kMaxPMax);
    CHECK(rh.p_min == (uint32_t)((double)kMaxPMax / dflt_scale));

    /* Automatic offset-plane expansion must stay capped at kMaxAutoAprogVals (5) even
       when p_scale is raised to 6.0 (previously ceil(2 * 6.0) = 12). With p_max_mult = 1
       on C157 a_d = 420, p_max = 26725 so p_max^2 * ((5+1)/2) < 2^31 (key_bits == 32),
       keeping the batch on the 32-bit key path where max_aprog_vals binds. */
    auto host = make_host_backend(1);
    for (double scale : {2.4, 6.0}) {
        SearchOptions o = base;
        o.p_max_mult = 1;
        o.p_scale = scale;
        o.max_entries32 = 1000000;
        o.qmin = 1;
        o.qmax = 1; /* 1 special-q root -> batch_size = 1 << max_batch_size / 3 */
        const CoeffRanges sr = coefficient_ranges(c, o);
        CHECK(sr.p_max == 26725u);
        CoeffResult res;
        CHECK(search_coefficient(n, c, *host, o, res, nullptr));
        CHECK(res.batches == 1);
        CHECK(res.max_aprog_vals == kMaxAutoAprogVals);
        CHECK(res.multi_plane_batches == 1);
    }

    printf("progression range decouple: p_scale/p_max_mult preserve q_formula, clamp 2^27*64 to 0x7fffffff, "
           "and hold auto offset planes at %u for p_scale 2.4 and 6.0\n",
           kMaxAutoAprogVals);
}

/* the a_d rule: multiples of 60 whose quotient is smooth over the primes below 100, each
   to at most the second power */
bool admissible(uint64_t ad)
{
    if (ad % 60)
        return false;
    uint64_t q = ad / 60;
    for (uint64_t p : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97})
        for (int k = 0; k < 2 && q % p == 0; k++)
            q /= p;
    return q <= 1;
}

void check_ad_sequence()
{
    Mpz n, lo, hi, ad;
    CHECK(n.set_str(kC157));
    mpz_set_ui(lo.get(), 420);
    mpz_set_ui(hi.get(), 420);
    {
        AdSequence s(n, lo, hi, 0);
        CHECK(s.multiplier() == 60 && s.power_limit() == 2);
        CHECK(s.next(ad) && mpz_cmp_ui(ad.get(), 420) == 0 && !s.next(ad));
    }
    /* a range across several sieve blocks (8192 multiples each) */
    mpz_set_ui(lo.get(), 60);
    mpz_set_ui(hi.get(), 2000000);
    AdSequence s(n, lo, hi, 0);
    std::vector<uint64_t> got, want;
    while (s.next(ad))
        got.push_back(mpz_get_ui(ad.get()));
    for (uint64_t x = 60; x <= 2000000; x += 60)
        if (admissible(x))
            want.push_back(x);
    CHECK(got == want);
    /* a begin that isn't a multiple: still multiples, from the next one up */
    mpz_set_ui(lo.get(), 401);
    mpz_set_ui(hi.get(), 1000);
    AdSequence t(n, lo, hi, 0);
    std::vector<uint64_t> got2;
    while (t.next(ad))
        got2.push_back(mpz_get_ui(ad.get()));
    CHECK(!got2.empty() && got2[0] == 420);
    for (uint64_t x : got2)
        CHECK(admissible(x));
    printf("a_d sequence: %zu coefficients up to 2e6 by the rule\n", got.size());
}

std::string rec(int i)
{
    return "c5: 420\nc4: " + std::to_string(i) + "\nc3: 1\nc2: 1\nc1: 1\nc0: 1\nY1: 1\nY0: -1\n";
}

long file_size(const std::string &path)
{
    FILE *f = fopen(path.c_str(), "rb");
    if (!f)
        return -1;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fclose(f);
    return n;
}

void check_partial_checkpoint()
{
    const std::string dir = OUT + "/test_stage1_partial";
    const std::string path = dir + "/in-progress.log";
    std::filesystem::create_directories(dir);
    unlink(path.c_str());
    CoeffResult result;
    result.special_q_min = 1;
    result.special_q_max = 100;
    result.p_min = 100;
    result.p_max = 500;
    result.valid = 1;
    result.records.push_back(rec(1));
    result.engine.bucket_grows = 2;
    result.engine.candidate_grows = 3;
    result.engine.found_grows = 5;
    result.engine.hash_caps = 7;
    result.engine.hash_cuts = 11;
    {
        PartialCoeff journal(dir, "original");
        journal.save(0, {2, 21, 100, 77, 1}, result);
        ++result.engine.bucket_grows;
        journal.save(0, {3, 30, 100, 81, 0}, result); /* interval without a new polynomial */
    }
    const auto rejects = [&](const char *identity, const char *reason) {
        const long bytes = file_size(path);
        PartialCoeff journal(dir, identity);
        CHECK(journal.saved() && journal.unit() == 0);
        bool rejected = false;
        try {
            journal.check_compatible();
        } catch (const RunError &e) {
            const std::string message = e.what();
            rejected = message.find(path) != std::string::npos && message.find(reason) != std::string::npos &&
                       message.find("move the file aside") != std::string::npos;
        }
        CHECK(rejected && file_size(path) == bytes);
    };
    rejects("another-build", "different stage 1 settings or build");
    {
        PartialCoeff journal(dir, "original");
        CHECK(journal.unit() == 0 && journal.position().batches == 3 && journal.records() == 1);
        const CoeffResult restored = journal.read();
        CHECK(restored.special_q_min == 1 && restored.special_q_max == 100 && restored.p_min == 100 &&
              restored.p_max == 500 && restored.records == result.records);
        CHECK(restored.engine.bucket_grows == 3 && restored.engine.candidate_grows == 3 &&
              restored.engine.found_grows == 5 && restored.engine.hash_caps == 7 && restored.engine.hash_cuts == 11);
        journal.discard();
    }
    {
        FramedLog log(path, [](const LogFrame &) { return false; });
        const std::string payload = "P1 0 original 1 10 100 11 0 0\n0 0 0 0 0 0 0 0\n";
        log.commit('P', payload, 'C', "C " + sha256_hex(payload) + "\n", [](const char *) {});
    }
    rejects("original", "original executable");
    {
        PartialCoeff journal(dir, "original");
        journal.discard(); /* a stale P1 journal can be cleared once the unit is committed */
    }
    CHECK(!std::filesystem::exists(path));
}

void check_hitlog()
{
    const std::string path = OUT + "/test_stage1_hits.log";
    unlink(path.c_str());
    {
        HitLog log(path);
        CHECK(log.units().empty() && log.published() == 0);
        log.commit_unit(1, "480", {rec(3), rec(1)});
        CHECK(log.published() == 0); /* unit 0 missing */
        log.commit_unit(0, "420", {rec(2), rec(10), rec(1)});
        log.commit_unit(2, "540", {});
        CHECK(log.published() == 3);
        const std::vector<std::string> r0 = log.read_unit(log.units().at(0));
        /* bytewise order */
        CHECK(r0.size() == 3 && r0[0] == rec(1) && r0[1] == rec(10) && r0[2] == rec(2));
        bool refused = false;
        try {
            log.commit_unit(1, "480", {});
        } catch (const std::exception &) {
            refused = true;
        }
        CHECK(refused);
    }
    const long good = file_size(path);
    {
        HitLog log(path);
        CHECK(log.units().size() == 3 && log.published() == 3 && log.truncated() == 0);
        CHECK(log.units().at(1).ad == "480" && log.units().at(1).count == 2);
        CHECK(log.read_unit(log.units().at(2)).empty());
    }
    /* a torn tail: half a frame, an H without its D */
    {
        std::ofstream f(path, std::ios::app | std::ios::binary);
        const std::string h = log_frame('H', "H 3 600 1\n" + rec(5) + "\n");
        f << h << log_frame('D', "D 3 600 1 x").substr(0, 7);
    }
    {
        HitLog log(path);
        CHECK(log.units().size() == 3 && log.truncated() > 0 && file_size(path) == good);
    }
    {
        std::ofstream f(path, std::ios::app | std::ios::binary);
        f << log_frame('H', "H 3 600 1\n" + rec(5) + "\n");
    }
    {
        HitLog log(path);
        CHECK(log.units().size() == 3 && file_size(path) == good);
        /* the stop: units after it are never published */
        log.commit_unit(4, "660", {rec(7)});
        CHECK(log.published() == 3 && log.published_polys() == 5);
        uint64_t at = 99;
        CHECK(!log.first_reaching(0, at) && !log.first_reaching(6, at) && at == 99);
        CHECK(log.first_reaching(3, at) && at == 0 && log.first_reaching(5, at) && at == 1);
        log.write_stop(3, "600");
        CHECK(log.published() == 3);
        log.commit_unit(3, "600", {rec(5)});
        CHECK(log.published() == 4 && log.published_polys() == 6 && log.first_reaching(6, at) && at == 3);
        /* a unit after the stop: a reopen would call it corruption, so it is refused */
        bool after = false;
        try {
            log.commit_unit(5, "720", {});
        } catch (const std::exception &) {
            after = true;
        }
        CHECK(after);
    }
    {
        HitLog log(path);
        CHECK(log.stopped() && log.stop_idx() == 3 && log.stop_ad() == "600" && log.published() == 4 &&
              log.units().size() == 5 && log.published_polys() == 6);
    }
    /* damage before the tail: corruption, the log is left alone */
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(20);
        f.put('#');
    }
    const long damaged = file_size(path);
    bool refused = false;
    try {
        HitLog log(path);
    } catch (const std::exception &) {
        refused = true;
    }
    CHECK(refused && file_size(path) == damaged);
    unlink(path.c_str());
    printf("hit log: reopen, torn tails dropped, corruption refused, stop, out-of-order units\n");
}

/* xorshift64: the wide tests' generator, fixed seeds */
struct XorShift64 {
    uint64_t x;
    uint64_t operator()()
    {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return x;
    }
    /* a draw shifted right by a second draw mod k, in that order (the two calls in one
       expression would be unsequenced) */
    uint64_t shifted(uint64_t k)
    {
        const uint64_t v = (*this)();
        return v >> ((*this)() % k);
    }
    /* a 128-bit draw, high word first */
    unsigned __int128 wide()
    {
        const uint64_t hi = (*this)();
        return (unsigned __int128)hi << 64 | (*this)();
    }
};

/* 64-bit special-q (this project's, above msieve's MAX_SPECIAL_Q): the kernels' wide
   reduction and gcd against 128-bit and std::gcd references */
void check_wide_arith()
{
    XorShift64 rnd{0x9e3779b97f4a7c15ull};
    for (int i = 0; i < 300000; i++) {
        const uint64_t lo = rnd();
        const uint64_t hi = i % 4 == 0 ? 0 : rnd.shifted(64);
        /* odd m > 1, as p^2 is: small, below 2^32 (the 32-bit kernels' one-multiply
           path), above, and near 2^64, where a doubling carries */
        uint64_t m = rnd.shifted(64) | 1;
        if (i % 7 == 0)
            m = (~0ull - rnd() % 1000) | 1;
        if (m == 1)
            m = 3;
        const u128 v = (u128)hi << 64 | lo;
        uint64_t two64 = ~0ull;
        CHECK(s1_mod_wide(lo, hi, m, two64) == (uint64_t)(v % m));
        CHECK(s1_mod_wide(lo ^ 1, hi, m, two64) == (uint64_t)((v ^ 1) % m)); /* the cached 2^64 mod m */
    }
    for (int i = 0; i < 300000; i++) {
        const uint32_t p = (uint32_t)rnd() | 1u;
        uint64_t q = rnd.shifted(48);
        if (i % 5 == 0)
            q = (uint64_t)p * (rnd() % 100000000 + 1); /* p divides q */
        if (q == 0)
            q = 1;
        CHECK(s1_gcd_q<true>(p, q) == std::gcd((uint64_t)p, q));
        if (!(q >> 32))
            CHECK(s1_gcd_q<false>(p, q) == std::gcd((uint64_t)p, q));
    }
    /* mpz_set_u128 and mpz_get_u128 round trip; out of range is refused */
    Mpz z;
    for (int i = 0; i < 1000; i++) {
        const u128 x = i % 2 ? rnd.wide() : (u128)rnd();
        mpz_set_u128(z.get(), x);
        CHECK(mpz_get_u128(z.get()) == x);
    }
    auto refused = [&](const char *v) {
        mpz_set_str(z.get(), v, 10);
        try {
            mpz_get_u128(z.get());
        } catch (const std::range_error &) {
            return true;
        }
        return false;
    };
    CHECK(refused("-1") && refused("340282366920938463463374607431768211456")); /* 2^128 */
    CHECK(!refused("340282366920938463463374607431768211455"));
    printf("wide special-q arithmetic: s1_mod_wide and s1_gcd_q on 600000 random cases, the 128-bit GMP round "
           "trip\n");
}

/* special-q above 2^32 on the C194 at a_d 60060: the default ranges keep msieve's clamp,
   an explicit qmax lifts it (the formula still bounding it), and every (q, root) the
   factory gives in a window above 2^32 is right: q in the window, each root r with
   (r + trans_m0)^d = trans_N mod q^2 exactly, the roots of a q distinct, and as many
   pairs as count() says */
void check_specialq_above_2_32()
{
    Mpz n;
    CHECK(n.set_str(kC194));
    Coeff c;
    mpz_set_ui(c.high_coeff.get(), 60060);
    const double norm = default_stage1_norm(n);
    coeff_bounds(c, n, norm);
    SearchOptions o;
    o.stage1_norm = norm;
    const CoeffRanges r0 = coefficient_ranges(c, o);
    CHECK(r0.special_q_max == 0xffffffffull && r0.q_hi == 0xffffffffull);
    const uint64_t lo = 1ull << 32, hi = lo + 400000;
    o.qmin = lo;
    o.qmax = hi;
    const CoeffRanges r = coefficient_ranges(c, o);
    /* special_q_max and q_formula belong to the coefficient: the window moves only q_lo, q_hi */
    CHECK(r.special_q_max == 0xffffffffull && r.q_formula == r0.q_formula && r.q_lo == lo && r.q_hi == hi);
    CHECK(r0.q_formula > 3ull << 32 && r0.q_formula < 4ull << 32);
    CHECK(r.p_min == r0.p_min && r.p_max == r0.p_max);
    o.qmax = 1ull << 40; /* past the formula's 3.54 x 2^32 */
    const CoeffRanges rf = coefficient_ranges(c, o);
    CHECK(rf.special_q_max == 0xffffffffull && rf.q_hi == rf.q_formula && rf.q_formula == r0.q_formula);

    AprogFactory f;
    f.init(c, 2, 200000, 1, c.degree, true); /* as search_coefficient's q_fb */
    /* just above 2^32, where q^2 barely passes 64 bits, and at 3 x 2^32, where most
       roots mod q^2 need the high word */
    for (const uint64_t wlo : {lo, (uint64_t)3 << 32}) {
        const uint64_t whi = wlo + 400000;
        const uint64_t want = f.count(wlo, whi, c.degree, kMaxRoots);
        uint64_t pairs = 0, qs = 0, wide_roots = 0;
        uint64_t saved_q = 0, next_q = 0;
        std::vector<u128> saved_roots, next_roots;
        bool bad = false;
        Mpz qq, v, m0, t;
        f.reset(wlo, whi, c.degree, kMaxRoots);
        while (f.next(c, [&](uint64_t q, uint32_t num_roots, const u128 *roots) {
            qs++;
            pairs += num_roots;
            if (qs == 15) {
                saved_q = q;
                saved_roots.assign(roots, roots + num_roots);
            }
            if (qs == 16) {
                next_q = q;
                next_roots.assign(roots, roots + num_roots);
            }
            if (q < wlo || q > whi || num_roots < c.degree || num_roots > kMaxRoots)
                bad = true;
            mpz_set_ui(qq.get(), q);
            mpz_mul(qq.get(), qq.get(), qq.get());
            mpz_tdiv_r(m0.get(), c.trans_m0.get(), qq.get());
            mpz_tdiv_r(t.get(), c.trans_N.get(), qq.get());
            std::set<u128> seen;
            for (uint32_t i = 0; i < num_roots; i++) {
                const u128 x = roots[i];
                if (x >> 64)
                    wide_roots++;
                if (!seen.insert(x).second)
                    bad = true;
                mpz_set_u128(v.get(), x);
                if (mpz_cmp(v.get(), qq.get()) >= 0)
                    bad = true;
                mpz_add(v.get(), v.get(), m0.get());
                mpz_powm_ui(v.get(), v.get(), c.degree, qq.get());
                if (mpz_cmp(v.get(), t.get()))
                    bad = true;
            }
        }) != kSearchDone) {
        }
        CHECK(!bad && pairs == want && qs > 100);
        f.reset(wlo, whi, c.degree, kMaxRoots);
        CHECK(f.restore_after(c, saved_q, [&](uint64_t q, uint32_t count, const u128 *roots) {
            CHECK(q == saved_q && std::vector<u128>(roots, roots + count) == saved_roots);
        }));
        CHECK(f.next(c, [&](uint64_t q, uint32_t count, const u128 *roots) {
            CHECK(q == next_q && std::vector<u128>(roots, roots + count) == next_roots);
        }) == next_q);
        if (wlo != lo)
            CHECK(wide_roots > pairs / 2);
        printf("special-q above 2^32: C194 a_d 60060, q %llu..%llu: %llu q, %llu roots (%llu past 64 bits)%s\n",
               (unsigned long long)wlo, (unsigned long long)whi, (unsigned long long)qs, (unsigned long long)pairs,
               (unsigned long long)wide_roots, bad ? ", WRONG" : ", all exact");
    }
}

void check_equal_prefix_transforms()
{
    /* Adjacent C116 records at a_d = 840. The second q has q^2 = 2^32 mod p^2,
       so its Montgomery multiplication leaves the preceding prefix unchanged.
       The expected residues are (start - qroot) / q^2 modulo p^2. */
    const uint32_t p = 29893, start = 864166364;
    const uint64_t q1 = 1648991, q2 = 21436883;
    const SpecialQ batch[] = {{q1, q1 * q1, 1558179880192ull}, {q2, q2 * q2, 32849312357766ull}};
    const uint32_t expected[] = {233752721, 142987898};
    uint32_t roots32[2] = {};
    uint64_t planes[4] = {};
    trans_pp32_r32<false>(0, 0, &p, 1, &start, 1, nullptr, roots32, batch, nullptr, 2, 2, 1, 0, 1);
    trans_pp32_r64<false>(0, 0, &p, 1, &start, 1, nullptr, planes, batch, nullptr, 2, 2, 1, 0, 2);
    for (unsigned i = 0; i < 2; i++) {
        CHECK(roots32[i] == expected[i]);
        CHECK((int64_t)planes[i] == (int64_t)expected[i] - (int64_t)p * p);
        CHECK(planes[2 + i] == expected[i]);
    }

    /* The 64-bit Montgomery identity is 2^64 mod p^2. Give the wide q two
       roots with known offsets -1 and -2, after a non-coprime q to skip. */
    const uint32_t p64 = 65537;
    const uint64_t pp = (uint64_t)p64 * p64, start64 = 25;
    const uint64_t wide_q = (1ull << 32) + pp;
    const u128 square = (u128)wide_q * wide_q;
    const uint64_t step = (uint64_t)(square % pp);
    const SpecialQ wide[] = {{3, 9, 7}, {p64, pp, 0}, {wide_q, (uint64_t)square, start64 + step},
                             {wide_q, (uint64_t)square, start64 + 2 * step}};
    const SpecialQHi hi[] = {{}, {}, {(uint64_t)(square >> 64), 0}, {(uint64_t)(square >> 64), 0}};
    int64_t roots64[4] = {};
    const std::vector<uint64_t> r2_p64 = pp_r2_of(&p64, 1);
    trans_pp64_r64<false, true>(0, 0, &p64, 1, PpInfo{r2_p64.data(), 1}, &start64, 1, nullptr, roots64, wide, hi, 4, 4, 1,
                                0, 1);
    CHECK(roots64[0] == 2 && roots64[1] == 0 && roots64[2] == -1 && roots64[3] == -2);

    /* Two *distinct* wide special-q with equal stored running-product prefixes, for
       the pp64_r64 path. q_b == -2^32 (mod p^2), so q_b^2 == 2^64 (mod p^2), the
       64-bit Montgomery identity: multiplying it in leaves the product unchanged,
       so q_b's stored prefix equals q_a's. q_a is an ordinary wide q, so the two
       squares differ mod p^2, and so do the inverses they need. The backward pass
       must key the merge on the special-q itself (q_batch[].p), not on the running
       product, or it folds q_b into q_a's group and q_b gets q_a's inverse.
       (If q_a == +-2^32 too, the squares would be equal and the merged group would
       still get the right inverse, so the bug would pass unseen.) Regresses the
       equal-prefix merge bug for the wide path (the 32-bit variants are covered
       above). */
    const uint64_t qa = ((uint64_t)1 << 32) + 5;       /* == 6 (mod p64): coprime */
    const uint64_t qb = 2 * pp - ((uint64_t)1 << 32);  /* == -2^32 (mod pp) */
    CHECK(qa != qb && qa > ((uint64_t)1 << 32) && qb > ((uint64_t)1 << 32));
    const u128 sa = (u128)qa * qa, sb = (u128)qb * qb;
    CHECK((uint64_t)(sb % pp) == (uint64_t)(((u128)1 << 64) % pp)); /* q_b keeps the prefix */
    CHECK((uint64_t)(sa % pp) != (uint64_t)(sb % pp));                /* but needs another inverse */
    const SpecialQ two[] = {{qa, (uint64_t)sa, 123456789}, {qb, (uint64_t)sb, 987654321}};
    const SpecialQHi twohi[] = {{(uint64_t)(sa >> 64), 0}, {(uint64_t)(sb >> 64), 0}};
    int64_t out[2] = {};
    trans_pp64_r64<false, true>(0, 0, &p64, 1, PpInfo{r2_p64.data(), 1}, &start64, 1, nullptr, out, two, twohi, 2, 2, 1, 0,
                                1);
    for (unsigned i = 0; i < 2; i++) {
        const uint64_t square = (uint64_t)(((u128)two[i].p * two[i].p) % pp), root = two[i].root_lo % pp;
        const int64_t reduced = out[i] % (int64_t)pp;
        const uint64_t residue = reduced < 0 ? (uint64_t)(reduced + (int64_t)pp) : (uint64_t)reduced;
        CHECK(((u128)residue * square % pp + root) % pp == start64);
    }
}

/* The short transform against the general one on identical inputs, and every emitted
   slot against exact 128-bit arithmetic. Wide false is a batch with every q below 2^32
   (the general kernel's own narrow instance). num_roots 1 takes the record step's
   single-root path, where the scaled start comes out of the record loop (trans.h). */
template <unsigned Groups, bool Wide>
void check_short_wide_transform(uint32_t num_roots)
{
    constexpr uint32_t p[] = {65537, 65539, 65535};
    constexpr uint32_t num_p = 3, entries = 16; /* room for 5 roots a progression */
    constexpr uint64_t start[] = {7,       25,      123,     1234,    2345,    3456,    4567,   5678,
                                  678901,  789012,  890123,  901234,  1012345, 1123456, 1234567};
    CHECK(num_roots >= 1 && num_p * num_roots <= entries);
    const std::vector<uint64_t> r2 = pp_r2_of(p, num_p);
    const uint64_t wide_q = (1ull << 32) + (uint64_t)p[0] * p[0];
    uint64_t qs[] = {3, p[0], 65521};
    if constexpr (Wide)
        qs[Groups - 1] = wide_q;
    const uint32_t root_counts[] = {2, 3, 2};
    std::vector<SpecialQ> q;
    std::vector<SpecialQHi> hi;
    for (uint32_t g = 0; g < Groups; g++) {
        const u128 square = (u128)qs[g] * qs[g];
        for (uint32_t r = 0; r < root_counts[g]; r++) {
            u128 root = (7 + 5 * r) % square;
            if (qs[g] == wide_q)
                root += (u128)1 << 64;
            q.push_back({qs[g], (uint64_t)square, (uint64_t)root});
            hi.push_back({(uint64_t)(square >> 64), (uint64_t)(root >> 64)});
        }
    }
    const uint32_t records = (uint32_t)q.size(), stride = records * entries;
    const ShortQGroups groups = short_q_groups(q.data(), records, Groups);
    constexpr uint32_t ends[] = {2, 5, 7};
    for (uint32_t i = 0; i < Groups; i++)
        CHECK(groups.end[i] == ends[i]);

    for (uint32_t planes : {1u, 2u, 5u})
        for (bool quarter : {false, true}) {
            if (quarter && planes != 1)
                continue;
            for (uint32_t tile_size : {1u, 2u, 4u, 8u}) {
                // Single-plane buffers are reused without a clear. A stale nonzero
                // key must be overwritten even when this progression is noncoprime.
                std::vector<int64_t> output(stride * planes, planes == 1 ? 99 : 0);
                for (uint32_t i = 0; i < output.size(); i++)
                    if (i % entries >= num_p * num_roots)
                        output[i] = 99; // An adjacent group owns these slots.
                auto general = output;
                // The kOnePlane instances, which the GPU launches for every batch whose
                // special-q filled it; the host reference keeps the general ones.
                const bool one_plane = planes == 1;
                // ...and the kNR = 5 ones, which hoist the five-root group's scaled starts
                const bool hoist = one_plane && num_roots == 5;
                auto flat = output, flat_general = output, hoisted = output, hoisted_general = output;
                const uint32_t tiles = (records + tile_size - 1) / tile_size;
                for (uint32_t tile = 0; tile <= tiles; tile++)
                    for (uint32_t pi = 0; pi < num_p; pi++) {
                        if (tile < tiles) {
                            trans_pp64_r64<false, Wide>(pi, tile, p, num_p, PpInfo{r2.data(), num_p}, start, num_roots,
                                                        nullptr, general.data(), q.data(), hi.data(), records,
                                                        tile_size, entries, 0, planes, quarter);
                            if (one_plane)
                                trans_pp64_r64<false, Wide, true>(pi, tile, p, num_p, PpInfo{r2.data(), num_p}, start,
                                                                  num_roots, nullptr, flat_general.data(), q.data(),
                                                                  hi.data(), records, tile_size, entries, 0, planes,
                                                                  quarter);
                            if (hoist)
                                trans_pp64_r64<false, Wide, true, 5>(pi, tile, p, num_p, PpInfo{r2.data(), num_p}, start,
                                                                     num_roots, nullptr, hoisted_general.data(),
                                                                     q.data(), hi.data(), records, tile_size,
                                                                     entries, 0, planes, quarter);
                        }
                        trans_pp64_r64_short<Groups, Wide>(pi, tile, p, num_p, PpInfo{r2.data(), num_p}, start, num_roots,
                                                           output.data(), q.data(), hi.data(), groups, records,
                                                           tile_size, entries, planes, quarter);
                        if (one_plane)
                            trans_pp64_r64_short<Groups, Wide, true>(pi, tile, p, num_p, PpInfo{r2.data(), num_p}, start,
                                                                     num_roots, flat.data(), q.data(), hi.data(),
                                                                     groups, records, tile_size, entries, planes,
                                                                     quarter);
                        if (hoist)
                            trans_pp64_r64_short<Groups, Wide, true, 5>(pi, tile, p, num_p, PpInfo{r2.data(), num_p}, start,
                                                                        num_roots, hoisted.data(), q.data(),
                                                                        hi.data(), groups, records, tile_size,
                                                                        entries, planes, quarter);
                    }
                CHECK(output == general);
                if (one_plane) {
                    CHECK(flat == output);
                    CHECK(flat_general == general);
                }
                if (hoist) {
                    CHECK(hoisted == output);
                    CHECK(hoisted_general == general);
                }
                for (uint32_t r = 0; r < records; r++)
                    for (uint32_t i = 0; i < num_p * num_roots; i++) {
                        const uint64_t progression = p[i % num_p], pp = progression * progression;
                        const bool coprime = std::gcd(progression, q[r].p) == 1;
                        const uint64_t root = (uint64_t)(((u128)hi[r].root_hi << 64 | q[r].root_lo) % pp);
                        const uint64_t square = (uint64_t)(((u128)q[r].p * q[r].p) % pp);
                        for (uint32_t plane = 0; plane < planes; plane++) {
                            const int64_t offset = output[plane * stride + r * entries + i];
                            if (!coprime) {
                                CHECK(offset == 0);
                                continue;
                            }
                            const int64_t modulus = (int64_t)pp;
                            const int64_t lo = planes == 1 ? -(int64_t)(pp / (quarter ? 4 : 2)) :
                                ((int64_t)plane - planes / 2) * modulus;
                            const int64_t reduced = offset % modulus;
                            const uint64_t residue = reduced < 0 ? reduced + modulus : reduced;
                            CHECK(offset >= lo && offset < lo + modulus);
                            CHECK((((u128)residue * square % pp) + root) % pp == start[i]);
                        }
                    }
            }
        }
}

/* The gcd skip (trans.h's PpInfo, coprime_from): with every p coprime to every special-q
   the transform must produce exactly what the gcd path produces, and with a p that shares
   a factor the two must differ -- otherwise the equality check would pass for the trivial
   reason that the flag changes nothing.

   The sharing case needs a **composite** p, which is the whole reason coprime_from is
   restricted to the large-prime suffix. A prime p dividing q is not such a case: there
   p^2 divides q^2, so the skip computes q^2 mod p^2 == 0 and lands on the same zero the
   gcd path writes. Only a p with a factor in common with q but not dividing it makes the
   skip visibly wrong, and every composite p the factory builds has factors in [100, 5000]
   that a special-q may well carry. Both pp64 transforms, narrow and wide q. */
void check_coprime_skip()
{
    constexpr uint32_t num_p = 3, num_roots = 1, entries = num_p * num_roots;
    constexpr uint64_t start[] = {7, 25, 123};
    /* 196611 = 3 * 65537: composite, with a small factor a special-q can carry */
    const uint32_t p_coprime[] = {65537, 65539, 65543};
    const uint32_t p_shares[] = {196611, 65539, 65543};

    for (int wide_case = 0; wide_case < 2; wide_case++) {
        for (int shares = 0; shares < 2; shares++) {
            const uint32_t *p = shares ? p_shares : p_coprime;
            const std::vector<uint64_t> r2 = pp_r2_of(p, num_p);
            std::vector<uint64_t> qv = {3, 7, 1001 /* 7 * 11 * 13 */};
            if (wide_case)
                for (uint64_t &v : qv)
                    v = (1ull << 32) + (v == 3 ? 2 : v); /* 2^32 == 1 mod 3, so +2 keeps 3 | q */

            /* state the precondition rather than trust the arithmetic above */
            bool any_shared = false, any_divides = false;
            for (uint32_t i = 0; i < num_p; i++)
                for (uint64_t v : qv) {
                    const uint32_t g = (uint32_t)std::gcd((uint64_t)p[i], v);
                    if (g != 1)
                        any_shared = true;
                    if (v % p[i] == 0)
                        any_divides = true;
                }
            CHECK(any_shared == (shares != 0));
            CHECK(!any_divides); /* see the comment: that case cannot tell the arms apart */

            std::vector<SpecialQ> q;
            std::vector<SpecialQHi> hi;
            for (uint64_t v : qv) {
                const u128 sq = (u128)v * v;
                q.push_back(SpecialQ{v, (uint64_t)sq, 5});
                hi.push_back(SpecialQHi{(uint64_t)(sq >> 64), 0});
            }
            const uint32_t records = (uint32_t)q.size();
            const ShortQGroups groups = {{1, 2, 3}};
            const SpecialQHi *hp = wide_case ? hi.data() : nullptr;

            std::vector<int64_t> gcd_path(records * entries, 0), skip_path(records * entries, 0);
            std::vector<int64_t> gcd_short(records * entries, 0), skip_short(records * entries, 0);
            for (uint32_t pi = 0; pi < num_p; pi++)
                for (int skip = 0; skip < 2; skip++) {
                    const PpInfo info{r2.data(), skip ? 0u : num_p};
                    int64_t *gen = skip ? skip_path.data() : gcd_path.data();
                    int64_t *sh = skip ? skip_short.data() : gcd_short.data();
                    if (wide_case) {
                        trans_pp64_r64<false, true, true, 0>(pi, 0, p, num_p, info, start, num_roots, nullptr, gen,
                                                            q.data(), hp, records, records, entries, 0, 1, false);
                        trans_pp64_r64_short<3, true, true, 0>(pi, 0, p, num_p, info, start, num_roots, sh, q.data(),
                                                              hp, groups, records, records, entries, 1, false);
                    } else {
                        trans_pp64_r64<false, false, true, 0>(pi, 0, p, num_p, info, start, num_roots, nullptr, gen,
                                                             q.data(), hp, records, records, entries, 0, 1, false);
                        trans_pp64_r64_short<3, false, true, 0>(pi, 0, p, num_p, info, start, num_roots, sh, q.data(),
                                                               hp, groups, records, records, entries, 1, false);
                    }
                }
            /* the two transforms must agree with each other whatever the flag says */
            CHECK(gcd_path == gcd_short);
            CHECK(skip_path == skip_short);
            if (!shares) {
                CHECK(gcd_path == skip_path);
            } else {
                CHECK(gcd_path != skip_path);
                CHECK(gcd_short != skip_short);
                /* The boundary itself: coprime_from = 1 leaves the composite p[0] on the
                   gcd path and lets only the two primes skip, which is the real shape of
                   a group. It must match the gcd path exactly. An off-by-one the safe way
                   (`>` for `>=`) is invisible here, since taking the gcd path is always
                   correct; one the unsafe way lets p[0] skip and shows up as a
                   difference, which is the direction worth catching. */
                std::vector<int64_t> edge(records * entries, 0), edge_short(records * entries, 0);
                for (uint32_t pi = 0; pi < num_p; pi++) {
                    const PpInfo info{r2.data(), 1};
                    if (wide_case) {
                        trans_pp64_r64<false, true, true, 0>(pi, 0, p, num_p, info, start, num_roots, nullptr,
                                                            edge.data(), q.data(), hp, records, records, entries, 0,
                                                            1, false);
                        trans_pp64_r64_short<3, true, true, 0>(pi, 0, p, num_p, info, start, num_roots,
                                                              edge_short.data(), q.data(), hp, groups, records,
                                                              records, entries, 1, false);
                    } else {
                        trans_pp64_r64<false, false, true, 0>(pi, 0, p, num_p, info, start, num_roots, nullptr,
                                                             edge.data(), q.data(), hp, records, records, entries, 0,
                                                             1, false);
                        trans_pp64_r64_short<3, false, true, 0>(pi, 0, p, num_p, info, start, num_roots,
                                                               edge_short.data(), q.data(), hp, groups, records,
                                                               records, entries, 1, false);
                    }
                }
                CHECK(edge == gcd_path);
                CHECK(edge_short == gcd_short);
            }
        }
    }
    printf("coprime skip: both pp64 transforms equal the gcd path when every p is coprime, and differ when a "
           "composite p shares a factor with a special-q, for narrow and wide q\n");
}

void check_quarter_offset_transforms()
{
    for (unsigned variant = 0; variant < 3; variant++) {
        const uint32_t p = variant == 0 ? 50021 : variant == 1 ? 65521 : 5000003;
        const uint64_t pp = (uint64_t)p * p;
        const uint64_t positive_end = (3 * pp + 3) / 4;
        const uint64_t q = variant == 2 ? (1ull << 32) + 5 : 7;
        const u128 qq = (u128)q * q;
        const SpecialQ batch[] = {{3, 9, 2}, {3, 9, 3}, {p, pp, 0}, {q, (uint64_t)qq, 4}};
        const SpecialQHi hi[] = {{}, {}, {}, {(uint64_t)(qq >> 64), 0}};
        const uint64_t residues[] = {0, positive_end - 1, positive_end, positive_end + 1};
        for (const uint64_t residue : residues) {
            const uint64_t start = (9 * residue + 2) % pp;
            const uint32_t start32 = (uint32_t)start;
            uint32_t narrow[4] = {};
            uint64_t wide[4] = {};
            int64_t wide_modulus[4] = {};
            const std::vector<uint64_t> r2_one = pp_r2_of(&p, 1);
            if (variant == 0)
                trans_pp32_r32<false>(0, 0, &p, 1, &start32, 1, nullptr, narrow, batch, nullptr,
                                      4, 4, 1, 0, 1, true);
            else if (variant == 1)
                trans_pp32_r64<false>(0, 0, &p, 1, &start32, 1, nullptr, wide, batch, nullptr,
                                      4, 4, 1, 0, 1, true);
            else
                trans_pp64_r64<false, true>(0, 0, &p, 1, PpInfo{r2_one.data(), 1}, &start, 1, nullptr, wide_modulus,
                                            batch, hi, 4, 4, 1, 0, 1, true);
            for (unsigned i = 0; i < 4; i++) {
                const int64_t offset = variant == 0 ? (int32_t)narrow[i] :
                    variant == 1 ? (int64_t)wide[i] : wide_modulus[i];
                if (i == 2) {
                    CHECK(offset == 0);
                    continue;
                }
                CHECK(4 * offset >= -(int64_t)pp && 4 * offset < 3 * (int64_t)pp);
                const uint64_t nonnegative = offset < 0 ? offset + (int64_t)pp : offset;
                const u128 square = (u128)batch[i].p * batch[i].p;
                CHECK((square * nonnegative + batch[i].root_lo) % pp == start);
                if (i == 0)
                    CHECK(nonnegative == residue);
            }
        }
    }
}

/* the three transform kernels on special-q above 2^32 against the same kernel on an
   equivalent narrow batch: per p, q^2 and the roots reduced mod p^2 with 128-bit
   arithmetic (not s1_mod_wide), and each distinct q replaced by a distinct 32-bit value
   with the same residue mod p, so the same gcd with p and the same grouping (q mod p
   plus p times the q's place in the batch). That is msieve's path, which the goldens
   cover. The wide batch runs the kWide kernels with its high words; the narrow one the
   kWide = false kernels (msieve's), and again the kWide kernels with all-zero high
   words, as a batch that mixes q below and above 2^32 has. One p a case; one to three
   roots a q; some q that p divides, and neighbours that a grouping by q mod p or by the
   low word would merge (q + k p, q + k 2^32); one and two offsets per progression. Each
   side runs as one tile and again in tiles of 1 to 11 special-q, so the batch index
   the high words are read by starts away from 0. */
void check_wide_transforms()
{
    XorShift64 rnd{0x243f6a8885a308d3ull};
    int cases = 0, tiled = 0;
    size_t nonzero = 0, entries = 0, near = 0;
    for (int kernel = 0; kernel < 3; kernel++) {
        for (int round = 0; round < 40; round++) {
            /* pp32 kernels need p^2 < 2^32 */
            const uint32_t p = kernel < 2 ? (uint32_t)(20001 + 2 * (rnd() % 20000)) : (uint32_t)(5000001 + 2 * (rnd() % 10000000));
            const uint64_t pp = (uint64_t)p * p;
            const uint32_t num_roots = 1 + (uint32_t)(rnd() % 3);
            const uint32_t aprog = 1 + round % 2;
            std::vector<SpecialQ> wide, narrow;
            std::vector<SpecialQHi> wide_hi, zero_hi;
            uint64_t prev = 0;
            uint32_t groups = 0;
            while (wide.size() < 48) {
                uint64_t q = (1ull << 32) + rnd() % (1ull << 36);
                const uint64_t pick = rnd() % 8;
                if (pick == 0)
                    q = (uint64_t)p * ((q / p) | 1); /* p divides q */
                else if (prev && pick == 1)
                    q = prev + p * (1 + rnd() % 4); /* the same q mod p */
                else if (prev && pick == 2)
                    q = prev + (1ull << 32) * (1 + rnd() % 4); /* the same low word */
                if (q == prev)
                    continue;
                near += prev && (q % p == prev % p || (uint32_t)q == (uint32_t)prev);
                prev = q;
                groups++;
                const u128 q2 = (u128)q * q;
                const uint32_t nr = 1 + (uint32_t)(rnd() % 3);
                const uint32_t qn = (uint32_t)(q % p) + p * groups; /* < 25e6 * 49 < 2^31 */
                for (uint32_t k = 0; k < nr; k++) {
                    const u128 root = rnd.wide() % q2;
                    wide.push_back(SpecialQ{q, (uint64_t)q2, (uint64_t)root});
                    wide_hi.push_back(SpecialQHi{(uint64_t)(q2 >> 64), (uint64_t)(root >> 64)});
                    narrow.push_back(SpecialQ{qn, (uint64_t)(q2 % pp), (uint64_t)(root % pp)});
                    zero_hi.push_back(SpecialQHi{0, 0});
                }
            }
            const uint32_t nq = (uint32_t)wide.size(), num_entries = num_roots;
            const std::vector<uint64_t> r2_one = pp_r2_of(&p, 1);
            std::vector<uint32_t> start32(num_roots);
            std::vector<uint64_t> start64(num_roots);
            for (uint32_t m = 0; m < num_roots; m++)
                start32[m] = (uint32_t)(start64[m] = rnd() % pp);
            const size_t total = (size_t)nq * num_entries * aprog;
            const uint32_t shift = 32 - 6; /* q index above, p below: values only */
            /* side 0: wide, kWide; 1: narrow, msieve's kernels; 2: narrow, kWide, high
               words 0. Tiles of block special-q, all of them, into fresh arrays */
            struct Out {
                std::vector<uint32_t> po, r32;
                std::vector<uint64_t> r64;
                bool operator==(const Out &o) const { return po == o.po && r32 == o.r32 && r64 == o.r64; }
            };
            auto run = [&](int side, uint32_t block) {
                Out o;
                o.po.assign(total, 0);
                o.r32.assign(total, 0);
                o.r64.assign(total, 0);
                const SpecialQ *qb = side ? narrow.data() : wide.data();
                const SpecialQHi *qh = side == 0 ? wide_hi.data() : side == 2 ? zero_hi.data() : nullptr;
                uint32_t *pv = o.po.data();
                for (uint32_t tile = 0; tile * block < nq; tile++) {
                    if (kernel == 0) {
                        if (side == 1)
                            trans_pp32_r32<true, false>(0, tile, &p, 1, start32.data(), num_roots, pv, o.r32.data(),
                                                        qb, nullptr, nq, block, num_entries, shift, aprog);
                        else
                            trans_pp32_r32<true, true>(0, tile, &p, 1, start32.data(), num_roots, pv, o.r32.data(), qb,
                                                       qh, nq, block, num_entries, shift, aprog);
                    } else if (kernel == 1) {
                        if (side == 1)
                            trans_pp32_r64<true, false>(0, tile, &p, 1, start32.data(), num_roots, pv, o.r64.data(),
                                                        qb, nullptr, nq, block, num_entries, shift, aprog);
                        else
                            trans_pp32_r64<true, true>(0, tile, &p, 1, start32.data(), num_roots, pv, o.r64.data(), qb,
                                                       qh, nq, block, num_entries, shift, aprog);
                    } else {
                        if (side == 1)
                            trans_pp64_r64<true, false>(0, tile, &p, 1, PpInfo{r2_one.data(), 1}, start64.data(),
                                                        num_roots, pv, (int64_t *)o.r64.data(), qb, nullptr, nq,
                                                        block, num_entries, shift, aprog);
                        else
                            trans_pp64_r64<true, true>(0, tile, &p, 1, PpInfo{r2_one.data(), 1}, start64.data(),
                                                       num_roots, pv, (int64_t *)o.r64.data(), qb, qh, nq, block,
                                                       num_entries, shift, aprog);
                    }
                }
                return o;
            };
            const Out ref = run(0, nq);
            const uint32_t block = 1 + (uint32_t)(rnd() % 11);
            for (int side = 0; side < 3; side++) {
                if (side)
                    CHECK(run(side, nq) == ref);
                CHECK(run(side, block) == ref);
            }
            for (size_t i = 0; i < total; i++)
                nonzero += (kernel == 0 ? ref.r32[i] : ref.r64[i]) != 0;
            entries += total;
            tiled += (nq + block - 1) / block;
            cases++;
        }
    }
    CHECK(nonzero > entries / 2); /* p divides about 1 q in 8: those entries are 0 */
    CHECK(near > (size_t)cases); /* the merge-prone neighbours are there */
    printf("wide special-q transforms: pp32_r32, pp32_r64, pp64_r64 equal on %d batches of q above 2^32 (%zu q "
           "next to one with the same residue mod p or low word), against msieve's kernels and the wide ones with "
           "zero high words, as one tile and in %d smaller ones (%zu of %zu entries nonzero)\n",
           cases, near, tiled, nonzero, entries);
}

/* the host reference on a slice: deterministic, and every hit an exact polynomial */
void check_host_search()
{
    Mpz n;
    CHECK(n.set_str(kC157));
    Coeff c;
    mpz_set_ui(c.high_coeff.get(), 420);
    SearchOptions o;
    o.stage1_norm = default_stage1_norm(n);
    o.qmax = 300;
    coeff_bounds(c, n, o.stage1_norm);
    std::unique_ptr<CollisionBackend> b = make_host_backend();
    CoeffResult r1, r2;
    CHECK(search_coefficient(n, c, *b, o, r1, nullptr));
    CHECK(search_coefficient(n, c, *b, o, r2, nullptr));
    std::sort(r1.records.begin(), r1.records.end());
    std::sort(r2.records.begin(), r2.records.end());
    CHECK(r1.records == r2.records);
    CHECK(r1.valid == r1.records.size() + r1.filtered + r1.expand_failed && r1.crap == 0);
    printf("host reference: a_d 420, q <= 300: %zu polynomials, %llu batches\n", r1.records.size(),
           (unsigned long long)r1.batches);
}

/* --no-q-bound (SearchOptions::q_bound false): an explicit qmax is absolute. On the C157
   at a_d 420 it passes the size formula's 135631423 and msieve's clamp, while the default
   still stops at the formula. With a norm whose formula stops below 200000, a window past
   it searches special-q with factors past that bound too (the factor base reaches the
   window's top), where the default skips the coefficient, and the host reference finds
   hits there, all valid. */
/* q_slice: the slices of a window tile it exactly, degenerate windows give empty slices,
   and the arithmetic holds at the top of the q range where 64 bits would overflow. */
void check_q_slice()
{
    CoeffRanges r;
    r.q_lo = 1;
    r.q_hi = 135631423; /* the C157 golden's formula bound, as check_no_q_bound pins it */
    for (uint32_t slices : {1u, 2u, 3u, 7u, 64u, 1024u}) {
        uint64_t covered = 0, prev_end = 0;
        bool first = true;
        for (uint32_t k = 0; k < slices; k++) {
            const QSlice w = q_slice(r, k, slices);
            CHECK(!w.empty); /* the window is far wider than 1024 */
            CHECK(w.q_lo <= w.q_hi);
            CHECK(w.q_lo >= r.q_lo && w.q_hi <= r.q_hi);
            if (first) {
                CHECK(w.q_lo == r.q_lo); /* slice 0 owns q = 1: the trivial special-q */
                first = false;
            } else {
                CHECK(w.q_lo == prev_end + 1); /* no gap, no overlap */
            }
            prev_end = w.q_hi;
            covered += w.q_hi - w.q_lo + 1;
        }
        CHECK(prev_end == r.q_hi);                        /* the last slice reaches the top */
        CHECK(covered == r.q_hi - r.q_lo + 1);            /* and together they are the window */
    }
    /* out of range, and a zero count, are empty rather than the whole window */
    CHECK(q_slice(r, 0, 0).empty);
    CHECK(q_slice(r, 5, 5).empty);
    CHECK(q_slice(r, 99, 5).empty);

    /* Fewer q than slices. Which slices get the q follows from the floor division, so pin
       it rather than describe it loosely: with q_lo = 1, q_hi = 2 and 4 slices, slice k
       spans [1 + 2k/4, 1 + 2(k+1)/4), so slices 1 and 3 get one q each and 0 and 2 get
       none -- the trailing slice of each pair, not the leading ones. */
    CoeffRanges tiny;
    tiny.q_lo = 1;
    tiny.q_hi = 2; /* the --qmin 1 --qmax 2 --q-slices 4 case */
    uint32_t nonempty = 0;
    for (uint32_t k = 0; k < 4; k++) {
        const QSlice w = q_slice(tiny, k, 4);
        CHECK(w.empty == (k % 2 == 0)); /* 0 and 2 empty, 1 and 3 one q each */
        if (!w.empty) {
            CHECK(w.q_lo == w.q_hi);
            nonempty++;
        }
    }
    CHECK(nonempty == 2);
    CHECK(q_slice(tiny, 1, 4).q_lo == 1 && q_slice(tiny, 3, 4).q_lo == 2);
    CHECK(!q_slice(tiny, 0, 2).empty && !q_slice(tiny, 1, 2).empty);
    CHECK(q_slice(tiny, 0, 2).q_lo == 1 && q_slice(tiny, 1, 2).q_hi == 2);

    /* a window the coefficient's bound misses entirely (check_window_reaches' test):
       every slice is empty, not a 2^64-wide one from the underflow of q_hi - q_lo + 1 */
    CoeffRanges missed;
    missed.q_lo = 1000;
    missed.q_hi = 999;
    for (uint32_t k = 0; k < 4; k++)
        CHECK(q_slice(missed, k, 4).empty);

    /* the top of the documented q range: q_hi * slices overflows 64 bits, so the bounds
       are computed in 128. kStage1QLimit is 2^62. */
    CoeffRanges wide;
    wide.q_lo = 1;
    wide.q_hi = (1ull << 62) - 1;
    uint64_t end = 0;
    for (uint32_t k = 0; k < 1024; k++) {
        const QSlice w = q_slice(wide, k, 1024);
        CHECK(!w.empty && w.q_lo <= w.q_hi);
        CHECK(k == 0 ? w.q_lo == 1 : w.q_lo == end + 1);
        end = w.q_hi;
    }
    CHECK(end == wide.q_hi);
    printf("q_slice: 1-1024 slices tile the window exactly, empty slices for a narrow or missed window, "
           "and 128-bit bounds at the top of the q range\n");
}

void check_no_q_bound()
{
    Mpz n;
    CHECK(n.set_str(kC157));
    Coeff c;
    mpz_set_ui(c.high_coeff.get(), 420);
    const double norm = default_stage1_norm(n);
    coeff_bounds(c, n, norm);
    SearchOptions o;
    o.stage1_norm = norm;
    const CoeffRanges r0 = coefficient_ranges(c, o);
    CHECK(r0.special_q_max == 135631423u && r0.q_formula == 135631423u);
    o.q_bound = false;
    o.qmax = 10 * r0.special_q_max;
    const CoeffRanges r = coefficient_ranges(c, o);
    CHECK(r.q_lo == 1 && r.q_hi == o.qmax && r.special_q_max == r0.special_q_max && r.q_formula == r0.q_formula);
    CHECK(r.p_min == r0.p_min && r.p_max == r0.p_max);
    o.qmin = 1ull << 32;
    o.qmax = 1ull << 40;
    const CoeffRanges w = coefficient_ranges(c, o);
    CHECK(w.q_lo == 1ull << 32 && w.q_hi == 1ull << 40);
    o.q_bound = true;
    const CoeffRanges d = coefficient_ranges(c, o);
    CHECK(d.q_hi == 135631423u && d.q_lo > d.q_hi); /* the default: the formula's bound, an empty window */

    /* a norm 0.09 of msieve's puts the formula's bound near 5e4 */
    Coeff s;
    mpz_set_ui(s.high_coeff.get(), 420);
    SearchOptions so;
    so.stage1_norm = norm * 0.09;
    coeff_bounds(s, n, so.stage1_norm);
    const CoeffRanges sr = coefficient_ranges(s, so);
    CHECK(sr.special_q_max > 10000 && sr.special_q_max < 100000);
    /* 125 q roots, about 6 s, 1 polynomial: hits are rare at this norm (300 wide gave none) */
    so.qmin = sr.special_q_max + 20000;
    so.qmax = so.qmin + 3000;
    AprogFactory wide, msieve;
    wide.init(s, 2, (uint32_t)so.qmax, 1, s.degree, true);
    msieve.init(s, 2, (uint32_t)sr.special_q_max, 1, s.degree, true);
    const uint64_t want = wide.count(so.qmin, so.qmax, s.degree, kMaxRoots);
    CHECK(want > msieve.count(so.qmin, so.qmax, s.degree, kMaxRoots));
    std::unique_ptr<CollisionBackend> b = make_host_backend();
    CoeffResult bounded, unbounded;
    CHECK(search_coefficient(n, s, *b, so, bounded, nullptr));
    CHECK(bounded.skipped && bounded.records.empty());
    so.q_bound = false;
    CHECK(search_coefficient(n, s, *b, so, unbounded, nullptr));
    CHECK(!unbounded.skipped && unbounded.qroots_total == want && unbounded.qroots_done == want);
    CHECK(unbounded.special_q_min == so.qmin && unbounded.special_q_max == so.qmax);
    /* past the bound the search admits collisions and writes polynomials, all of them valid */
    CHECK(unbounded.admitted > 0 && !unbounded.records.empty());
    CHECK(unbounded.crap == 0 && unbounded.not_coprime == 0);
    printf("no q bound: C157 a_d 420 to 10x the formula's 135631423 and past 2^32; at norm x0.09 (bound %llu) the "
           "window %llu-%llu: %llu q roots, %zu polynomials, all valid\n",
           (unsigned long long)sr.special_q_max, (unsigned long long)so.qmin, (unsigned long long)so.qmax,
           (unsigned long long)want, unbounded.records.size());
}

/* one host backend over consecutive coefficients with the same p range, on a C115 (the
   32-bit kernels): the 1-root group's p don't depend on a_d, so its size repeats, and a
   backend that kept the last coefficient's roots would search stale ones. Each search
   must equal a fresh backend's. */
void check_host_backend_reuse()
{
    Mpz n, lo, hi, ad;
    CHECK(n.set_str(std::string(kC157).substr(0, 114) + "1"));
    SearchOptions o;
    o.stage1_norm = default_stage1_norm(n);
    o.qmax = 20000;
    o.aprog = 1;
    mpz_set_ui(lo.get(), 12);
    mpz_set_ui(hi.get(), 100000);
    AdSequence seq(n, lo, hi, 0);
    Coeff prev, cur;
    bool have_prev = false, found = false;
    while (!found && seq.next(ad)) {
        cur = Coeff();
        mpz_set(cur.high_coeff.get(), ad.get());
        coeff_bounds(cur, n, o.stage1_norm);
        if (have_prev) {
            const CoeffRanges a = coefficient_ranges(prev, o), b = coefficient_ranges(cur, o);
            found = a.p_min == b.p_min && a.p_max == b.p_max && b.p_max < 65536;
        }
        if (!found) {
            prev = cur;
            have_prev = true;
        }
    }
    CHECK(found);
    std::unique_ptr<CollisionBackend> shared = make_host_backend(), fresh = make_host_backend();
    CoeffResult r_prev, r_shared, r_fresh;
    CHECK(search_coefficient(n, prev, *shared, o, r_prev, nullptr));
    CHECK(search_coefficient(n, cur, *shared, o, r_shared, nullptr));
    CHECK(search_coefficient(n, cur, *fresh, o, r_fresh, nullptr));
    std::sort(r_shared.records.begin(), r_shared.records.end());
    std::sort(r_fresh.records.begin(), r_fresh.records.end());
    /* stale roots make other collisions, which the admission test mostly drops quietly,
       so the counts are compared as well as the hits */
    CHECK(r_fresh.valid > 0 && r_shared.records == r_fresh.records && r_shared.crap == 0);
    CHECK(r_shared.found == r_fresh.found && r_shared.admitted == r_fresh.admitted &&
          r_shared.engine.dedup == r_fresh.engine.dedup && r_shared.engine.matched == r_fresh.engine.matched);
    CHECK(batch_root_bytes(true, 32) == 8 && batch_root_bytes(false, 32) == 4 && batch_root_bytes(false, 33) == 8);
    printf("host reference: a_d %s after %s (same p range) on a reused backend equals a fresh one (%zu "
           "polynomials)\n",
           cur.high_coeff.str().c_str(), prev.high_coeff.str().c_str(), r_fresh.records.size());
}

/* the host reference behind a backend that fails, or sets the stop, at its n-th batch,
   and records each lane's batches (each one's first special-q) */
class TestBackend : public CollisionBackend {
  public:
    TestBackend(unsigned lanes, int fail_at, int stop_at, std::atomic<bool> *stop)
        : inner_(make_host_backend(lanes)), fail_at_(fail_at), stop_at_(stop_at), stop_(stop), seen_(lanes)
    {
    }
    void begin_coefficient(const std::vector<const PGroup *> &groups, bool pp_is_64, uint32_t num_entries) override
    {
        inner_->begin_coefficient(groups, pp_is_64, num_entries);
    }
    unsigned lanes() const override { return inner_->lanes(); }
    void run_batch(unsigned lane, const Batch &b, std::vector<Found> &out, BatchStats &stats) override
    {
        const int k = ++calls_;
        if (k == fail_at_)
            throw std::runtime_error("test backend: batch " + std::to_string(k) + " failed");
        if (k == stop_at_)
            *stop_ = true;
        {
            std::lock_guard<std::mutex> g(m_);
            seen_.at(lane).push_back({b.q[0].pp_lo, b.q[0].root_lo});
        }
        inner_->run_batch(lane, b, out, stats);
    }
    const char *name() const override { return "test"; }
    int calls() const { return calls_.load(); }
    using Q = std::pair<uint64_t, uint64_t>; /* (q^2, root), low words: a batch's first special-q */
    const std::vector<std::vector<Q>> &seen() const { return seen_; }

  private:
    std::unique_ptr<CollisionBackend> inner_;
    const int fail_at_, stop_at_;
    std::atomic<bool> *stop_;
    std::atomic<int> calls_{0};
    std::mutex m_;
    std::vector<std::vector<Q>> seen_;
};

/* the lanes (STANDALONE_PLAN.md, M7), on the C115 of check_host_backend_reuse with
   batches small enough that there are many: the host reference on three lanes finds
   lanes 1's hits in lanes 1's order (each batch is checked in the order made) with the
   same counts, batch i on lane i mod 3; a lane's failure reaches the caller once the
   lanes have stopped; a stop before the search, or during it, returns false */
void check_host_lanes()
{
    Mpz n;
    CHECK(n.set_str(std::string(kC157).substr(0, 114) + "1"));
    Coeff c;
    mpz_set_ui(c.high_coeff.get(), 756);
    SearchOptions o;
    o.stage1_norm = default_stage1_norm(n);
    o.qmax = 40000;
    o.aprog = 1;
    o.max_entries32 = o.max_entries64 = 200000; /* 24 batches */
    coeff_bounds(c, n, o.stage1_norm);
    std::unique_ptr<CollisionBackend> one = make_host_backend(1), three = make_host_backend(3);
    CHECK(one->lanes() == 1 && three->lanes() == 3 && make_host_backend(0)->lanes() == 1);
    CoeffResult r1, r3;
    CHECK(search_coefficient(n, c, *one, o, r1, nullptr));
    CHECK(search_coefficient(n, c, *three, o, r3, nullptr));
    CHECK(r1.batches >= 20 && !r1.records.empty());
    CHECK(r1.records == r3.records);
    CHECK(r1.batches == r3.batches && r1.qroots_done == r3.qroots_done && r1.qroots_total == r3.qroots_total &&
          r1.qroots_done == r1.qroots_total);
    CHECK(r1.found == r3.found && r1.found_peak == r3.found_peak && r1.admitted == r3.admitted &&
          r1.valid == r3.valid && r1.filtered == r3.filtered && r1.expand_failed == r3.expand_failed);
    CHECK(r1.engine.dedup == r3.engine.dedup && r1.engine.matched == r3.engine.matched);

    TestBackend order1(1, 0, 0, nullptr), order3(3, 0, 0, nullptr);
    CoeffResult ro1, ro3;
    CHECK(search_coefficient(n, c, order1, o, ro1, nullptr) && search_coefficient(n, c, order3, o, ro3, nullptr));
    const std::vector<TestBackend::Q> &made = order1.seen()[0];
    CHECK(made.size() == r1.batches && std::set<TestBackend::Q>(made.begin(), made.end()).size() == made.size());
    for (unsigned k = 0; k < 3; k++) {
        std::vector<TestBackend::Q> want;
        for (size_t i = k; i < made.size(); i += 3)
            want.push_back(made[i]);
        CHECK(order3.seen()[k] == want);
    }

    std::atomic<bool> stop{true};
    CoeffResult rs;
    CHECK(!search_coefficient(n, c, *three, o, rs, nullptr, &stop) && rs.batches == 0 && rs.records.empty());

    bool threw = false;
    {
        TestBackend failing(3, 4, 0, nullptr);
        CoeffResult rf;
        try {
            search_coefficient(n, c, failing, o, rf, nullptr);
        } catch (const std::runtime_error &e) {
            threw = std::string(e.what()) == "test backend: batch 4 failed";
        }
        CHECK(failing.calls() < (int)r1.batches);
    }
    CHECK(threw);

    stop = false;
    TestBackend stopping(3, 0, 3, &stop);
    CoeffResult rm;
    CHECK(!search_coefficient(n, c, stopping, o, rm, nullptr, &stop));
    CHECK(rm.batches < r1.batches && stopping.calls() < (int)r1.batches);
    printf("lanes: the host reference on 3 lanes equals 1 lane (%llu batches, %zu polynomials; batch i on lane "
           "i mod 3); a lane's failure and a stop come back\n",
           (unsigned long long)r1.batches, r1.records.size());

    /* A hard stop saves the last checked batch even before the next interval. */
    stop = false;
    SearchCheckpoint forced;
    forced.interval = r1.batches + 1;
    unsigned saves = 0;
    forced.save = [&](const SearchPosition &p, const CoeffResult &r) {
        ++saves;
        CHECK(p.batches == 5 && p.roots == r.qroots_done);
    };
    TestBackend stopping_between(1, 0, 5, &stop);
    CHECK(!search_coefficient(n, c, stopping_between, o, rm, nullptr, &stop, {}, &forced));
    CHECK(saves == 1 && rm.batches == 5);

    /* Stop at a split special-q so the next batch needs roots from the
       saved q. Resume on the same lanes, leaving its durable prefix alone. */
    stop = false;
    SearchCheckpoint resumed, writing;
    writing.interval = 1;
    writing.save = [&](const SearchPosition &p, const CoeffResult &r) {
        if (p.remaining && p.batches + 6 < r1.batches) {
            resumed.position = p;
            resumed.saved = r;
            stop = true;
        }
    };
    CoeffResult interrupted;
    CHECK(!search_coefficient(n, c, *three, o, interrupted, nullptr, &stop, {}, &writing));
    const auto saved = resumed.position;
    CHECK(saved.batches && saved.remaining && interrupted.batches == saved.batches);
    const auto rejects = [&](SearchCheckpoint invalid, const char *reason) {
        TestBackend refused(1, 0, 0, nullptr);
        CoeffResult unused;
        bool rejected = false;
        try {
            search_coefficient(n, c, refused, o, unused, nullptr, nullptr, {}, &invalid);
        } catch (const RunError &e) {
            const std::string message = e.what();
            rejected = message.find("stage1/in-progress.log") != std::string::npos &&
                       message.find(reason) != std::string::npos && message.find("move the file aside") != std::string::npos;
        }
        CHECK(rejected && refused.calls() == 0);
    };
    SearchCheckpoint wrong = resumed;
    ++wrong.saved.p_max;
    rejects(wrong, "progression ranges");
    wrong = resumed;
    ++wrong.saved.special_q_max;
    rejects(wrong, "special-q or progression ranges");
    wrong = resumed;
    ++wrong.position.total;
    rejects(wrong, "root count");

    TestBackend suffix(3, 0, 0, nullptr);
    CoeffResult after;
    CHECK(search_coefficient(n, c, suffix, o, after, nullptr, nullptr, {}, &resumed));
    CHECK(after.records == r1.records && after.batches == r1.batches && after.qroots_done == r1.qroots_done &&
          after.found == r1.found && after.valid == r1.valid);
    CHECK((uint64_t)suffix.calls() == after.batches - saved.batches);
    for (unsigned lane = 0; lane < 3; ++lane) {
        std::vector<TestBackend::Q> want;
        for (size_t i = saved.batches; i < made.size(); ++i)
            if (i % 3 == lane)
                want.push_back(made[i]);
        CHECK(suffix.seen()[lane] == want);
    }
    printf("checkpoint: batch %llu split special-q %llu; resumed exactly %d remaining batches on 3 lanes\n",
           (unsigned long long)saved.batches, (unsigned long long)saved.q, suffix.calls());
}

} // namespace

int main(int, char **argv)
{
    const std::string self = argv[0];
    const size_t slash = self.rfind('/');
    if (slash != std::string::npos)
        OUT = self.substr(0, slash);
    check_prime_sieve();
    check_roots();
    check_coefficient();
    check_progression_range_decouple();
    check_wide_arith();
    check_specialq_above_2_32();
    check_equal_prefix_transforms();
    for (uint32_t roots : {1u, 2u, 5u}) {
        check_short_wide_transform<1, true>(roots);
        check_short_wide_transform<2, true>(roots);
        check_short_wide_transform<3, true>(roots);
        check_short_wide_transform<1, false>(roots);
        check_short_wide_transform<2, false>(roots);
        check_short_wide_transform<3, false>(roots);
    }
    printf("short transform: 1-3 q groups, narrow and wide q, 1/2/5 roots a p, 1/2/5 offset planes, the quarter "
           "window, 4 tile sizes, and the one-plane and hoisted-start instances: every slot equal to the general "
           "transform and exact mod p^2\n");
    check_coprime_skip();
    check_quarter_offset_transforms();
    check_wide_transforms();
    check_ad_sequence();
    check_hitlog();
    check_partial_checkpoint();
    check_host_search();
    check_no_q_bound();
    check_q_slice();
    check_host_backend_reuse();
    check_host_lanes();
    return check_done("test_stage1");
}

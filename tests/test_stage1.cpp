// Stage 1's host code: msieve's prime sieve and root finder against brute force, the
// coefficient parameters against msieve's log for the C157 golden (a_d = 420), the a_d
// sequence against its definition, the hit log (commit, reopen, torn tails, corruption,
// out-of-order commits, the stop), and the host reference search on a small slice.
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "core/mpz.h"
#include "stage1/coeff.h"
#include "stage1/factory.h"
#include "stage1/ffroots.h"
#include "driver/framelog.h"
#include "stage1/hitlog.h"
#include "stage1/prime_sieve.h"
#include "stage1/search.h"

using namespace ps;
using namespace ps::s1;

namespace {

std::string OUT = ".";

/* the C157 test number of the stage 1 golden (fixtures/stage1/c157_420.json) */
const char *kC157 = "16440616842746901242867675833505614423682491708885387545220837373012272209339827706733883150"
                    "52923055029604368272393930492824942994791875344456870684687976039";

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
            seen_.at(lane).push_back({b.q[0].pp, b.q[0].root});
        }
        inner_->run_batch(lane, b, out, stats);
    }
    const char *name() const override { return "test"; }
    int calls() const { return calls_.load(); }
    using Q = std::pair<uint64_t, uint64_t>; /* (q, root) */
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
    check_ad_sequence();
    check_hitlog();
    check_host_search();
    check_host_backend_reuse();
    check_host_lanes();
    return check_done("test_stage1");
}

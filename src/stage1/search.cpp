#include "stage1/search.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "driver/rundir.h"
#include "stage1/arith.h"
#include "stage1/factory.h"

namespace ps { namespace s1 {

namespace {

const uint32_t kMaxSpecialQ = 0xffffffffu; /* MAX_SPECIAL_Q */
const uint32_t kMaxOther = 1u << 27;       /* MAX_OTHER */
#ifndef PS_STAGE1_P_SCALE
#define PS_STAGE1_P_SCALE kDefaultPScale
#endif
#ifndef PS_STAGE1_P_MAX_MULT
#define PS_STAGE1_P_MAX_MULT kDefaultPMaxMult
#endif

/* the wall clock (steady_clock runs fast under WSL2) */
double now_seconds()
{
    return wall_now();
}

[[noreturn]] void unusable_checkpoint(const char *reason)
{
    throw RunError(std::string("stage1/in-progress.log: ") + reason +
                   "; move the file aside to restart the coefficient");
}

/* ---- the exact host reference --------------------------------------------------- */

class HostBackend : public CollisionBackend {
  public:
    explicit HostBackend(unsigned lanes) : lanes_(lanes ? lanes : 1) {}

    void begin_coefficient(const std::vector<const PGroup *> &groups, bool pp_is_64, uint32_t num_entries) override
    {
        groups_ = groups;
        pp_is_64_ = pp_is_64;
        num_entries_ = num_entries;
        /* the 32-bit kernels read 32-bit roots */
        roots32_.assign(groups.size(), {});
        if (!pp_is_64)
            for (size_t i = 0; i < groups.size(); i++)
                roots32_[i].assign(groups[i]->start_roots.begin(), groups[i]->start_roots.end());
        /* the same per-p R^2 mod p^2 table the GPU backend builds, so the reference runs
           the transform exactly as the device does (trans.h's PS_TRANS_R2) */
        pp_r2_.assign(groups.size(), {});
        if (pp_is_64)
            for (size_t i = 0; i < groups.size(); i++) {
                const std::vector<uint32_t> &ps = groups[i]->p;
                pp_r2_[i].resize(ps.size());
                for (size_t k = 0; k < ps.size(); k++) {
                    const uint64_t pp = (uint64_t)ps[k] * ps[k];
                    pp_r2_[i][k] = montmul64_r(pp, montmul32_w((uint32_t)pp));
                }
            }
    }

    unsigned lanes() const override { return lanes_; }

    /* reads only the coefficient's state, so lanes need nothing of their own */
    void run_batch(unsigned, const Batch &b, std::vector<Found> &out, BatchStats &stats) override
    {
        const uint32_t root_bytes = batch_root_bytes(pp_is_64_, b.key_bits);
        const size_t total = (size_t)b.num_specialq * num_entries_ * b.num_aprog_vals;
        std::vector<uint32_t> p_arr(total, 0);
        std::vector<uint64_t> roots64(root_bytes == 8 ? total : 0, 0);
        std::vector<uint32_t> roots32(root_bytes == 4 ? total : 0, 0);

        /* one tile covering the batch: the values don't depend on the tiling (each is
           a canonical residue); the wide kernels only for a batch with high words, as
           on the GPU */
        if (b.q_hi)
            transform<true>(b, root_bytes, p_arr, roots64, roots32);
        else
            transform<false>(b, root_bytes, p_arr, roots64, roots32);

        /* the engine's semantics: entries with equal nonzero keys (as the engine reads
           them: 32-bit roots zero-extended) */
        std::vector<std::pair<uint64_t, uint32_t>> kv;
        kv.reserve(total / 4);
        for (size_t i = 0; i < total; i++) {
            const uint64_t k = root_bytes == 4 ? (uint64_t)roots32[i] : roots64[i];
            if (k)
                kv.emplace_back(k, p_arr[i]);
        }
        std::sort(kv.begin(), kv.end());
        const uint32_t mask = (1u << b.shift) - 1u;
        for (size_t lo = 0; lo < kv.size();) {
            size_t hi = lo + 1;
            while (hi < kv.size() && kv[hi].first == kv[lo].first)
                hi++;
            if (hi - lo >= 2) {
                stats.dedup++;
                stats.matched += hi - lo;
                const uint64_t k = kv[lo].first;
                const int64_t root = key_root(k, root_bytes);
                for (size_t i = lo; i + 1 < hi; i++) {
                    for (size_t j = i + 1; j < hi; j++) {
                        const uint32_t v1 = kv[i].second, v2 = kv[j].second;
                        const uint32_t q1 = v1 >> b.shift, q2 = v2 >> b.shift;
                        const uint32_t p1 = v1 & mask, p2 = v2 & mask;
                        if (q1 == q2 && std::gcd(p1, p2) == 1u) {
                            out.push_back(Found{p1, p2, b.q[q1].p, b.q[q1].root_lo,
                                                b.q_hi ? b.q_hi[q1].root_hi : 0, root});
                        }
                    }
                }
            }
            lo = hi;
        }
    }

    const char *name() const override { return "host"; }

  private:
    template <bool kWide>
    void transform(const Batch &b, uint32_t root_bytes, std::vector<uint32_t> &p_arr, std::vector<uint64_t> &roots64,
                   std::vector<uint32_t> &roots32) const
    {
        uint32_t base = 0;
        for (size_t gi = 0; gi < groups_.size(); gi++) {
            const PGroup *g = groups_[gi];
            const uint32_t num_p = (uint32_t)g->p.size();
            for (uint32_t x = 0; x < num_p; x++) {
                if (pp_is_64_) {
                    /* coprime_from = num_p on purpose: the reference always takes the gcd
                       path, so gate-stage1's GPU-against-reference steps compare the
                       device's skipped gcds with gcds actually computed */
                    trans_pp64_r64<true, kWide>(x, 0, g->p.data(), num_p, PpInfo{pp_r2_[gi].data(), num_p},
                                                g->start_roots.data(), g->num_roots,
                                                p_arr.data() + base, (int64_t *)roots64.data() + base, b.q, b.q_hi,
                                                b.num_specialq, b.num_specialq, num_entries_, b.shift,
                                                b.num_aprog_vals, b.quarter_offset);
                } else if (root_bytes == 8) {
                    trans_pp32_r64<true, kWide>(x, 0, g->p.data(), num_p, roots32_[gi].data(), g->num_roots,
                                                p_arr.data() + base, roots64.data() + base, b.q, b.q_hi,
                                                b.num_specialq, b.num_specialq, num_entries_, b.shift,
                                                b.num_aprog_vals, b.quarter_offset);
                } else {
                    trans_pp32_r32<true, kWide>(x, 0, g->p.data(), num_p, roots32_[gi].data(), g->num_roots,
                                                p_arr.data() + base, roots32.data() + base, b.q, b.q_hi,
                                                b.num_specialq, b.num_specialq, num_entries_, b.shift,
                                                b.num_aprog_vals, b.quarter_offset);
                }
            }
            base += num_p * g->num_roots;
        }
    }

    const unsigned lanes_;
    std::vector<const PGroup *> groups_;
    std::vector<std::vector<uint32_t>> roots32_; /* per group, this coefficient's */
    std::vector<std::vector<uint64_t>> pp_r2_;   /* per group, R^2 mod p^2 for each p */
    bool pp_is_64_ = false;
    uint32_t num_entries_ = 0;
};

/* ---- the lanes ------------------------------------------------------------------ */

/* one batch: its special-q (a copy, since the queue moves on), what the backend found */
struct Job {
    std::vector<SpecialQ> q;
    std::vector<SpecialQHi> q_hi; /* empty unless the batch has high words */
    Batch b;
    uint64_t last_q = 0, remaining_roots = 0; /* producer's cursor after this batch */
    std::vector<Found> found;
    BatchStats stats;
    std::exception_ptr error;
    bool done = false;
};

/* a thread per lane, each taking the oldest batch not yet started. The destructor lets
   the batches running finish (a GPU batch can't be abandoned midway), drops the rest
   and joins. */
class Lanes {
  public:
    Lanes(CollisionBackend &backend, unsigned lanes) : backend_(backend), todo_(lanes)
    {
        try {
            for (unsigned k = 0; k < lanes; k++)
                threads_.emplace_back([this, k] { work(k); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Lanes() { stop(); }
    Lanes(const Lanes &) = delete;
    Lanes &operator=(const Lanes &) = delete;

    /* lane's next batch: each lane runs its own in the order given */
    void submit(unsigned lane, Job *j)
    {
        {
            std::lock_guard<std::mutex> g(m_);
            todo_[lane].push_back(j);
        }
        work_cv_.notify_all();
    }
    void wait(Job *j)
    {
        std::unique_lock<std::mutex> g(m_);
        done_cv_.wait(g, [&] { return j->done; });
    }

  private:
    void work(unsigned lane)
    {
        for (;;) {
            Job *j;
            {
                std::unique_lock<std::mutex> g(m_);
                std::deque<Job *> &todo = todo_[lane];
                work_cv_.wait(g, [&] { return quit_ || !todo.empty(); });
                if (quit_)
                    return;
                j = todo.front();
                todo.pop_front();
            }
            try {
                backend_.run_batch(lane, j->b, j->found, j->stats);
            } catch (...) {
                j->error = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> g(m_);
                j->done = true;
            }
            done_cv_.notify_all();
        }
    }
    void stop()
    {
        {
            std::lock_guard<std::mutex> g(m_);
            quit_ = true;
            for (std::deque<Job *> &todo : todo_)
                todo.clear();
        }
        work_cv_.notify_all();
        for (std::thread &t : threads_)
            t.join();
        threads_.clear();
    }

    CollisionBackend &backend_;
    std::mutex m_;
    std::condition_variable work_cv_, done_cv_;
    std::vector<std::deque<Job *>> todo_; /* per lane */
    bool quit_ = false;
    std::vector<std::thread> threads_;
};

} // namespace

std::unique_ptr<CollisionBackend> make_host_backend(unsigned lanes)
{
    return std::make_unique<HostBackend>(lanes);
}

double compiled_p_scale()
{
    return (double)PS_STAGE1_P_SCALE;
}

uint32_t compiled_p_max_mult()
{
    return (uint32_t)PS_STAGE1_P_MAX_MULT;
}

uint32_t audit_batch_limit(uint32_t pmax, uint32_t aprog, uint32_t limit32, uint32_t limit64)
{
    if (pmax >= 65536)
        return limit64 / aprog;
    const uint64_t maxroot = (uint64_t)pmax * pmax * ((aprog + 1) / 2) * (aprog > 1 ? 2 : 1);
    const uint32_t capacity = maxroot > ((uint64_t)1 << 32) ? limit64 : limit32;
    return capacity / aprog;
}

CoeffRanges coefficient_ranges(const Coeff &c, const SearchOptions &o)
{
    const double p_scale = o.p_scale == 0.0 ? (double)PS_STAGE1_P_SCALE : o.p_scale;
    const uint32_t p_max_mult = o.p_max_mult == 0 ? (uint32_t)PS_STAGE1_P_MAX_MULT : o.p_max_mult;
    if (!(p_scale > 1.0) || !std::isfinite(p_scale))
        throw std::invalid_argument("stage 1: p_scale must be finite and greater than 1");
    if (p_max_mult == 0)
        throw std::invalid_argument("stage 1: p_max_mult must be at least 1");

    /* sieve_lattice_gpu_core: P = p1 p2 q with p1, p2 from a fixed candidate set and the
       special-q q arbitrary but coprime; the correction to m0 is below max(p1, p2)^2.
       msieve's MIN and MAX compare in double and convert back. */
    CoeffRanges r;
    const double target = c.coeff_max / c.m0;
    double t = sqrt(c.p_size_max);
    uint32_t p_max = to_u32((double)kMaxOther < t ? (double)kMaxOther : t);
    t = sqrt(0.5 / target);
    p_max = to_u32((double)p_max < t ? (double)p_max : t);
    t = c.p_size_max / p_max / p_max;
    /* msieve's MIN(MAX_SPECIAL_Q, t); and the formula's bound t itself, which a window
       above 2^32 - 1 may reach (this project's) */
    const double q_clamp = (double)kMaxSpecialQ;
    r.special_q_max = (uint64_t)(int64_t)(q_clamp < t ? q_clamp : t);
    if (r.special_q_max < 1)
        r.special_q_max = 1;
    r.q_formula = !(t < 0x1p63) ? (uint64_t)1 << 63 : t < 1 ? 1 : (uint64_t)t;
    /* Guard the multiplication against uint32_t wrap (kMaxOther = 2^27, so base * 64
       could otherwise overflow) and keep bit 31 clear for unused_bits / p_out packing. */
    const uint64_t scaled = (uint64_t)p_max * p_max_mult;
    p_max = scaled > kMaxPMax ? kMaxPMax : (uint32_t)scaled;
    t = (double)p_max / p_scale;
    r.p_min = to_u32(1 < t ? t : 1);
    r.p_max = p_max;
    /* msieve's randomization of the special-q range needs more than 51 pieces of at most
       50, so never happens; then the audit window */
    r.q_lo = 1 > o.qmin ? 1 : o.qmin;
    const uint64_t q_top = !o.q_bound ? o.qmax : o.qmax > kMaxSpecialQ ? r.q_formula : r.special_q_max;
    r.q_hi = q_top < o.qmax ? q_top : o.qmax;
    return r;
}

QSlice q_slice(const CoeffRanges &r, uint32_t slice, uint32_t slices)
{
    QSlice s;
    /* q_lo > q_hi is the coefficient whose special-q range the window misses; it has no
       slices at all, and every one of them is empty rather than the whole width */
    if (slices == 0 || slice >= slices || r.q_lo > r.q_hi)
        return s;
    /* 128-bit: q_hi reaches 2^62 (kStage1QLimit), so width * slice overflows 64 bits for
       any slices > 1 at the top of the range */
    const unsigned __int128 width = (unsigned __int128)(r.q_hi - r.q_lo) + 1;
    const uint64_t lo = r.q_lo + (uint64_t)(width * slice / slices);
    const uint64_t end = r.q_lo + (uint64_t)(width * (slice + 1) / slices);
    if (lo >= end)
        return s; /* fewer q in the window than slices: this one got none */
    s.q_lo = lo;
    s.q_hi = end - 1;
    s.empty = false;
    return s;
}

bool search_coefficient(const Mpz &n, Coeff &c, CollisionBackend &backend, const SearchOptions &o,
                        CoeffResult &out, FILE *logfile, const std::atomic<bool> *stop,
                        const std::function<void(uint64_t, uint64_t, double)> &progress,
                        SearchCheckpoint *checkpoint)
{
    const double start = now_seconds();
    const SearchPosition resumed = checkpoint ? checkpoint->position : SearchPosition();
    out = checkpoint ? std::move(checkpoint->saved) : CoeffResult();
    const unsigned degree = c.degree;

    const CoeffRanges r = coefficient_ranges(c, o);
    const uint32_t max_aprog_vals = kMaxAutoAprogVals;
    const uint64_t special_q_max = r.special_q_max;
    const uint32_t p_min = r.p_min, p_max = r.p_max;
    const uint64_t special_q_min2 = r.q_lo, special_q_max2 = r.q_hi;
    bool quarter_needs_64 = false;
    if (o.quarter_offset) {
        if (o.aprog != 1)
            throw std::runtime_error("stage 1: the quarter-offset window requires one offset");
        const uint64_t pp = (uint64_t)p_max * p_max;
        const uint64_t positive_end = pp - pp / 4;
        /* The positive side is longer. Its exclusive end also bounds the
           magnitude of every negative offset for each p <= p_max. */
        if (positive_end > (1ull << 63))
            throw std::runtime_error("stage 1: the quarter-offset window exceeds signed 64-bit keys");
        quarter_needs_64 = positive_end > (1ull << 31);
    }
    if (resumed.batches && (out.special_q_min != special_q_min2 || out.special_q_max != special_q_max2 ||
                           out.p_min != p_min || out.p_max != p_max))
        unusable_checkpoint("the saved special-q or progression ranges differ from the current coefficient");
    out.special_q_min = special_q_min2;
    out.special_q_max = special_q_max2;
    out.p_min = p_min;
    out.p_max = p_max;
    if (special_q_min2 > special_q_max2) {
        if (resumed.batches)
            unusable_checkpoint("the special-q range is empty");
        if (logfile)
            fprintf(logfile,
                    "coeff %s: the q window misses this coefficient's special-q range (1 - %llu, or to the "
                    "formula's %llu with --qmax above 2^32 - 1)\n",
                    c.high_coeff.str().c_str(), (unsigned long long)special_q_max, (unsigned long long)r.q_formula);
        out.skipped = true;
        out.seconds = now_seconds() - start;
        return true;
    }

    /* the factories: special-q from small factors (fb_only), progressions p from p_i in
       [100, 5000] and large primes */
    AprogFactory q_fb, p_fb;
    /* msieve's: the factor base stops at min(special_q_max, 200000). Without the bound a
       window past a special_q_max below 200000 needs the factors up to its own top */
    const uint64_t q_fb_top = o.q_bound ? special_q_max : std::max(special_q_max, special_q_max2);
    const uint32_t special_q_fb_max = q_fb_top < 200000 ? (uint32_t)q_fb_top : 200000;
    q_fb.init(c, 2, special_q_fb_max, 1, degree, true);
    const auto count_roots = [&] {
        return q_fb.count(special_q_min2, special_q_max2, degree, kMaxRoots) + (special_q_min2 == 1);
    };
    if (resumed.batches && resumed.total != count_roots())
        unusable_checkpoint("the saved special-q root count differs from the current coefficient");
    p_fb.init(c, 100, 5000, 1, degree, false);
    if (logfile) {
        fprintf(logfile, "coeff %s norm %.2e specialq %llu - %llu other %u - %u\n", c.high_coeff.str().c_str(),
                c.norm_max_effective, (unsigned long long)special_q_min2, (unsigned long long)special_q_max2, p_min,
                p_max);
        fflush(logfile);
    }

    /* sieve_specialq: every progression, grouped by its number of roots */
    const bool pp_is_64 = p_max >= 65536;
    PGroup groups[3];
    groups[0].num_roots = 1;
    groups[1].num_roots = 5;
    groups[2].num_roots = 25;
    p_fb.reset(p_min, p_max, 1, groups[2].num_roots);
    /* Where each group's large-prime suffix starts, for the pp64 transforms' gcd skip
       (trans.h's PpInfo). Counted as the group is filled: a p from the small-factor
       enumeration extends the composite prefix, and `mixed` records a group that got a
       composite after a large prime, which would make the suffix unsound. The factory
       drains kAlgoEnum before kAlgoPrime so that should never happen, and it was checked
       on nine groups across three windows on 2026-12-26, but a future change to the
       factory's order would otherwise turn into wrong polynomials rather than a failure.
       What the guard covers is exactly interleaving, and no more. It reads the same
       on_prime_algo() signal whose correctness is the assumption, so it cannot catch that
       signal being wrong: were kAlgoEnum ever cleared one p early, the last composite
       would be counted a prime, composites[] would stop one short, and the suffix would
       begin on a composite with `mixed` still false. Since on_prime_algo() is monotone in
       today's factory the guard is also dead code today. Catching a misclassification
       needs an independent check -- that no p at or past the boundary has a factor in
       [100, 5000] -- which is a trial division over the suffix and is not done here. */
    uint32_t composites[3] = {0, 0, 0};
    bool mixed[3] = {false, false, false}, saw_prime[3] = {false, false, false};
    while (p_fb.next(c, [&](uint64_t p, uint32_t num_roots, const u128 *roots) {
        /* p < 2^32 here (p_max is 32-bit), so its roots mod p^2 fit 64 bits */
        for (size_t gi = 0; gi < 3; gi++) {
            PGroup &g = groups[gi];
            if (g.num_roots != num_roots)
                continue;
            if (p_fb.on_prime_algo())
                saw_prime[gi] = true;
            else if (saw_prime[gi])
                mixed[gi] = true;
            else
                composites[gi]++;
            g.p.push_back((uint32_t)p);
            for (uint32_t k = 0; k < num_roots; k++)
                g.start_roots.push_back((uint64_t)roots[k]);
            return;
        }
    }) != kSearchDone) {
    }
    /* A large prime p is coprime to every special-q exactly when it cannot divide one:
       every prime factor of a q is at most special_q_fb_max, and every p of the group is
       at least p_min, so p_min above that ceiling settles it for the whole suffix. Below
       it -- small jobs, 18 of the 397 windows in this tree's logs -- the skip is off.
       What bounds a q's prime factors by special_q_fb_max is q_fb being fb_only, so that
       premise is read from the factory rather than assumed: were large-prime special-q
       ever enabled, a q could itself be a prime above the ceiling and equal to one of the
       suffix's p, and the skip would go from an optimization to a wrong answer. Reading
       it here means that change turns the skip off instead. */
    const bool q_factors_below_p = q_fb.fb_only() && (uint64_t)p_min > special_q_fb_max;
    for (size_t gi = 0; gi < 3; gi++) {
        PGroup &g = groups[gi];
        const bool proven = PS_TRANS_COPRIME && !mixed[gi] && q_factors_below_p;
        g.coprime_from = proven ? composites[gi] : (uint32_t)g.p.size();
    }
    std::vector<const PGroup *> active;
    uint32_t num_entries = 0;
    for (PGroup &g : groups) {
        const uint32_t num_p = (uint32_t)g.p.size();
        if ((uint64_t)num_p * g.num_roots < 50)
            continue;
        /* root-major, as the kernels read them */
        std::vector<uint64_t> soa(g.start_roots.size());
        for (uint32_t k = 0; k < num_p; k++)
            for (uint32_t m = 0; m < g.num_roots; m++)
                soa[(size_t)m * num_p + k] = g.start_roots[(size_t)k * g.num_roots + m];
        g.start_roots.swap(soa);
        active.push_back(&g);
        num_entries += num_p * g.num_roots;
    }
    if (active.empty()) {
        if (resumed.batches)
            unusable_checkpoint("the coefficient has no active progressions");
        out.empty_p = true;
        out.seconds = now_seconds() - start;
        return true;
    }

    uint32_t unused_bits = 1;
    while (!(p_max & (1u << (31 - unused_bits))))
        unused_bits++;
    const uint32_t max_batch_specialq32 = (uint32_t)(o.max_entries32 / num_entries);
    const uint32_t max_batch_specialq64 = (uint32_t)(o.max_entries64 / num_entries);

    std::vector<SpecialQ> q_array;
    /* q^2 and the roots mod q^2 as low and high words. The high words are 0 below 2^32
       (q^2 < 2^64, and the root is below q^2), so they are kept, in step with q_array,
       only when the window passes 2^32 - 1 */
    const bool keep_hi = special_q_max2 > kMaxSpecialQ;
    std::vector<SpecialQHi> q_hi_array;
    uint64_t last_q = resumed.q;
    auto store_specialq = [&](uint64_t q, uint32_t num_roots, const u128 *roots) {
        last_q = q;
        const u128 q2 = (u128)q * q;
        for (uint32_t i = 0; i < num_roots; i++) {
            q_array.push_back(SpecialQ{q, (uint64_t)q2, (uint64_t)roots[i]});
            if (keep_hi)
                q_hi_array.push_back(SpecialQHi{(uint64_t)(q2 >> 64), (uint64_t)(roots[i] >> 64)});
        }
    };
    if (resumed.batches) {
        if (!resumed.roots || resumed.roots > resumed.total || resumed.batches > resumed.roots ||
            resumed.q < special_q_min2 || resumed.q > special_q_max2 ||
            resumed.remaining > resumed.total - resumed.roots)
            unusable_checkpoint("invalid saved batch position");
        out.batches = resumed.batches;
        out.qroots_done = resumed.roots;
        out.qroots_total = resumed.total;
        /* count_roots reset the factory to this window. */
        if (resumed.q == 1) {
            if (resumed.remaining)
                unusable_checkpoint("extra roots for special-q 1");
        } else {
            RootCallback suffix;
            if (resumed.remaining) {
                suffix = [&](uint64_t q, uint32_t nroots, const u128 *roots) {
                    if (resumed.remaining >= nroots)
                        unusable_checkpoint("invalid special-q root suffix");
                    const auto nleft = (uint32_t)resumed.remaining;
                    store_specialq(q, nleft, roots + nroots - nleft);
                };
            }
            if (!q_fb.restore_after(c, resumed.q, suffix))
                unusable_checkpoint("invalid saved smooth special-q");
        }
    } else {
        if (special_q_min2 == 1) {
            const u128 trivial = 0;
            store_specialq(1, 1, &trivial);
        }
        out.qroots_total = count_roots();
    }
    backend.begin_coefficient(active, pp_is_64, num_entries);
    if (resumed.batches && checkpoint->on_resume)
        checkpoint->on_resume();
    const double roots_start = progress ? now_seconds() : 0.0;
    double last_progress = roots_start;
    if (progress)
        progress(out.qroots_done, out.qroots_total, 0.0);

    /* the next batch, made from the queue's front (false when the queue is done) */
    bool all_q_done = resumed.batches && resumed.roots == resumed.total;
    auto make_batch = [&](Job &j) -> bool {
        for (;;) {
            if (all_q_done && q_array.empty())
                return false;
            uint32_t max_batch_size = pp_is_64 ? max_batch_specialq64 : max_batch_specialq32;
            if (max_batch_size > (1u << unused_bits))
                max_batch_size = 1u << unused_bits;
            if (o.aprog) {
                const uint32_t lim = quarter_needs_64 ? max_batch_specialq64 :
                    audit_batch_limit(p_max, o.aprog, max_batch_specialq32, max_batch_specialq64);
                if (max_batch_size > lim)
                    max_batch_size = lim;
            }
            if (max_batch_size == 0)
                throw std::runtime_error("stage 1: no special-q fits a batch (max_batch_size == 0)");

            while (!all_q_done && q_array.size() < max_batch_size) {
                if (q_fb.next(c, store_specialq) == kSearchDone)
                    all_q_done = true;
            }
            if (q_array.empty())
                continue;
            const uint32_t batch_size = (uint32_t)std::min<size_t>(max_batch_size, q_array.size());

            uint32_t num_aprog_vals = 1, key_bits;
            if (o.aprog) {
                num_aprog_vals = o.aprog;
            } else if (batch_size < max_batch_size / 3) {
                /* too few special-q to fill the card: each (p, q) pair contributes several
                   offsets, centred on 0 */
                num_aprog_vals = max_batch_size / batch_size;
                if (num_aprog_vals > max_aprog_vals)
                    num_aprog_vals = max_aprog_vals;
                key_bits = to_u32(1 + ceil(log((double)p_max * p_max * ((num_aprog_vals + 1) / 2)) / M_LN2));
                /* 64-bit keys: respect the 64-bit limit */
                if (key_bits > 32)
                    num_aprog_vals = std::min(max_batch_size, max_batch_specialq64) / batch_size;
            }
            if (num_aprog_vals == 0)
                throw std::runtime_error("stage 1: a batch would get no offsets (num_aprog_vals == 0)");
            key_bits = to_u32(ceil(log((double)p_max * p_max * ((num_aprog_vals + 1) / 2)) / M_LN2));
            if (num_aprog_vals > 1)
                key_bits++;
            if (quarter_needs_64 && !pp_is_64)
                key_bits = std::max(key_bits, 33u);
            if (key_bits < kMinKeyBits)
                throw std::runtime_error("stage 1: the collision engine needs at least 20 key bits; this "
                                         "input is too small");

            /* the high words go with the batch only when it has a q of 2^32 or more */
            const bool wide = keep_hi && std::any_of(q_array.begin(), q_array.begin() + batch_size,
                                                     [](const SpecialQ &e) { return e.p >> 32; });
            j.q.assign(q_array.begin(), q_array.begin() + batch_size);
            q_array.erase(q_array.begin(), q_array.begin() + batch_size);
            if (wide)
                j.q_hi.assign(q_hi_array.begin(), q_hi_array.begin() + batch_size);
            else
                j.q_hi.clear();
            if (keep_hi)
                q_hi_array.erase(q_hi_array.begin(), q_hi_array.begin() + batch_size);
            j.last_q = last_q;
            j.remaining_roots = q_array.size();
            Batch &b = j.b;
            b = Batch();
            b.q = j.q.data();
            b.q_hi = wide ? j.q_hi.data() : nullptr;
            b.num_specialq = batch_size;
            uint64_t curr = 0;
            for (uint32_t i = 0; i < batch_size; i++) {
                if (j.q[i].p != curr) {
                    b.num_q++;
                    curr = j.q[i].p;
                }
            }
            b.shift = 32 - unused_bits;
            b.key_bits = key_bits;
            b.num_aprog_vals = num_aprog_vals;
            b.quarter_offset = o.quarter_offset;
            j.found.clear();
            j.stats = BatchStats();
            j.error = nullptr;
            j.done = false;
            return true;
        }
    };

    SearchPosition checked = resumed;
    uint64_t saved_batch = resumed.batches;
    const bool save_batches = checkpoint && checkpoint->interval && checkpoint->save;
    auto save_checked = [&] {
        if (save_batches && checked.batches > saved_batch) {
            checkpoint->save(checked, out);
            saved_batch = checked.batches;
        }
    };

    /* a batch the backend has run: its counts, then check_found_array */
    auto check_batch = [&](const Job &j) {
        const BatchStats &bs = j.stats;
        const std::vector<Found> &found = j.found;
        out.batches++;
        out.max_aprog_vals = std::max(out.max_aprog_vals, j.b.num_aprog_vals);
        if (j.b.num_aprog_vals > 1)
            out.multi_plane_batches++;
        out.engine.candidates += bs.candidates;
        out.engine.dedup += bs.dedup;
        out.engine.matched += bs.matched;
        out.engine.bucket_max = std::max(out.engine.bucket_max, bs.bucket_max);
        out.engine.bucket_grows += bs.bucket_grows;
        out.engine.candidate_grows += bs.candidate_grows;
        out.engine.filter_fallbacks += bs.filter_fallbacks;
        out.engine.found_grows += bs.found_grows;
        out.engine.hash_caps += bs.hash_caps;
        out.engine.hash_cuts += bs.hash_cuts;
        /* the largest record any batch had, and the geometry that record chose: a max, not
           a sum, since it is a size and the cap applies to the biggest one */
        if (bs.filter_record_size > out.engine.filter_record_size) {
            out.engine.filter_record_size = bs.filter_record_size;
            out.engine.filter_slice_bits = bs.filter_slice_bits;
            out.engine.filter_chunk_records = bs.filter_chunk_records;
        }
        out.engine.engine_ms += bs.engine_ms;
        out.found += found.size();
        out.found_peak = std::max<uint64_t>(out.found_peak, found.size());

        for (const Found &f : found) {
            /* (p1, p2) in a fixed order: the GPU's pair order is a race, and the product
               below rounds differently in the other order */
            const uint32_t p1 = std::min(f.p1, f.p2), p2 = std::max(f.p1, f.p2);
            const double dp = (double)f.q * p1 * p2;
            /* the root, 128 bits; as a double, one rounding: msieve's (double)qroot below
               2^32, where the high word is 0 */
            const u128 qroot = (u128)f.qroot_hi << 64 | f.qroot;
            /* gcc fused this (stage1_sieve_gpu.o, check_found_array) */
            const double coeff = c.m0 * fabs(fma((double)f.offset * f.q, (double)f.q, (double)qroot)) / (dp * dp);
            if (!(coeff <= c.coeff_max))
                continue;
            out.admitted++;
            Mpz P, m;
            if (!handle_collision(c, (uint64_t)p1 * p2, f.q, qroot, f.offset, P, m)) {
                Mpz g;
                mpz_set_ui(P.get(), (uint64_t)p1 * p2);
                mpz_gcd_ui(g.get(), P.get(), f.q);
                if (mpz_cmp_ui(g.get(), 1))
                    out.not_coprime++;
                else
                    out.crap++;
                continue;
            }
            out.valid++;
            StagePoly poly;
            const int status = pol_expand(poly, n, c.high_coeff, P, m, o.stage1_norm);
            if (status == 2)
                out.records.push_back(record_text(poly));
            else if (status == 1)
                out.filtered++;
            else
                out.expand_failed++;
        }
        out.qroots_done += j.b.num_specialq;
        if (save_batches) {
            checked = {out.batches, out.qroots_done, out.qroots_total, j.last_q, j.remaining_roots};
            if (out.batches % checkpoint->interval == 0 && out.qroots_done < out.qroots_total)
                save_checked();
        }
        if (progress) {
            const double now = now_seconds();
            if (now - last_progress >= 0.5 || out.qroots_done == out.qroots_total) {
                progress(out.qroots_done, out.qroots_total, now - roots_start);
                last_progress = now;
            }
        }
    };
    /* the stop is checked before each batch is made, but not once the queue is done:
       a coefficient whose last batch is made is finished */
    auto stopped = [&] {
        return !(all_q_done && q_array.empty()) && stop && stop->load(std::memory_order_relaxed);
    };

    const unsigned lanes = backend.lanes();
    if (lanes <= 1) {
        Job j;
        for (;;) {
            if (stopped()) {
                save_checked();
                out.seconds = now_seconds() - start;
                return false;
            }
            if (!make_batch(j))
                break;
            backend.run_batch(0, j.b, j.found, j.stats);
            check_batch(j);
        }
    } else {
        /* up to two batches per lane made ahead, so a lane that finishes finds the next
           one ready; checked in the order made. Batch i runs on lane i mod lanes, so
           each lane's sequence of batches, and with it every capacity it grows and each
           replay counted, is the same from run to run. pending outlives the lanes, which
           may still be running some of its batches when they stop. */
        std::deque<std::unique_ptr<Job>> pending, spare;
        Lanes run(backend, lanes);
        bool more = true;
        uint64_t made = resumed.batches;
        for (;;) {
            while (more && pending.size() < 2 * (size_t)lanes) {
                if (stopped()) {
                    save_checked();
                    out.seconds = now_seconds() - start;
                    return false;
                }
                std::unique_ptr<Job> j;
                if (!spare.empty()) {
                    j = std::move(spare.front());
                    spare.pop_front();
                } else {
                    j = std::make_unique<Job>();
                }
                if (!make_batch(*j)) {
                    more = false;
                    break;
                }
                /* queued before it can run: pending owns it while a lane has it */
                pending.push_back(std::move(j));
                run.submit((unsigned)(made++ % lanes), pending.back().get());
            }
            if (pending.empty())
                break;
            Job &front = *pending.front();
            run.wait(&front);
            if (front.error)
                std::rethrow_exception(front.error);
            check_batch(front);
            spare.push_back(std::move(pending.front()));
            pending.pop_front();
        }
    }
    if (out.qroots_done != out.qroots_total) {
        if (resumed.batches)
            unusable_checkpoint("the saved position did not lead to the expected final special-q count");
        throw RunError("stage 1: special-q root count differs from the search total");
    }
    out.seconds = now_seconds() - start;
    return true;
}

}} // namespace ps::s1

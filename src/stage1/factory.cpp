#include "stage1/factory.h"

#include <cstdlib>

#include "core/diagnostic.h"
#include "stage1/arith.h"
#include "stage1/ffroots.h"

namespace ps { namespace s1 {

namespace {

const uint32_t kPrimeLimit = 0xfffff000u; /* P_PRIME_LIMIT */

/* r, a d-th root of n mod old_power, lifted to a root mod old_power * p (Hensel) */
uint32_t lift_root_32(uint32_t n, uint32_t r, uint32_t old_power, uint32_t p, uint32_t d)
{
    const uint32_t p2 = old_power * p;
    const uint64_t rsave = r;
    const uint32_t q = modsub(n % p2, expo(r, d, p2), p2) / old_power;
    r = modmul(d, expo(r % p, d - 1, p), p);
    r = modmul(q, modinv(r, p), p);
    return (uint32_t)(rsave + (uint64_t)old_power * r);
}

} // namespace

uint32_t prime_roots(const Coeff &c, uint32_t p, uint32_t *roots)
{
    const uint32_t n_mod_p = (uint32_t)mpz_fdiv_ui(c.trans_N.get(), p);
    if (n_mod_p == 0)
        return 0;
    uint32_t coef[kFFMaxDegree + 1] = {0};
    coef[0] = n_mod_p;
    coef[c.degree] = p - 1;
    return roots_mod_p(roots, coef, (int)c.degree, p);
}

AprogFactory::AprogFactory()
{
    aprogs_.reserve(500);
}

void AprogFactory::add_aprog(const Coeff &c, uint32_t p, uint32_t fb_roots_min, uint32_t fb_roots_max)
{
    uint32_t roots[kFFMaxDegree];
    const uint32_t num_roots = prime_roots(c, p, roots);
    if (num_roots == 0 || num_roots < fb_roots_min || num_roots > fb_roots_max)
        return;
    if (aprogs_.size() <= num_aprogs_)
        aprogs_.resize(num_aprogs_ + 1);
    Aprog &a = aprogs_[num_aprogs_++];
    a.p = p;
    a.num_roots = num_roots;

    uint32_t power = p, i;
    const uint32_t power_limit = 0xffffffffu / p;
    for (i = 1; i < kMaxPowers && power < power_limit; i++)
        power *= p;
    a.max_power = i;
    a.powers[0].power = p;
    for (i = 0; i < num_roots; i++)
        a.powers[0].roots[i] = roots[i];

    /* the roots modulo p^2, p^3, ... below 2^32 */
    power = p;
    for (i = 1; i < a.max_power; i++) {
        power *= p;
        a.powers[i].power = power;
        const uint32_t nmodp = (uint32_t)mpz_tdiv_ui(c.trans_N.get(), power);
        for (uint32_t j = 0; j < num_roots; j++)
            a.powers[i].roots[j] = lift_root_32(nmodp, a.powers[i - 1].roots[j], a.powers[i - 1].power, p, degree_);
    }
}

void AprogFactory::init(const Coeff &c, uint32_t factor_min, uint32_t factor_max, uint32_t fb_roots_min,
                        uint32_t fb_roots_max, bool fb_only)
{
    degree_ = c.degree;
    fb_only_ = fb_only;
    if (factor_max > 1000000)
        factor_max = 1000000;
    if (factor_max <= factor_min)
        return;
    num_aprogs_ = 0;
    PrimeSieve sieve(factor_min, factor_max);
    for (;;) {
        const uint32_t p = sieve.next();
        if (p > factor_max)
            break;
        add_aprog(c, p, fb_roots_min, fb_roots_max);
    }
}

void AprogFactory::reset(uint64_t p_min, uint64_t p_max, uint32_t num_roots_min, uint32_t num_roots_max)
{
    if (num_roots_max > kMaxRoots) {
        diagnostic("stage 1: num_roots_max exceeds %u\n", kMaxRoots);
        abort();
    }
    p_min_ = p_min;
    p_max_ = p_max;
    num_roots_min_ = num_roots_min;
    num_roots_max_ = num_roots_max;
    avail_algos_ = 0;
    if (num_roots_max == 0)
        return;

    if (num_aprogs_ > 0) {
        avail_algos_ |= kAlgoEnum;
        p_enum_.curr_factor[0] = 0;
        p_enum_.num_factors = 0;
        p_enum_.curr_power[0] = 0;
        p_enum_.curr_prod[0] = 1;
        p_enum_.curr_num_roots[0] = 1;
        for (size_t i = 0; i < num_aprogs_; i++)
            aprogs_[i].cofactor_max = p_max / aprogs_[i].p;
    }

    /* large prime p above the list's, if allowed */
    if (!fb_only_ && p_min < kPrimeLimit && degree_ >= num_roots_min) {
        const uint32_t last_p = num_aprogs_ ? aprogs_[num_aprogs_ - 1].p : 0;
        if (p_max > last_p) {
            avail_algos_ |= kAlgoPrime;
            const uint32_t lo = p_min > last_p + 1 ? (uint32_t)p_min : last_p + 1;
            p_prime_.init(lo, p_max < kPrimeLimit ? (uint32_t)p_max : kPrimeLimit);
        }
    }
}

void AprogFactory::lift_roots(const Coeff &c, uint64_t p, uint32_t num_roots)
{
    /* the progressions mod p, lifted to p^2 (Hensel) and moved trans_m0 to the left */
    const unsigned long degree = degree_;
    mpz_set_ui(p_.get(), p);
    mpz_mul(pp_.get(), p_.get(), p_.get());
    mpz_tdiv_r(nmodpp_.get(), c.trans_N.get(), pp_.get());
    mpz_tdiv_r(tmp3_.get(), c.trans_m0.get(), pp_.get());
    for (uint32_t i = 0; i < num_roots; i++) {
        mpz_set_u128(root_.get(), roots_[i]);
        mpz_powm_ui(tmp1_.get(), root_.get(), degree, pp_.get());
        mpz_sub(tmp1_.get(), nmodpp_.get(), tmp1_.get());
        if (mpz_cmp_ui(tmp1_.get(), 0) < 0)
            mpz_add(tmp1_.get(), tmp1_.get(), pp_.get());
        mpz_tdiv_q(tmp1_.get(), tmp1_.get(), p_.get());

        mpz_powm_ui(tmp2_.get(), root_.get(), degree - 1, p_.get());
        mpz_mul_ui(tmp2_.get(), tmp2_.get(), degree);
        mpz_invert(tmp2_.get(), tmp2_.get(), p_.get());

        mpz_mul(tmp1_.get(), tmp1_.get(), tmp2_.get());
        mpz_tdiv_r(tmp1_.get(), tmp1_.get(), p_.get());
        mpz_addmul(root_.get(), tmp1_.get(), p_.get());
        mpz_sub(root_.get(), root_.get(), tmp3_.get());
        if (mpz_cmp_ui(root_.get(), 0) < 0)
            mpz_add(root_.get(), root_.get(), pp_.get());
        roots_[i] = mpz_get_u128(root_.get());
    }
}

uint32_t AprogFactory::combine_roots(uint64_t p, uint32_t num_factors, const uint32_t *p_i,
                                     const uint32_t *num_roots, const uint32_t (*roots)[kDegree + 1])
{
    if (num_factors == 1) {
        for (uint32_t i = 0; i < num_roots[0]; i++)
            roots_[i] = roots[0][i];
        return num_roots[0] < num_roots_max_ ? num_roots[0] : num_roots_max_;
    }

    /* CRT: every combination of the factors' roots, changing the first factor's root
       fastest and taking each factor's roots from the last; the accumulator exceeds p
       by a few bits. Below 2^32 each sum is under p^2, so msieve's 64-bit accumulator;
       above, the products pass 64 bits, so 128 */
    uint64_t prod[kMaxFactors];
    for (uint32_t i = 0; i < num_factors; i++) {
        prod[i] = p / p_i[i];
        prod[i] *= modinv(prod[i] % p_i[i], p_i[i]);
    }
    return p >> 32 ? crt_roots<u128>(p, num_factors, prod, num_roots, roots)
                   : crt_roots<uint64_t>(p, num_factors, prod, num_roots, roots);
}

template <typename Acc>
uint32_t AprogFactory::crt_roots(uint64_t p, uint32_t num_factors, const uint64_t *prod, const uint32_t *num_roots,
                                 const uint32_t (*roots)[kDegree + 1])
{
    Acc accum[kMaxFactors + 1];
    accum[num_factors] = 0;
    uint32_t count = 0;
    uint32_t idx[kMaxFactors];
    int level = (int)num_factors - 1;
    idx[level] = num_roots[level];
    /* an iterative form of msieve's nested countdown loops */
    for (;;) {
        if (idx[level] == 0) {
            if (++level == (int)num_factors)
                return count;
            continue;
        }
        idx[level]--;
        accum[level] = accum[level + 1] + (Acc)prod[level] * roots[level][idx[level]];
        if (level == 0) {
            roots_[count++] = accum[0] % p;
            if (count == num_roots_max_)
                return count;
        } else {
            level--;
            idx[level] = num_roots[level];
        }
    }
}

uint32_t AprogFactory::enum_roots()
{
    const uint32_t num_factors = p_enum_.num_factors;
    const uint64_t p = p_enum_.curr_prod[num_factors];
    uint32_t p_i[kMaxFactors], num_roots[kMaxFactors];
    uint32_t roots[kMaxFactors][kDegree + 1];
    for (uint32_t i = 0; i < num_factors; i++) {
        const Aprog &a = aprogs_[p_enum_.curr_factor[i]];
        const Power &pw = a.powers[p_enum_.curr_power[i]];
        p_i[i] = pw.power;
        num_roots[i] = a.num_roots;
        for (uint32_t j = 0; j < num_roots[i]; j++)
            roots[i][j] = pw.roots[j];
    }
    return combine_roots(p, num_factors, p_i, num_roots, roots);
}

uint64_t AprogFactory::next_enum()
{
    /* a stack of distinct p_i in nonincreasing order, pushing when the product allows,
       else popping and advancing; repeats of a p_i become its powers */
    Enum &e = p_enum_;
    for (;;) {
        uint32_t i = e.num_factors;
        const bool power_up = i && e.curr_factor[i] == e.curr_factor[i - 1];
        uint32_t num_roots = e.curr_num_roots[i];
        Aprog *a = e.curr_factor[i] < num_aprogs_ ? &aprogs_[e.curr_factor[i]] : nullptr;

        if (a != nullptr && e.curr_prod[i] <= a->cofactor_max &&
            !(power_up && ++e.curr_power[i - 1] >= a->max_power) && (power_up || i < kMaxFactors)) {
            const uint64_t p = e.curr_prod[i] * a->p;
            if (!power_up) {
                e.num_factors = ++i;
                num_roots *= a->num_roots;
                e.curr_num_roots[i] = num_roots;
            }
            e.curr_prod[i] = p;
            e.curr_factor[i] = 0;
            e.curr_power[i] = 0;
            if (p >= p_min_ && num_roots >= num_roots_min_)
                return p;
        } else if (i) {
            i--;
            e.curr_factor[i]++;
            e.curr_power[i] = 0;
            e.num_factors = i;
        } else {
            return kSearchDone;
        }
    }
}

uint64_t AprogFactory::count(uint64_t p_min, uint64_t p_max, uint32_t num_roots_min, uint32_t num_roots_max)
{
    uint64_t n = 0;
    reset(p_min, p_max, num_roots_min, num_roots_max);
    if (avail_algos_ == kAlgoEnum) {
        while (next_enum() != kSearchDone) {
            const uint32_t r = p_enum_.curr_num_roots[p_enum_.num_factors];
            n += r < num_roots_max ? r : num_roots_max;
        }
    }
    reset(p_min, p_max, num_roots_min, num_roots_max);
    return n;
}

uint64_t AprogFactory::next(const Coeff &c, const RootCallback &callback)
{
    for (;;) {
        uint64_t p;
        uint32_t num_roots;
        if (avail_algos_ & kAlgoEnum) {
            p = next_enum();
            if (p == kSearchDone) {
                avail_algos_ &= ~kAlgoEnum;
                continue;
            }
            num_roots = enum_roots();
        } else if (avail_algos_ & kAlgoPrime) {
            uint32_t roots[kFFMaxDegree];
            p = p_prime_.next();
            if (p >= p_max_ || p >= kPrimeLimit) {
                avail_algos_ &= ~kAlgoPrime;
                continue;
            }
            num_roots = prime_roots(c, p, roots);
            if (num_roots > num_roots_max_)
                num_roots = num_roots_max_;
            if (num_roots == 0 || num_roots < num_roots_min_)
                continue;
            for (uint32_t i = 0; i < num_roots; i++)
                roots_[i] = roots[i];
        } else {
            return kSearchDone;
        }
        lift_roots(c, p, num_roots);
        callback(p, num_roots, roots_);
        return p;
    }
}

bool AprogFactory::restore_after(const Coeff &c, uint64_t p, const RootCallback &callback)
{
    if (!fb_only_ || !(avail_algos_ & kAlgoEnum) || p <= 1 || p < p_min_ || p > p_max_)
        return false;

    /* next_enum's stack lists a product's distinct factors largest first.
       Immediately after emitting it, the next stack slot starts at factor 0. */
    Enum e{};
    e.curr_prod[0] = 1;
    e.curr_num_roots[0] = 1;
    uint64_t left = p;
    for (size_t i = num_aprogs_; i && left > 1;) {
        const Aprog &a = aprogs_[--i];
        if (left % a.p)
            continue;
        unsigned exponent = 0;
        do {
            left /= a.p;
            ++exponent;
        } while (left % a.p == 0);
        const unsigned slot = e.num_factors;
        if (slot == kMaxFactors || exponent > a.max_power)
            return false;
        e.curr_factor[slot] = (uint32_t)i;
        e.curr_power[slot] = exponent - 1;
        e.curr_prod[slot + 1] = e.curr_prod[slot] * a.powers[exponent - 1].power;
        e.curr_num_roots[slot + 1] = e.curr_num_roots[slot] * a.num_roots;
        ++e.num_factors;
    }
    if (left != 1 || e.curr_num_roots[e.num_factors] < num_roots_min_)
        return false;
    p_enum_ = e;
    if (callback) {
        const uint32_t roots = enum_roots();
        lift_roots(c, p, roots);
        callback(p, roots, roots_);
    }
    return true;
}

}} // namespace ps::s1

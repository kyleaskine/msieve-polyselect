#include "stage1/coeff.h"

#include <cmath>
#include <cstring>

#include "stage1/arith.h"

namespace ps { namespace s1 {

namespace {

/* msieve's prebuilt_params_deg5: digits, stage 1 norm (the other columns are unused) */
struct NormEntry {
    double digits, stage1_norm;
};
const NormEntry kDeg5[] = {
    {100, 9.89E+015}, {105, 4.60E+016}, {110, 2.63E+017}, {115, 1.50E+018}, {120, 8.75E+018},
    {125, 4.99E+019}, {130, 2.62E+020}, {135, 1.04E+021}, {140, 4.43E+021}, {145, 1.77E+022},
    {150, 7.09E+022}, {159, 2.00E+024}, {165, 8.00E+024}, {170, 5.00E+025}, {175, 3.00E+026},
    {180, 1.80E+027}, {185, 1.00E+028}, {190, 6.00E+028}, {197, 1.00E+030}, {200, 3.10E+030},
    {205, 2.00E+031}, {210, 1.00E+032}, {215, 6.00E+032}, {220, 2.40E+033},
};

const uint32_t kSmallPrimes[] = {2,  3,  5,  7,  11, 13, 17, 19, 23, 29, 31, 37, 41,
                                 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97};

const uint32_t kAdSieveSize = 8192;
const double kHighCoeffSieveLimit = 1e12;

} // namespace

double default_stage1_norm(const Mpz &n)
{
    const double digits = log(mpz_get_d(n.get())) / log(10.0);
    const size_t num = sizeof kDeg5 / sizeof kDeg5[0];
    if (digits < kDeg5[0].digits || digits >= kDeg5[num - 1].digits)
        return 0;
    size_t i = 0;
    for (; i < num - 1; i++)
        if (digits < kDeg5[i + 1].digits)
            break;
    const NormEntry &low = kDeg5[i], &high = kDeg5[i + 1];
    const double dist = high.digits - low.digits;
    const double j = digits - low.digits;
    const double k = high.digits - digits;
    /* gcc fused the first product (poly_param.o, get_poly_params, degree 5 path) */
    return exp(fma(log(low.stage1_norm), k, log(high.stage1_norm) * j) / dist);
}

void coeff_bounds(Coeff &c, const Mpz &n, double norm_max_user)
{
    const unsigned degree = c.degree;
    const double N = mpz_get_d(n.get());
    const double high_coeff = mpz_get_d(c.high_coeff.get());
    const double m0 = pow(N / high_coeff, 1. / degree);
    /* msieve-s's cap on the norm, 1724 m0^0.7 less 5%. Its comment says the cap keeps
       special_q_max just below 2^32, but the constant comes from msieve's CPU sieve: in
       the GPU sieve's geometry 2^32 comes at about 630 m0^0.7, so on large jobs the
       formula asks for more and MAX_SPECIAL_Q clamps it (measurements/20261115_funnel/) */
    const double norm_max_opt = 1637.8 * pow(m0, 0.7);
    const double norm_max = norm_max_opt < norm_max_user ? norm_max_opt : norm_max_user;
    const double skewness_min = pow(m0 / norm_max, 2. / 3.);
    const double coeff_max = norm_max / sqrt(skewness_min);
    c.m0 = m0;
    c.coeff_max = coeff_max;
    c.p_size_max = coeff_max / skewness_min;
    c.norm_max_effective = norm_max;

    mpz_mul_ui(c.trans_N.get(), c.high_coeff.get(), degree);
    mpz_pow_ui(c.trans_N.get(), c.trans_N.get(), degree - 1);
    mpz_mul_ui(c.trans_N.get(), c.trans_N.get(), degree);
    mpz_mul(c.trans_N.get(), c.trans_N.get(), n.get());
    mpz_root(c.trans_m0.get(), c.trans_N.get(), degree);
}

bool handle_collision(const Coeff &c, uint64_t p, uint64_t special_q, unsigned __int128 special_q_root, int64_t res,
                      Mpz &P, Mpz &m)
{
    Mpz t1, t2, t3;
    mpz_set_ui(P.get(), p);
    mpz_gcd_ui(t1.get(), P.get(), special_q);
    if (mpz_cmp_ui(t1.get(), 1))
        return false;
    mpz_mul_ui(P.get(), P.get(), special_q);

    /* the correction to trans_m0 is special_q_root + res * special_q^2 (the root passes
       64 bits for special_q >= 2^32) */
    mpz_set_u128(t1.get(), special_q_root);
    mpz_set_si(t2.get(), res);
    mpz_set_ui(t3.get(), special_q);
    mpz_mul(t3.get(), t3.get(), t3.get());
    mpz_addmul(t1.get(), t2.get(), t3.get());
    mpz_add(m.get(), c.trans_m0.get(), t1.get());

    /* Kleinjung's condition: P^2 divides trans_N - m^d */
    mpz_pow_ui(t1.get(), m.get(), c.degree);
    mpz_mul(t2.get(), P.get(), P.get());
    mpz_sub(t1.get(), c.trans_N.get(), t1.get());
    mpz_tdiv_r(t3.get(), t1.get(), t2.get());
    if (mpz_cmp_ui(t3.get(), 0))
        return false;

    /* back to the original polynomial: computed_m = d a_d real_m + a_{d-1} P, so
       a_{d-1} is m / P mod d a_d, taken as small as possible, and real_m follows */
    mpz_mul_ui(t1.get(), c.high_coeff.get(), c.degree);
    mpz_tdiv_r(t2.get(), m.get(), t1.get());
    mpz_invert(t3.get(), P.get(), t1.get());
    mpz_mul(t2.get(), t3.get(), t2.get());
    mpz_tdiv_r(t2.get(), t2.get(), t1.get());
    mpz_tdiv_q_2exp(t3.get(), t1.get(), 1);
    if (mpz_cmp(t2.get(), t3.get()) > 0)
        mpz_sub(t2.get(), t2.get(), t1.get());
    mpz_submul(m.get(), t2.get(), P.get());
    mpz_tdiv_q(m.get(), m.get(), t1.get());
    return true;
}

int pol_expand(StagePoly &out, const Mpz &n, const Mpz &high_coeff, const Mpz &P, const Mpz &d,
               double coeff_bound)
{
    const unsigned degree = kDegree;
    Mpz h1, h2, h3, h4;
    Mpz b[kDegree + 1], cpow[kDegree + 1];
    Mpz *a = out.c;

    if (mpz_cmp_ui(P.get(), 1) == 0)
        mpz_set_ui(h1.get(), 1);
    else if (!mpz_invert(h1.get(), d.get(), P.get()))
        return 0;

    mpz_set(b[1].get(), h1.get());
    for (unsigned i = 2; i < degree; i++)
        mpz_mul(b[i].get(), b[i - 1].get(), h1.get());
    mpz_set(cpow[1].get(), d.get());
    for (unsigned i = 2; i <= degree; i++)
        mpz_mul(cpow[i].get(), cpow[i - 1].get(), d.get());

    mpz_set(a[degree].get(), high_coeff.get());
    mpz_set(h2.get(), n.get());
    for (int i = (int)degree - 1; i >= 0; i--) {
        mpz_mul(h3.get(), a[i + 1].get(), cpow[i + 1].get());
        mpz_sub(h3.get(), h2.get(), h3.get());
        mpz_tdiv_q(h2.get(), h3.get(), P.get());
        if (i > 0) {
            mpz_tdiv_q(a[i].get(), h2.get(), cpow[i].get());
            mpz_mul(h3.get(), h2.get(), b[i].get());
            mpz_sub(h3.get(), h3.get(), a[i].get());
            mpz_tdiv_r(h4.get(), h3.get(), P.get());
            if (mpz_sgn(h4.get()) < 0)
                mpz_add(h4.get(), h4.get(), P.get());
            mpz_add(a[i].get(), a[i].get(), h4.get());
        }
    }
    mpz_set(a[0].get(), h2.get());

    /* make each coefficient at most d/2 in absolute value, carrying into the next */
    mpz_tdiv_q_2exp(h1.get(), d.get(), 1);
    for (unsigned i = 0; i < degree; i++) {
        unsigned j = 0;
        for (; j < 10 && mpz_cmpabs(a[i].get(), h1.get()) > 0; j++) {
            if (mpz_sgn(a[i].get()) < 0) {
                mpz_add(a[i].get(), a[i].get(), d.get());
                mpz_sub(a[i + 1].get(), a[i + 1].get(), P.get());
            } else {
                mpz_sub(a[i].get(), a[i].get(), d.get());
                mpz_add(a[i + 1].get(), a[i + 1].get(), P.get());
            }
        }
        if (j == 10)
            return 0;
    }

    /* check_poly: f(d/P) P^degree == 0 mod N */
    mpz_neg(out.y0.get(), d.get());
    mpz_set(out.y1.get(), P.get());
    mpz_set(h1.get(), a[degree].get());
    mpz_set(h2.get(), P.get());
    for (unsigned i = degree; i; i--) {
        mpz_mul(h1.get(), h1.get(), out.y0.get());
        mpz_neg(h1.get(), h1.get());
        mpz_addmul(h1.get(), a[i - 1].get(), h2.get());
        mpz_mul(h2.get(), h2.get(), P.get());
    }
    mpz_tdiv_r(h1.get(), h1.get(), n.get());
    if (mpz_cmp_ui(h1.get(), 0) != 0)
        return 0;

    if (mpz_cmpabs_d(a[degree - 2].get(), coeff_bound) > 0)
        return 1;
    return 2;
}

std::string record_text(const StagePoly &f)
{
    std::string s;
    for (int i = (int)kDegree; i >= 0; i--)
        s += "c" + std::to_string(i) + ": " + f.c[i].str() + "\n";
    s += "Y1: " + f.y1.str() + "\nY0: " + f.y0.str() + "\n";
    return s;
}

AdSequence::AdSequence(const Mpz &n, const Mpz &begin, const Mpz &end, uint32_t multiplier)
    : begin_(begin), end_(end), sieve_(kAdSieveSize)
{
    const size_t digits = mpz_sizeinbase(n.get(), 10);
    if (multiplier) {
        multiplier_ = multiplier;
        power_limit_ = digits > 200 ? 4 : 2;
    } else if (digits > 200) {
        multiplier_ = 120120;
        power_limit_ = 4;
    } else if (digits > 120) {
        multiplier_ = 60;
        power_limit_ = 2;
    } else {
        multiplier_ = 12;
        power_limit_ = 2;
    }

    /* init_ad_sieve, before begin is rounded up to a multiple */
    mpz_divexact_ui(tmp_.get(), begin_.get(), multiplier_);
    for (uint32_t p : kSmallPrimes) {
        const uint8_t log_val = (uint8_t)to_u32(floor(log((double)p) / M_LN2 + 0.5));
        uint32_t power = p;
        for (uint32_t j = 0; j < power_limit_; j++) {
            const uint32_t r = (uint32_t)mpz_cdiv_ui(tmp_.get(), power);
            primes_.push_back({power, r, log_val});
            if (0xffffffffu / power < p)
                break;
            power *= p;
        }
    }
    curr_offset_ = 0;
    sieve_block();

    /* search_coeffs: begin up to a multiple of the multiplier */
    mpz_sub_ui(tmp_.get(), begin_.get(), 1);
    mpz_fdiv_q_ui(tmp_.get(), tmp_.get(), multiplier_);
    mpz_add_ui(tmp_.get(), tmp_.get(), 1);
    mpz_mul_ui(begin_.get(), tmp_.get(), multiplier_);
}

void AdSequence::sieve_block()
{
    double target = mpz_get_d(begin_.get()) / multiplier_;
    if (target > kHighCoeffSieveLimit)
        target = kHighCoeffSieveLimit;
    const uint32_t log_target = to_u32(floor(log(target) / M_LN2 + 0.5));
    memset(sieve_.data(), (int)(log_target - 4), kAdSieveSize);
    for (Prime &pr : primes_) {
        uint32_t r = pr.r;
        while (r < kAdSieveSize) {
            sieve_[r] = (uint8_t)(sieve_[r] - pr.log_val);
            r += pr.p;
        }
        pr.r = r - kAdSieveSize;
    }
}

bool AdSequence::next(Mpz &out)
{
    if (done_)
        return false;
    for (;;) {
        for (uint32_t i = curr_offset_; i < kAdSieveSize; i++) {
            if (!(sieve_[i] & 0x80))
                continue;
            mpz_divexact_ui(tmp_.get(), begin_.get(), multiplier_);
            mpz_add_ui(tmp_.get(), tmp_.get(), i);
            mpz_mul_ui(out.get(), tmp_.get(), multiplier_);
            if (mpz_cmp(out.get(), end_.get()) > 0)
                break;

            /* trial division: the cofactor left after the small primes (each to at most
               power_limit) must be at most ceil(a_d / multiplier / 1e12) */
            const double td_test = ceil(mpz_get_d(tmp_.get()) / kHighCoeffSieveLimit);
            for (uint32_t p : kSmallPrimes) {
                for (uint32_t k = 0; k < power_limit_; k++) {
                    if (mpz_divisible_ui_p(tmp_.get(), p))
                        mpz_divexact_ui(tmp_.get(), tmp_.get(), p);
                    else
                        break;
                }
            }
            if (mpz_get_d(tmp_.get()) > td_test)
                continue;
            curr_offset_ = i + 1;
            return true;
        }
        mpz_set_ui(tmp_.get(), kAdSieveSize);
        mpz_mul_ui(tmp_.get(), tmp_.get(), multiplier_);
        mpz_add(begin_.get(), begin_.get(), tmp_.get());
        if (mpz_cmp(begin_.get(), end_.get()) > 0)
            break;
        curr_offset_ = 0;
        sieve_block();
    }
    done_ = true;
    return false;
}

}} // namespace ps::s1

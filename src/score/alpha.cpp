/* Ported from CADO-NFS polyselect/polyselect_alpha.c (Copyright the CADO-NFS authors,
 * LGPL-2.1+). Comments marked CADO are theirs. */
#include "score/alpha.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ps {

namespace {

/* the alpha loops' primes run to at most PRIME_LIMIT */
constexpr unsigned long PRIME_LIMIT = 1ul << 16;

/* odd primes 3 <= p <= PRIME_LIMIT, ascending */
const std::vector<unsigned long> &odd_primes()
{
    static const std::vector<unsigned long> primes = [] {
        const unsigned long N = PRIME_LIMIT;
        std::vector<bool> composite(N + 1);
        std::vector<unsigned long> out;
        for (unsigned long i = 2; i <= N; i++) {
            if (composite[i])
                continue;
            if (i > 2)
                out.push_back(i);
            for (unsigned long j = i * i; j <= N; j += i)
                composite[j] = true;
        }
        return out;
    }();
    return primes;
}

using Coeffs = std::vector<uint64_t>; /* a polynomial mod p, c[0] first, normalized */

void trim(Coeffs &a)
{
    while (!a.empty() && a.back() == 0)
        a.pop_back();
}

Coeffs reduce(const ZPoly &f, unsigned long p)
{
    Coeffs a(f.c.size());
    for (size_t i = 0; i < f.c.size(); i++)
        a[i] = mpz_fdiv_ui(f.c[i], p);
    trim(a);
    return a;
}

uint64_t inv_mod(uint64_t a, uint64_t p)
{
    /* p prime, a != 0 mod p: a^(p-2) */
    uint64_t r = 1, b = a % p, e = p - 2;
    while (e) {
        if (e & 1)
            r = r * b % p;
        b = b * b % p;
        e >>= 1;
    }
    return r;
}

/* a mod m, m monic of degree >= 1 */
void mod_monic(Coeffs &a, const Coeffs &m, uint64_t p)
{
    const int dm = (int)m.size() - 1;
    for (int i = (int)a.size() - 1; i >= dm; i--) {
        const uint64_t q = a[i];
        if (q == 0)
            continue;
        for (int j = 0; j <= dm; j++)
            a[i - dm + j] = (a[i - dm + j] + (p - q) * m[j]) % p;
    }
    if ((int)a.size() > dm)
        a.resize(dm);
    trim(a);
}

Coeffs mul_mod(const Coeffs &a, const Coeffs &b, const Coeffs &m, uint64_t p)
{
    if (a.empty() || b.empty())
        return {};
    Coeffs r(a.size() + b.size() - 1);
    for (size_t i = 0; i < a.size(); i++)
        for (size_t j = 0; j < b.size(); j++)
            r[i + j] = (r[i + j] + a[i] * b[j]) % p;
    mod_monic(r, m, p);
    return r;
}

Coeffs gcd_mod(Coeffs a, Coeffs b, uint64_t p)
{
    trim(a);
    trim(b);
    while (!b.empty()) {
        const uint64_t il = inv_mod(b.back(), p);
        for (auto &x : b)
            x = x * il % p;
        mod_monic(a, b, p);
        std::swap(a, b);
    }
    return a;
}

/* the distinct roots of f mod p, ascending (p small: enumerate) */
std::vector<unsigned long> roots_mod(const ZPoly &f, unsigned long p)
{
    const Coeffs a = reduce(f, p);
    std::vector<unsigned long> roots;
    if (a.size() <= 1)
        return roots;
    for (uint64_t x = 0; x < p; x++) {
        uint64_t v = 0;
        for (int i = (int)a.size() - 1; i >= 0; i--)
            v = (v * x + a[i]) % p;
        if (v == 0)
            roots.push_back((unsigned long)x);
    }
    return roots;
}

/* CADO: h(x) <- h(x + r/p), where the coefficients of h(x + r/p) are known to be
 * integers */
void shift_divp(ZPoly &H, unsigned long r, unsigned long p)
{
    Mpz t;
    const int d = H.deg();
    for (int i = 1; i <= d; i++)
        for (int k = d - i; k < d; k++) { /* h[k] <- h[k] + r/p h[k+1] */
            mpz_divexact_ui(t, H.c[k + 1], p);
            mpz_addmul_ui(H.c[k], t, r);
        }
}

/* g'(r) mod p == 0 (mpz_poly_eval_diff_ui, then mpz_divisible_ui_p) */
bool derivative_vanishes(const ZPoly &g, unsigned long r, unsigned long p)
{
    uint64_t v = 0;
    for (int i = g.deg(); i >= 1; i--)
        v = (v * r + mpz_fdiv_ui(g.c[i], p) * (uint64_t)i) % p;
    return v == 0;
}

/* CADO: the average p-valuation of the polynomial f. Works recursively. Assumes f is
 * square-free, otherwise it will loop. */
/* special_val0's recursion only continues below a root of multiplicity > 1 mod p,
 * and for a square-free f each level needs another factor p in the discriminant. So
 * for disc != 0 its depth is at most v_p(disc) <= log2 |disc|: max_depth (set from the
 * discriminant's size by the callers) can't fire on any input CADO finishes. A zero
 * discriminant, where CADO recurses forever, is refused before this is called. */
double special_val0(const ZPoly &f, unsigned long p, int depth, int max_depth)
{
    if (depth > max_depth)
        throw AlphaRecursionError("special_val0: recursion deeper than log2|disc| (p = " +
                                  std::to_string(p) + "); this should be impossible");
    double v;
    Mpz c;
    const int d = f.deg();

    zpoly_content(c, f);
    for (v = 0.0; mpz_divisible_ui_p(c, p); v++, mpz_divexact_ui(c, c, p))
        ;

    /* g <- f/p^v */
    ZPoly g = f;
    if (v != 0.0) {
        mpz_ui_pow_ui(c, p, (unsigned long)v); /* p^v */
        for (int i = 0; i <= d; i++)
            mpz_divexact(g.c[i], f.c[i], c);
    }

    /* first compute h(x) = g(p*x) = f(p*x)/p^v */
    ZPoly H;
    H.c.resize((size_t)d + 1);
    mpz_set_ui(c, 1);
    for (int i = 0; i <= d; i++) {
        mpz_mul(H.c[i], g.c[i], c);
        mpz_mul_ui(c, c, p);
    }

    /* search for roots of g mod p */
    const std::vector<unsigned long> roots = roots_mod(g, p);
    unsigned long r0 = 0;
    for (unsigned long r : roots) {
        if (!derivative_vanishes(g, r, p)) /* g'(r) <> 0 mod p */
            v += 1.0 / (double)(p - 1);
        else { /* hard case: g(p*x+r) = h(x + r/p) */
            shift_divp(H, r - r0, p);
            r0 = r;
            v += special_val0(H, p, depth + 1, max_depth) / (double)p;
        }
    }
    return v;
}

/* p-valuation of disc, capped at 2 */
int pvaluation_disc(mpz_srcptr disc, unsigned long p)
{
    if (!mpz_divisible_ui_p(disc, p))
        return 0;
    Mpz t;
    mpz_divexact_ui(t, disc, p);
    return mpz_divisible_ui_p(t, p) ? 2 : 1;
}

/* CADO: the average valuation of F(a,b) for gcd(a,b)=1, for a prime p dividing the
 * discriminant of f (Hanrot's algorithm); see polyselect_alpha.c */
double special_valuation(const ZPoly &f, unsigned long p, mpz_srcptr disc, int max_depth)
{
    const double pd = (double)p;
    const int d = f.deg();
    const int pv = pvaluation_disc(disc, p);
    const bool p_divides_lc = mpz_divisible_ui_p(f.lc(), p) != 0;

    if (pv == 0) {
        unsigned int e = nroots_mod(f, p);
        if (p_divides_lc)
            e++;
        return (pd * e) / (pd * pd - 1);
    } else if (pv == 1) {
        unsigned int e = nroots_mod(f, p);
        if (p_divides_lc)
            e++;
        return (pd * e - 1) / (pd * pd - 1);
    } else {
        double v = special_val0(f, p, 0, max_depth) * pd;
        if (p_divides_lc) {
            /* g(x) = f(1/(px))*(px)^d, i.e., g[i] = f[d-i]*p^i */
            ZPoly G;
            G.c.resize((size_t)d + 1);
            Mpz t(1);
            for (int i = 0; i <= d; i++) {
                mpz_mul(G.c[i], f.c[d - i], t);
                mpz_mul_ui(t, t, p);
            }
            G.normalize();
            v += special_val0(G, p, 0, max_depth);
        }
        v /= pd + 1.0;
        return v;
    }
}

/* affine part of the special valuation */
double special_valuation_affine(const ZPoly &f, unsigned long p, mpz_srcptr disc, int max_depth)
{
    const double pd = (double)p;
    if (pvaluation_disc(disc, p) == 0) {
        const unsigned int e = nroots_mod(f, p);
        return (pd * e) / (pd * pd - 1);
    }
    double v = special_val0(f, p, 0, max_depth) * pd;
    v /= pd + 1.0;
    return v;
}

/* the discriminant and the recursion cap for f; refuses what CADO can't finish */
int prepare(Mpz &disc, const ZPoly &f, unsigned long B)
{
    if (B > PRIME_LIMIT)
        throw std::invalid_argument("alpha: prime bound " + std::to_string(B) +
                                    " exceeds the prime table (" + std::to_string(PRIME_LIMIT) + ")");
    zpoly_discriminant(disc, f);
    if (disc.sign() == 0)
        throw AlphaRecursionError("alpha: f is not square-free (zero discriminant); CADO's "
                                  "special_val0 would not terminate");
    return (int)mpz_sizeinbase(disc, 2) + 64;
}

} // namespace

unsigned nroots_mod(const ZPoly &f, unsigned long p)
{
    Coeffs a = reduce(f, p);
    if (a.size() <= 1)
        return 0; /* a nonzero constant; zero can't happen where this is called */
    const uint64_t il = inv_mod(a.back(), p);
    for (auto &x : a)
        x = x * il % p;
    /* x^p mod a, by square and multiply, then gcd(a, x^p - x) */
    Coeffs xp{1}, base{0, 1};
    mod_monic(base, a, p);
    for (unsigned long e = p; e; e >>= 1) {
        if (e & 1)
            xp = mul_mod(xp, base, a, p);
        if (e > 1)
            base = mul_mod(base, base, a, p);
    }
    if (xp.size() < 2)
        xp.resize(2);
    xp[1] = (xp[1] + p - 1) % p;
    trim(xp);
    if (xp.empty()) /* x^p = x mod a: a splits into distinct linear factors */
        return (unsigned)a.size() - 1;
    return (unsigned)gcd_mod(a, xp, p).size() - 1;
}

double get_alpha(const ZPoly &f, unsigned long B)
{
    /* CADO: for F linear, we have q_p = 1 for all p, thus alpha(F) = sum(prime p <= B,
     * log(p)/(p^2-1)) ~ 0.569959993064325 */
    if (f.deg() == 1)
        return 0.569959993064325;
    Mpz disc;
    const int cap = prepare(disc, f, B);
    double e = special_valuation(f, 2, disc, cap);
    double alpha = (1.0 - e) * log(2.0);
    for (unsigned long p : odd_primes()) {
        if (p > B)
            break;
        e = special_valuation(f, p, disc, cap);
        alpha += (1.0 / (double)(p - 1) - e) * log((double)p);
    }
    return alpha;
}

double get_alpha_projective(const ZPoly &f, unsigned long B)
{
    Mpz disc;
    const int cap = prepare(disc, f, B);
    double e = special_valuation(f, 2, disc, cap) - special_valuation_affine(f, 2, disc, cap);
    /* CADO: 1/(p-1) is counted in the affine part */
    double alpha = (-e) * log(2.0);
    for (unsigned long p : odd_primes()) {
        if (p > B)
            break;
        e = special_valuation(f, p, disc, cap) - special_valuation_affine(f, p, disc, cap);
        alpha += (-e) * log((double)p);
    }
    return alpha;
}

double get_alpha_affine(const ZPoly &f, unsigned long B)
{
    Mpz disc;
    const int cap = prepare(disc, f, B);
    double e = special_valuation_affine(f, 2, disc, cap);
    double alpha = (1.0 - e) * log(2.0);
    for (unsigned long p : odd_primes()) {
        if (p > B)
            break;
        e = special_valuation_affine(f, p, disc, cap);
        alpha += (1.0 / (double)(p - 1) - e) * log((double)p);
    }
    return alpha;
}

/* CADO: mu and sigma in function exp_alpha() */
double expected_alpha(double logK)
{
    if (logK < 0.999)
        return 0.0;
    return 0.0 - 0.824 * (sqrt(2 * logK) - (log(logK) + 1.3766) / (2 * sqrt(2 * logK)));
}

} // namespace ps

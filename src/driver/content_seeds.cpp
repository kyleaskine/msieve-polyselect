#include "driver/content_seeds.h"

#include <map>
#include <string>

#include "driver/pyformats.h"
#include "driver/rundir.h"

namespace ps {

namespace {

/* divisors d > 1 of |a|, ascending (trial division to sqrt |a|, as the reference) */
std::vector<Mpz> divisors(const Mpz &a)
{
    Mpz abs_a, d(1L), sq, q, r;
    mpz_abs(abs_a, a);
    std::vector<Mpz> small, large;
    for (;; mpz_add_ui(d, d, 1)) {
        mpz_mul(sq, d, d);
        if (mpz_cmp(sq, abs_a) > 0)
            break;
        mpz_fdiv_qr(q, r, abs_a, d);
        if (r.sign() == 0) {
            small.push_back(d);
            if (mpz_cmp(sq, abs_a) != 0)
                large.push_back(q);
        }
    }
    std::vector<Mpz> out;
    for (const Mpz &x : small)
        if (mpz_cmp_ui(x.get(), 1) > 0)
            out.push_back(x);
    for (auto it = large.rbegin(); it != large.rend(); ++it)
        if (mpz_cmp_ui(it->get(), 1) > 0)
            out.push_back(*it);
    return out;
}

/* {p: e} of |n| > 0, primes increasing */
std::vector<std::pair<Mpz, unsigned long>> factor(const Mpz &n0)
{
    Mpz n, d(2L), sq;
    mpz_abs(n, n0);
    std::vector<std::pair<Mpz, unsigned long>> out;
    for (;; mpz_add_ui(d, d, 1)) {
        mpz_mul(sq, d, d);
        if (mpz_cmp(sq, n) > 0)
            break;
        while (mpz_divisible_p(n, d)) {
            if (out.empty() || mpz_cmp(out.back().first, d) != 0)
                out.emplace_back(d, 0);
            out.back().second++;
            mpz_divexact(n, n, d);
        }
    }
    if (mpz_cmp_ui(n.get(), 1) > 0) {
        if (!out.empty() && mpz_cmp(out.back().first, n) == 0)
            out.back().second++;
        else
            out.emplace_back(n, 1);
    }
    return out;
}

/* Python's x % m for m > 0 */
Mpz pymod(const Mpz &x, const Mpz &m)
{
    Mpz r;
    mpz_fdiv_r(r, x, m);
    return r;
}

Mpz inverse(const Mpz &a, const Mpz &m)
{
    Mpz r;
    if (!mpz_invert(r, a, m))
        throw RunError("content seeds: no inverse");
    return r;
}

/* solve_prime_power: (u, v) mod q = p^e with f + (u x + v) g = 0 (mod q) */
bool solve_prime_power(const Mpz c[6], const Mpz &g0, const Mpz &g1, const Mpz &q, const Mpz &p, Mpz &u, Mpz &v)
{
    for (int k = 3; k <= 5; k++)
        if (pymod(c[k], q).sign())
            return false;
    Mpz t;
    if (pymod(g1, p).sign()) {
        const Mpz inv = inverse(g1, q);
        mpz_neg(t, c[2]);
        mpz_mul(t, t, inv);
        u = pymod(t, q);
        mpz_mul(t, u, g0);
        mpz_add(t, t, c[1]);
        mpz_neg(t, t);
        mpz_mul(t, t, inv);
        v = pymod(t, q);
    } else if (pymod(g0, p).sign()) {
        const Mpz inv = inverse(g0, q);
        mpz_neg(t, c[0]);
        mpz_mul(t, t, inv);
        v = pymod(t, q);
        mpz_mul(t, v, g1);
        mpz_add(t, t, c[1]);
        mpz_neg(t, t);
        mpz_mul(t, t, inv);
        u = pymod(t, q);
    } else
        return false;
    Mpz a;
    mpz_mul(a, u, g1);
    mpz_add(a, a, c[2]);
    if (pymod(a, q).sign())
        return false;
    mpz_mul(a, u, g0);
    mpz_add(a, a, c[1]);
    mpz_addmul(a, v, g1);
    if (pymod(a, q).sign())
        return false;
    mpz_mul(a, v, g0);
    mpz_add(a, a, c[0]);
    return pymod(a, q).sign() == 0;
}

/* x mod prod(m) from (r, m) pairs with coprime m */
Mpz crt(const std::vector<std::pair<Mpz, Mpz>> &residues)
{
    Mpz x, m(1L), t;
    for (const auto &rm : residues) {
        mpz_sub(t, rm.first, x);
        mpz_mul(t, t, inverse(m, rm.second));
        t = pymod(t, rm.second);
        mpz_addmul(x, m, t);
        mpz_mul(m, m, rm.second);
    }
    return pymod(x, m);
}

Mpz centred(const Mpz &x0, const Mpz &d)
{
    Mpz x = pymod(x0, d), half;
    mpz_fdiv_q_ui(half, d, 2);
    if (mpz_cmp(x, half) > 0)
        mpz_sub(x, x, d);
    return x;
}

/* resultant_multiple(p, n): Res/n, false if n doesn't divide it */
bool resultant_multiple(const Json &p, const Mpz &n, Mpz &a)
{
    const Mpz r = py_resultant(p);
    Mpz rem;
    mpz_fdiv_qr(a, rem, r, n);
    return rem.sign() == 0;
}

} // namespace

std::vector<ContentSeed> content_seeds(const Json &p, const Mpz &n)
{
    Mpz c[6];
    for (int k = 0; k < 6; k++)
        c[k] = p.at("c" + std::to_string(k)).as_mpz();
    const Mpz g0 = p.at("Y0").as_mpz(), g1 = p.at("Y1").as_mpz();
    Mpz a;
    if (!resultant_multiple(p, n, a))
        throw RunError("N does not divide Res(f, g)");
    std::vector<ContentSeed> out;
    for (const Mpz &d : divisors(a)) {
        std::vector<std::pair<Mpz, Mpz>> us, vs;
        bool ok = true;
        for (const auto &pe : factor(d)) {
            Mpz q, u, v;
            mpz_pow_ui(q, pe.first, pe.second);
            if (!solve_prime_power(c, g0, g1, q, pe.first, u, v)) {
                ok = false;
                break;
            }
            us.emplace_back(u, q);
            vs.emplace_back(v, q);
        }
        if (!ok)
            continue;
        ContentSeed s;
        s.d = d;
        s.u0 = centred(crt(us), d);
        s.v0 = centred(crt(vs), d);
        Mpz f[6];
        for (int k = 0; k < 6; k++)
            f[k] = c[k];
        mpz_addmul(f[0], s.v0, g0);
        mpz_addmul(f[1], s.v0, g1);
        mpz_addmul(f[1], s.u0, g0);
        mpz_addmul(f[2], s.u0, g1);
        s.poly = Json::object();
        s.poly.set("n", Json::integer(n));
        s.poly.set("Y0", Json::integer(g0));
        s.poly.set("Y1", Json::integer(g1));
        for (int k = 0; k < 6; k++) {
            if (!mpz_divisible_p(f[k], d))
                throw RunError("content seeds: a derived coefficient isn't divisible by d");
            mpz_divexact(f[k], f[k], d);
            s.poly.set("c" + std::to_string(k), Json::integer(f[k]));
        }
        Mpz a2;
        if (!resultant_multiple(s.poly, n, a2))
            throw RunError("content seeds: N does not divide a derived seed's resultant");
        mpz_mul(a2, a2, d);
        if (mpz_cmp(a2, a) != 0)
            throw RunError("content seeds: a derived seed's multiplier isn't a/d");
        out.push_back(std::move(s));
    }
    return out;
}

} // namespace ps

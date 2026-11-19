#include "core/mpz.h"

#include <cstdlib>
#include <stdexcept>

namespace ps {

std::string Mpz::str() const
{
    char *s = mpz_get_str(nullptr, 10, v_);
    std::string out(s);
    void (*freefunc)(void *, size_t);
    mp_get_memory_functions(nullptr, nullptr, &freefunc);
    freefunc(s, out.size() + 1);
    return out;
}

bool Mpz::set_str(const std::string &s)
{
    size_t i = (!s.empty() && (s[0] == '-' || s[0] == '+')) ? 1 : 0;
    if (i == s.size())
        return false;
    for (size_t j = i; j < s.size(); j++)
        if (s[j] < '0' || s[j] > '9')
            return false;
    return mpz_set_str(v_, s[0] == '+' ? s.c_str() + 1 : s.c_str(), 10) == 0;
}

void ZPoly::normalize()
{
    while (!c.empty() && c.back().sign() == 0)
        c.pop_back();
}

void zpoly_content(Mpz &res, const ZPoly &f)
{
    mpz_set_ui(res, 0);
    for (const Mpz &x : f.c)
        mpz_gcd(res, res, x);
}

ZPoly zpoly_derivative(const ZPoly &f)
{
    ZPoly d;
    for (int i = 1; i <= f.deg(); i++) {
        d.c.emplace_back();
        mpz_mul_ui(d.c.back(), f.c[i], (unsigned long)i);
    }
    d.normalize();
    return d;
}

void zpoly_resultant(Mpz &res, const ZPoly &f, const ZPoly &g)
{
    const int m = f.deg(), n = g.deg();
    if (m < 0 || n < 0) {
        mpz_set_ui(res, 0);
        return;
    }
    const int N = m + n;
    if (N == 0) {
        mpz_set_ui(res, 1);
        return;
    }
    /* Sylvester matrix: n rows of f's coefficients, then m rows of g's, highest first */
    std::vector<Mpz> M((size_t)N * N);
    auto at = [&](int r, int c) -> Mpz & { return M[(size_t)r * N + c]; };
    for (int i = 0; i < n; i++)
        for (int j = 0; j <= m; j++)
            mpz_set(at(i, i + j), f.c[m - j]);
    for (int i = 0; i < m; i++)
        for (int j = 0; j <= n; j++)
            mpz_set(at(n + i, i + j), g.c[n - j]);

    /* Bareiss fraction-free elimination; every division is exact */
    int sign = 1;
    Mpz prev(1), t;
    for (int k = 0; k < N; k++) {
        if (at(k, k).sign() == 0) {
            int r = k + 1;
            while (r < N && at(r, k).sign() == 0)
                r++;
            if (r == N) {
                mpz_set_ui(res, 0);
                return;
            }
            for (int c = 0; c < N; c++)
                mpz_swap(at(k, c), at(r, c));
            sign = -sign;
        }
        for (int i = k + 1; i < N; i++) {
            for (int j = k + 1; j < N; j++) {
                mpz_mul(t, at(i, j), at(k, k));
                mpz_submul(t, at(i, k), at(k, j));
                mpz_divexact(at(i, j), t, prev);
            }
            mpz_set_ui(at(i, k), 0);
        }
        mpz_set(prev, at(k, k));
    }
    mpz_set(res, at(N - 1, N - 1));
    if (sign < 0)
        mpz_neg(res, res);
}

void zpoly_discriminant(Mpz &res, const ZPoly &f)
{
    zpoly_resultant(res, f, zpoly_derivative(f));
    mpz_divexact(res, res, f.lc());
}

void zpoly_rotate(ZPoly &out, const ZPoly &f, const ZPoly &g, mpz_srcptr k, int i)
{
    out = f;
    if ((int)out.c.size() < i + g.deg() + 1)
        out.c.resize((size_t)i + g.deg() + 1);
    for (int j = 0; j <= g.deg(); j++)
        mpz_addmul(out.c[i + j], k, g.c[j]);
    out.normalize();
}

void zpoly_translate(ZPoly &out, const ZPoly &f, mpz_srcptr t)
{
    /* Horner's rule in Z[x]: out = (((f_d)(x + t) + f_{d-1})(x + t) + ...) */
    out = f;
    const int d = f.deg();
    for (int i = d - 1; i >= 0; i--)
        for (int j = i; j < d; j++)
            mpz_addmul(out.c[j], out.c[j + 1], t);
}

static_assert(sizeof(mp_limb_t) == 8 && sizeof(unsigned long) == 8, "64-bit GMP limbs and longs");

void mpz_set_u128(mpz_ptr z, unsigned __int128 x)
{
    /* one call when the high word is 0 (every special-q below 2^32) */
    if (!(x >> 64)) {
        mpz_set_ui(z, (unsigned long)(uint64_t)x);
        return;
    }
    mpz_set_ui(z, (unsigned long)(uint64_t)(x >> 64));
    mpz_mul_2exp(z, z, 64);
    mpz_add_ui(z, z, (unsigned long)(uint64_t)x);
}

unsigned __int128 mpz_get_u128(mpz_srcptr z)
{
    /* a value outside [0, 2^128) would lose its sign or high limbs */
    if (mpz_sgn(z) < 0 || mpz_sizeinbase(z, 2) > 128)
        throw std::range_error("mpz_get_u128: the value is negative or 2^128 or more");
    return (unsigned __int128)mpz_getlimbn(z, 1) << 64 | (unsigned __int128)mpz_getlimbn(z, 0);
}

} // namespace ps

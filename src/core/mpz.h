/* A minimal RAII wrapper around mpz_t, and integer polynomials with mpz
 * coefficients. Host only. */
#pragma once

#include <cstdint>
#include <gmp.h>

#include <string>
#include <vector>

namespace ps {

class Mpz {
  public:
    Mpz() { mpz_init(v_); }
    explicit Mpz(long x) { mpz_init_set_si(v_, x); }
    explicit Mpz(mpz_srcptr x) { mpz_init_set(v_, x); }
    Mpz(const Mpz &o) { mpz_init_set(v_, o.v_); }
    Mpz(Mpz &&o) noexcept
    {
        mpz_init(v_);
        mpz_swap(v_, o.v_);
    }
    Mpz &operator=(const Mpz &o)
    {
        mpz_set(v_, o.v_);
        return *this;
    }
    Mpz &operator=(Mpz &&o) noexcept
    {
        mpz_swap(v_, o.v_);
        return *this;
    }
    ~Mpz() { mpz_clear(v_); }

    mpz_ptr get() { return v_; }
    mpz_srcptr get() const { return v_; }
    operator mpz_ptr() { return v_; }
    operator mpz_srcptr() const { return v_; }

    int sign() const { return mpz_sgn(v_); }
    std::string str() const;
    /* parse a decimal integer (optional sign); false if it isn't one */
    bool set_str(const std::string &s);

  private:
    mpz_t v_;
};

/* Integer polynomial c[0] + c[1] x + ... + c[deg] x^deg. normalize() keeps c[deg]
 * nonzero; the zero polynomial has deg() == -1. */
struct ZPoly {
    std::vector<Mpz> c;

    int deg() const { return (int)c.size() - 1; }
    void normalize();
    const Mpz &lc() const { return c.back(); }
};

/* content (nonnegative gcd of the coefficients) */
void zpoly_content(Mpz &res, const ZPoly &f);
/* f' */
ZPoly zpoly_derivative(const ZPoly &f);
/* Res(f, g), exactly (fraction-free elimination of the Sylvester matrix) */
void zpoly_resultant(Mpz &res, const ZPoly &f, const ZPoly &g);
/* Res(f, f')/lc(f), as CADO's mpz_poly_discriminant (sign is irrelevant to callers) */
void zpoly_discriminant(Mpz &res, const ZPoly &f);
/* f + k x^i g (CADO's mpz_poly_rotation) */
void zpoly_rotate(ZPoly &out, const ZPoly &f, const ZPoly &g, mpz_srcptr k, int i);
/* f(x + t), exactly (CADO's mpz_poly_translation) */
void zpoly_translate(ZPoly &out, const ZPoly &f, mpz_srcptr t);

/* a 128-bit unsigned integer to and from GMP (stage 1's special-q above 2^32: q^2 and
   the roots mod q^2). GMP limbs and longs are 64-bit here, as the static_assert in
   mpz.cpp checks. */
void mpz_set_u128(mpz_ptr z, unsigned __int128 x);
unsigned __int128 mpz_get_u128(mpz_srcptr z); /* z in [0, 2^128); std::range_error otherwise */

} // namespace ps

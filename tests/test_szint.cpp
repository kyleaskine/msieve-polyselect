// sopt/szint.h against GMP: every operation the device LLL uses, on random values of
// every width (zero, one limb, full width, runs of 0 and 0xffffffff limbs), with the
// outputs that may alias inputs aliased, and overflow exactly at the width limit.

#include <gmp.h>

#include <cstdio>
#include <random>

#include "check.h"
#include "sopt/szint.h"

using namespace ps;
using namespace ps::dev;

namespace {

std::mt19937_64 rng(20261110);

template <int L> void to_mpz(mpz_t r, const SzInt<L> &a)
{
    mpz_import(r, sz::iabs(a.sz), -1, sizeof(uint32_t), 0, 0, a.d);
    if (a.sz < 0)
        mpz_neg(r, r);
}

/* false if |x| needs more than L limbs */
template <int L> bool from_mpz(SzInt<L> &r, const mpz_t x)
{
    const size_t n = (mpz_sizeinbase(x, 2) + 31) / 32;
    if (mpz_sgn(x) != 0 && n > (size_t)L)
        return false;
    size_t count = 0;
    for (int i = 0; i < L; i++)
        r.d[i] = 0xdeadbeef; /* garbage above the size, which nothing may read */
    mpz_export(r.d, &count, -1, sizeof(uint32_t), 0, 0, x);
    r.sz = mpz_sgn(x) < 0 ? -(int)count : (int)count;
    return true;
}

template <int L> bool same(const SzInt<L> &a, const mpz_t want)
{
    const int n = sz::iabs(a.sz);
    if (n > 0 && a.d[n - 1] == 0)
        return false; /* not normalized */
    mpz_t got;
    mpz_init(got);
    to_mpz(got, a);
    const bool ok = mpz_cmp(got, want) == 0;
    mpz_clear(got);
    return ok;
}

/* a random value of 0..L limbs, often with runs of all-zero or all-one limbs */
void random_mpz(mpz_t r, int L)
{
    const int n = (int)(rng() % (L + 1));
    mpz_set_ui(r, 0);
    const int style = (int)(rng() % 4);
    for (int i = 0; i < n; i++) {
        uint32_t limb = (uint32_t)rng();
        if (style == 1)
            limb = rng() % 2 ? 0 : 0xffffffffu;
        else if (style == 2 && i + 1 < n)
            limb = rng() % 3 ? limb : 0;
        if (i + 1 == n && limb == 0)
            limb = 1;
        mpz_mul_2exp(r, r, 32);
        mpz_add_ui(r, r, limb);
    }
    if (rng() % 2)
        mpz_neg(r, r);
}

template <int L> int run(int iters)
{
    mpz_t a, b, c, want, want2, lim;
    mpz_inits(a, b, c, want, want2, lim, nullptr);
    mpz_ui_pow_ui(lim, 2, 32 * L); /* magnitudes must be below this */
    auto fits = [&](const mpz_t x) { return mpz_cmpabs(x, lim) < 0; };
    int bad = 0;
    auto fail = [&](const char *what) {
        if (bad++ < 10)
            gmp_fprintf(stderr, "L=%d %s: a=%Zd b=%Zd\n", L, what, a, b);
    };
    SzInt<L> A, B, R, Q;
    for (int it = 0; it < iters; it++) {
        random_mpz(a, L);
        random_mpz(b, L);
        if (it % 7 == 0)
            mpz_set(b, a); /* equal magnitudes: subtraction to zero */
        if (it % 11 == 0)
            mpz_neg(b, a);
        from_mpz(A, a);
        from_mpz(B, b);

        /* add and sub, into a fresh output and in place on either side */
        for (int op = 0; op < 2; op++) {
            op ? mpz_sub(want, a, b) : mpz_add(want, a, b);
            for (int alias = 0; alias < 3; alias++) {
                SzInt<L> X = A, Y = B;
                SzInt<L> &out = alias == 0 ? R : alias == 1 ? X : Y;
                const bool ok = op ? sz::sub(out, X, Y) : sz::add(out, X, Y);
                if (ok != fits(want) || (ok && !same(out, want)))
                    fail(op ? "sub" : "add");
            }
        }
        /* cmp, sgn, neg, twice, inc, set, exchange */
        if (sz::cmp(A, B) != (mpz_cmp(a, b) > 0) - (mpz_cmp(a, b) < 0) || sz::sgn(A) != mpz_sgn(a))
            fail("cmp/sgn");
        {
            SzInt<L> X = A;
            mpz_neg(want, a);
            if (!sz::neg(X, X) || !same(X, want))
                fail("neg");
            X = A;
            mpz_mul_2exp(want, a, 1);
            const bool ok = sz::twice(X, X);
            if (ok != fits(want) || (ok && !same(X, want)))
                fail("twice");
            X = A;
            mpz_add_ui(want, a, 1);
            const bool ok2 = sz::inc(X);
            if (ok2 != fits(want) || (ok2 && !same(X, want)))
                fail("inc");
            SzInt<L> Y = B;
            X = A;
            sz::exchange(X, Y);
            if (!same(X, b) || !same(Y, a))
                fail("exchange");
            sz::set(X, A);
            if (!same(X, a))
                fail("set");
        }
        /* mul, including products right at the width limit */
        mpz_mul(want, a, b);
        {
            const bool ok = sz::mul(R, A, B);
            if (ok != fits(want) || (ok && !same(R, want)))
                fail("mul");
        }
        /* div_exact: a b / b exactly, and a / b when it isn't exact */
        if (mpz_sgn(b) != 0) {
            mpz_tdiv_q_2exp(c, a, 32 * (L / 2)); /* keep c b within L limbs, mostly */
            mpz_mul(want, c, b);
            if (fits(want)) {
                SzInt<L> P;
                from_mpz(P, want);
                if (!sz::div_exact(Q, P, B) || !same(Q, c))
                    fail("div_exact");
            }
            mpz_fdiv_qr(want, want2, a, b);
            const bool exact = mpz_sgn(want2) == 0;
            if (sz::div_exact(Q, A, B) != exact || (exact && !same(Q, want)))
                fail("div_exact (maybe inexact)");
            SzInt<L> Rm;
            const bool ok = sz::divmod_floor(Q, Rm, A, B);
            if (ok != fits(want) || (ok && (!same(Q, want) || !same(Rm, want2))))
                fail("divmod_floor");
        } else if (sz::div_exact(Q, A, B)) {
            fail("div_exact by 0");
        }
        /* conversion to and from the two's-complement Int<L> */
        {
            Int<L> I;
            mpz_ui_pow_ui(c, 2, 32 * L - 1); /* Int<L> holds -c .. c-1 */
            const bool fits_int = mpz_cmpabs(a, c) < 0 || (mpz_sgn(a) < 0 && mpz_cmpabs(a, c) == 0);
            const bool ok = sz::to_int(I, A);
            SzInt<L> X;
            if (ok != fits_int)
                fail("to_int");
            if (ok) {
                sz::from_int(X, I);
                if (!same(X, a))
                    fail("from_int");
            }
        }
    }
    /* the extremes: 2^(32L) - 1 and -(2^(32L) - 1) */
    mpz_sub_ui(a, lim, 1);
    from_mpz(A, a);
    sz::set_one(B);
    if (sz::add(R, A, B) || !sz::sub(R, A, B) || sz::inc(A))
        fail("extremes"); /* (a failed operation leaves its output undefined) */
    mpz_neg(a, a);
    from_mpz(A, a);
    if (sz::sub(R, A, B) || !sz::add(R, A, B))
        fail("extremes, negative");
    mpz_clears(a, b, c, want, want2, lim, nullptr);
    printf("szint L=%d: %d random cases, %d failures\n", L, iters, bad);
    return bad;
}

} // namespace

int main()
{
    CHECK(run<1>(20000) == 0);
    CHECK(run<2>(20000) == 0);
    CHECK(run<5>(20000) == 0);
    CHECK(run<16>(5000) == 0);
    CHECK(run<128>(1000) == 0);
    return check_done("test_szint");
}

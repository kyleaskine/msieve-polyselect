#include "score/realroots.h"

#include <vector>

namespace ps {

namespace {

/* A positive multiple of the remainder of A by B (deg B >= 0), by pseudo-division:
 * each step scales the running remainder by lc(B), so the result is lc(B)^steps times
 * the true remainder; its sign is corrected and its content divided out, which keeps
 * the Sturm sign sequence and the numbers small. */
ZPoly positive_remainder(const ZPoly &A, const ZPoly &B)
{
    ZPoly R = A;
    const int db = B.deg();
    int steps = 0;
    Mpz t;
    while (R.deg() >= db && R.deg() >= 0) {
        const int shift = R.deg() - db;
        const Mpz lr = R.lc();
        for (int i = 0; i <= R.deg(); i++)
            mpz_mul(R.c[i], R.c[i], B.lc());
        for (int j = 0; j <= db; j++) {
            mpz_mul(t, lr, B.c[j]);
            mpz_sub(R.c[shift + j], R.c[shift + j], t);
        }
        R.normalize();
        steps++;
    }
    if (B.lc().sign() < 0 && (steps & 1))
        for (Mpz &c : R.c)
            mpz_neg(c, c);
    Mpz g;
    zpoly_content(g, R);
    if (g.sign() > 0)
        for (Mpz &c : R.c)
            mpz_divexact(c, c, g);
    return R;
}

} // namespace

int number_of_real_roots(const ZPoly &f)
{
    if (f.deg() <= 0)
        return 0;
    /* Sturm sequence P0 = f, P1 = f', P(k+1) = -rem(P(k-1), P(k)) up to positive scale */
    std::vector<ZPoly> seq{f, zpoly_derivative(f)};
    while (seq.back().deg() > 0) {
        ZPoly r = positive_remainder(seq[seq.size() - 2], seq.back());
        if (r.deg() < 0)
            break;
        for (Mpz &c : r.c)
            mpz_neg(c, c);
        seq.push_back(r);
    }
    if (seq.back().deg() > 0)
        throw NotSquarefreeError("number_of_real_roots: polynomial has a repeated root");
    int at_plus = 0, at_minus = 0, prev_plus = 0, prev_minus = 0;
    for (const ZPoly &p : seq) {
        const int s = p.lc().sign();
        const int s_minus = (p.deg() & 1) ? -s : s;
        if (prev_plus && s != prev_plus)
            at_plus++;
        if (prev_minus && s_minus != prev_minus)
            at_minus++;
        prev_plus = s;
        prev_minus = s_minus;
    }
    return at_minus - at_plus;
}

} // namespace ps

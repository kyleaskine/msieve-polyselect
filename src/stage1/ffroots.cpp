/* Port of msieve's gnfs/ffpoly.c root finder (public domain, Jason Papadopoulos): the
 * polynomial arithmetic mod p, the modular exponentiation of (x + s), and Cantor-
 * Zassenhaus splitting with s = 0, 1, 2, ... (Bob Silverman's arrangement). msieve's
 * x86 assembly multiply-accumulates compute the values of its portable C, used here. */
#include "stage1/ffroots.h"

#include <cstring>

#include "stage1/arith.h"

namespace ps { namespace s1 {

namespace {

const int kCoeffs = kFFMaxDegree + 1;

struct FFPoly {
    uint32_t coef[2 * kFFMaxDegree + 1];
    uint32_t degree;
};

void fix_degree(FFPoly &op)
{
    int i = (int)op.degree;
    while (i > 0 && op.coef[i] == 0)
        i--;
    op.degree = (uint32_t)i;
}

void make_monic(FFPoly &res, const FFPoly &a, uint32_t p)
{
    const uint32_t d = a.degree;
    uint32_t msw = a.coef[d];
    if (msw != 1) {
        msw = modinv(msw, p);
        res.degree = d;
        res.coef[d] = 1;
        for (uint32_t i = 0; i < d; i++)
            res.coef[i] = modmul(msw, a.coef[i], p);
    } else {
        res = a;
    }
}

/* res = op mod _mod */
void poly_mod(FFPoly &res, const FFPoly &op, const FFPoly &_mod, uint32_t p)
{
    if (_mod.degree == 0) {
        memset(&res, 0, sizeof res);
        return;
    }
    FFPoly tmp = op, mod;
    make_monic(mod, _mod, p);
    while (tmp.degree >= mod.degree) {
        const uint32_t msw = tmp.coef[tmp.degree];
        tmp.coef[tmp.degree] = 0;
        for (int i = (int)mod.degree - 1; i >= 0; i--) {
            const uint32_t c = modmul(msw, mod.coef[i], p);
            const uint32_t j = tmp.degree - (mod.degree - (uint32_t)i);
            tmp.coef[j] = modsub(tmp.coef[j], c, p);
        }
        fix_degree(tmp);
    }
    res = tmp;
}

/* (a b + c - q m) mod p, for a, b, c, q, m < p */
inline uint32_t mul_mac(uint32_t a, uint32_t b, uint32_t c, uint32_t q, uint32_t m, uint32_t p, uint64_t psq)
{
    uint64_t ans = (uint64_t)a * b + c;
    const uint64_t tmp = (uint64_t)q * m;
    ans = ans - tmp + (tmp > ans ? psq : 0);
    return mod64(ans, p);
}

/* (a b + c - q m) mod psq, c < psq */
inline uint64_t sqr_mac(uint32_t a, uint32_t b, uint64_t c, uint32_t q, uint32_t m, uint64_t psq)
{
    uint64_t ans = (uint64_t)a * b;
    uint64_t tmp = psq - c;
    ans = ans - tmp + (tmp > ans ? psq : 0);
    tmp = (uint64_t)q * m;
    ans = ans - tmp + (tmp > ans ? psq : 0);
    return ans;
}

inline uint64_t sqr_mac0(uint32_t a, uint32_t b, uint32_t q, uint32_t m, uint64_t psq)
{
    uint64_t ans = (uint64_t)a * b;
    const uint64_t tmp = (uint64_t)q * m;
    ans = ans - tmp + (tmp > ans ? psq : 0);
    return ans;
}

/* buf: OP1 at [0, kCoeffs), the monic modulus at [kCoeffs, 2 kCoeffs) */
#define OP1(i) buf[i]
#define MOD(i) buf[kCoeffs + (i)]

/* OP1 = OP1 (x + shift) mod MOD, both of degree dm */
void expo_modmul(uint32_t *buf, uint32_t dm, uint32_t shift, uint32_t p, uint64_t psq)
{
    const uint32_t q = OP1(dm - 1);
    for (int k = (int)dm - 1; k >= 1; k--)
        OP1(k) = mul_mac(OP1(k), shift, OP1(k - 1), q, MOD(k), p, psq);
    OP1(0) = mul_mac(OP1(0), shift, 0, q, MOD(0), p, psq);
}

/* OP1 = OP1^2 mod MOD */
void expo_square(uint32_t *buf, uint32_t dm, uint32_t p, uint64_t psq)
{
    uint64_t acc[kCoeffs];
    for (uint32_t i = 0; i < dm; i++)
        acc[i] = (uint64_t)OP1(i) * OP1(dm - 1);
    for (int i = (int)dm - 2; i >= 0; i--) {
        const uint32_t q = mod64(acc[dm - 1], p);
        for (int k = (int)dm - 1; k >= 1; k--)
            acc[k] = sqr_mac(OP1(k), OP1(i), acc[k - 1], q, MOD(k), psq);
        acc[0] = sqr_mac0(OP1(0), OP1(i), q, MOD(0), psq);
    }
    for (uint32_t i = 0; i < dm; i++)
        OP1(i) = mod64(acc[i], p);
}

/* res = (x + shift)^n mod mod, n > 0, left-to-right binary exponentiation */
void xpow(FFPoly &res, uint32_t shift, uint32_t n, const FFPoly &mod, uint32_t p)
{
    FFPoly modnorm;
    uint32_t buf[2 * kCoeffs] = {0};
    make_monic(modnorm, mod, p);
    const uint32_t d = modnorm.degree;
    OP1(0) = shift;
    OP1(1) = 1;
    for (uint32_t i = 0; i <= d; i++)
        MOD(i) = modnorm.coef[i];
    uint32_t msw = 0x80000000u;
    while (!(n & msw))
        msw >>= 1;
    msw >>= 1;
    const uint64_t psq = (uint64_t)p * p;
    while (msw) {
        expo_square(buf, d, p, psq);
        if (n & msw)
            expo_modmul(buf, d, shift, p, psq);
        msw >>= 1;
    }
    res.degree = d;
    for (uint32_t i = 0; i <= d; i++)
        res.coef[i] = OP1(i);
    fix_degree(res);
}

#undef OP1
#undef MOD

void gcd(FFPoly &g_in, const FFPoly &h_in, uint32_t p)
{
    FFPoly g, h;
    if (g_in.degree > h_in.degree) {
        g = g_in;
        h = h_in;
    } else {
        h = g_in;
        g = h_in;
    }
    while (h.degree > 0 || h.coef[h.degree]) {
        FFPoly r;
        poly_mod(r, g, h, p);
        g = h;
        h = r;
    }
    if (g.degree == 0)
        g.coef[0] = 1;
    g_in = g;
}

/* the roots of f, which splits completely into distinct linear factors */
void zeros_rec(uint32_t *zeros, uint32_t shift, uint32_t &num_zeros, const FFPoly &f, uint32_t p)
{
    if (f.degree == 1) {
        uint32_t w = f.coef[1];
        if (w != 1) {
            w = modinv(w, p);
            zeros[num_zeros++] = modmul(p - f.coef[0], w, p);
        } else {
            zeros[num_zeros++] = f.coef[0] == 0 ? 0 : p - f.coef[0];
        }
        return;
    }
    if (f.degree == 2) {
        uint32_t d = modmul(f.coef[0], f.coef[2], p);
        uint32_t root1 = p - f.coef[1];
        uint32_t root2 = root1;
        const uint32_t ainv = modinv(modadd(f.coef[2], f.coef[2], p), p);
        d = modsub(modmul(f.coef[1], f.coef[1], p), modmul(4, d, p), p);
        d = modsqrt(d, p);
        root1 = modadd(root1, d, p);
        root2 = modsub(root2, d, p);
        zeros[num_zeros++] = modmul(root1, ainv, p);
        zeros[num_zeros++] = modmul(root2, ainv, p);
        return;
    }

    /* gcd((x + s)^((p-1)/2) - 1, f) for s = shift, shift + 1, ... until it splits f */
    FFPoly g{}, xp{};
    while (shift < p) {
        xpow(xp, shift, (p - 1) / 2, f, p);
        g = xp;
        g.coef[0] = modsub(g.coef[0], 1, p);
        fix_degree(g);
        gcd(g, f, p);
        if (g.degree > 0 && g.degree < f.degree)
            break;
        shift++;
    }
    const uint32_t degree1 = g.degree;
    zeros_rec(zeros, shift + 1, num_zeros, g, p);

    g = xp;
    g.coef[0] = modadd(g.coef[0], 1, p);
    fix_degree(g);
    gcd(g, f, p);
    const uint32_t degree2 = g.degree;
    if (degree2 > 0)
        zeros_rec(zeros, shift + 1, num_zeros, g, p);
    if (degree1 + degree2 < f.degree)
        zeros[num_zeros++] = shift == 0 ? 0 : p - shift;
}

} // namespace

uint32_t roots_mod_p(uint32_t *zeros, const uint32_t *coef, int degree, uint32_t p)
{
    FFPoly f;
    memset(&f, 0, sizeof f);
    f.degree = (uint32_t)degree;
    for (int i = 0; i <= degree; i++)
        f.coef[i] = coef[i];
    fix_degree(f);
    if (f.degree == 0)
        return 0;

    uint32_t num_zeros = 0;
    if (f.coef[0] == 0) {
        uint32_t i = 1;
        for (; i <= f.degree; i++)
            if (f.coef[i])
                break;
        const uint32_t j = i;
        for (; i <= f.degree; i++)
            f.coef[i - j] = f.coef[i];
        f.degree = i - j - 1;
        zeros[num_zeros++] = 0;
    }
    if (f.degree == 0)
        return num_zeros;
    if (f.degree == 1) {
        uint32_t w = f.coef[1];
        if (w != 1) {
            w = modinv(w, p);
            zeros[num_zeros++] = modmul(p - f.coef[0], w, p);
        } else {
            zeros[num_zeros++] = f.coef[0] == 0 ? 0 : p - f.coef[0];
        }
        return num_zeros;
    }
    if (p == 2) {
        uint32_t parity = 0;
        for (uint32_t i = 0; i <= f.degree; i++)
            parity ^= f.coef[i];
        if (parity == 0)
            zeros[num_zeros++] = 1;
        return num_zeros;
    }

    /* g = gcd(f, x^(p-1) - 1), the product of f's distinct linear factors */
    FFPoly g;
    xpow(g, 0, p - 1, f, p);
    g.coef[0] = modsub(g.coef[0], 1, p);
    fix_degree(g);
    gcd(g, f, p);
    if (g.degree < 1)
        return num_zeros + g.degree;
    zeros_rec(zeros, 0, num_zeros, g, p);
    return num_zeros;
}

}} // namespace ps::s1

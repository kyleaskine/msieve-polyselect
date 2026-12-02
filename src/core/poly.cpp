#include "core/poly.h"
#include "core/diagnostic.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include <gmp.h>

namespace ps {

namespace {

std::string trim(const std::string &s)
{
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r'))
        a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r'))
        b--;
    return s.substr(a, b - a);
}

/* "c3" -> 3, "Y1" -> 1 with letter 'Y'; -1 if key isn't <letter><digits> */
int coeff_index(const std::string &key, char letter)
{
    if (key.size() < 2 || key[0] != letter)
        return -1;
    for (size_t i = 1; i < key.size(); i++)
        if (key[i] < '0' || key[i] > '9')
            return -1;
    return atoi(key.c_str() + 1);
}

/* cado_poly_set_plist's content division, with its warning */
void divide_content_cado(ZPoly &f, int side)
{
    Mpz c;
    zpoly_content(c, f);
    if (mpz_cmp_ui(c.get(), 1) == 0)
        return;
    diagnostic("# Warning: the polynomial on side %d has non-trivial content (gcd of coeffs = %s).\n"
               "# Dividing it out, as CADO's cado_poly_set_plist does.\n",
               side, c.str().c_str());
    for (Mpz &x : f.c)
        mpz_divexact(x, x, c);
}

} // namespace

int read_poly_block(std::istream &in, PolyPair &p, std::string &err, ReadMode mode)
{
    const bool cado = mode == ReadMode::Cado;
    p = PolyPair();
    bool any = false;
    bool seen_y[2] = {false, false}, seen_c[MAX_DEGREE_F + 1] = {};
    std::string line;
    while (std::getline(in, line)) {
        const std::string t = trim(line);
        if (t.empty()) {
            if (any)
                break;
            continue;
        }
        if (t[0] == '#')
            continue;
        size_t sep = t.find(':');
        if (cado) {
            const size_t eq = t.find('=');
            if (eq != std::string::npos && (sep == std::string::npos || eq < sep))
                sep = eq;
        }
        if (sep == std::string::npos) {
            err = "not a 'key: value' line: " + t;
            return -1;
        }
        const std::string key = trim(t.substr(0, sep)), value = trim(t.substr(sep + 1));
        any = true;
        if (key == "skew") {
            if (p.has_skew && !cado) {
                err = "repeated skew";
                return -1;
            }
            errno = 0;
            char *end;
            const double s = strtod(value.c_str(), &end);
            if (errno || end == value.c_str() || *end) {
                err = "bad skew: " + value;
                return -1;
            }
            p.skew = s;
            p.has_skew = true;
            continue;
        }
        if (cado && key.rfind("poly", 0) == 0) {
            err = "the poly<i>= format is not supported: " + key;
            return -1;
        }
        int ci = coeff_index(key, 'c');
        if (ci < 0 && cado)
            ci = coeff_index(key, 'X');
        const int yi = coeff_index(key, 'Y');
        const bool is_n = key == "n" || (cado && key == "N");
        if (!is_n && ci < 0 && yi < 0) {
            if (cado)
                continue; /* CADO ignores keys it doesn't use */
            err = "unknown key: " + key;
            return -1;
        }
        if (ci > MAX_DEGREE_F || yi > 1) {
            err = "coefficient beyond the supported degree: " + key;
            return -1;
        }
        Mpz v;
        if (!v.set_str(value)) {
            err = "bad integer for " + key + ": " + value;
            return -1;
        }
        if (is_n) {
            if (p.has_n && !cado) {
                err = "repeated n";
                return -1;
            }
            p.n = v;
            p.has_n = true;
        } else if (yi >= 0) {
            if (seen_y[yi] && !cado) {
                err = "repeated " + key;
                return -1;
            }
            seen_y[yi] = true;
            if ((int)p.g.c.size() < 2)
                p.g.c.resize(2);
            p.g.c[yi] = v;
        } else {
            if (seen_c[ci] && !cado) {
                err = "repeated " + key;
                return -1;
            }
            seen_c[ci] = true;
            if ((int)p.f.c.size() < ci + 1)
                p.f.c.resize((size_t)ci + 1);
            p.f.c[ci] = v;
            if (ci > p.declared_deg)
                p.declared_deg = ci;
        }
    }
    if (!any)
        return 0;
    if (!cado) {
        if (!seen_y[0] || !seen_y[1]) {
            err = "missing Y0 or Y1";
            return -1;
        }
        for (int i = 0; i <= p.declared_deg; i++)
            if (!seen_c[i]) {
                err = "missing c" + std::to_string(i);
                return -1;
            }
    }
    p.f.normalize();
    p.g.normalize();
    if (cado && !p.has_n) {
        err = "no value for N (cado_poly_set_plist)";
        return -1;
    }
    if (p.f.deg() < 2 || p.g.deg() != 1) {
        err = "need deg f >= 2 and a linear g";
        return -1;
    }
    if (cado) {
        divide_content_cado(p.g, 0);
        divide_content_cado(p.f, 1);
        if (!resultant_divisible(p)) {
            err = "polynomial file is inconsistent: n does not divide the resultant";
            return -1;
        }
    }
    return 1;
}

void print_cado_poly(FILE *out, const PolyPair &p)
{
    gmp_fprintf(out, "n: %Zd\n", p.n.get());
    for (int i = 0; i <= p.g.deg(); i++)
        gmp_fprintf(out, "Y%d: %Zd\n", i, p.g.c[i].get());
    for (int i = 0; i <= p.f.deg(); i++)
        gmp_fprintf(out, "c%d: %Zd\n", i, p.f.c[i].get());
    fprintf(out, "skew: %1.3f\n", p.skew);
}

bool resultant_divisible(const PolyPair &p)
{
    Mpz r;
    zpoly_resultant(r, p.f, p.g);
    return r.sign() != 0 && p.has_n && p.n.sign() != 0 && mpz_divisible_p(r, p.n);
}

void translate_pair(PolyPair &p, mpz_srcptr t)
{
    ZPoly f, g;
    zpoly_translate(f, p.f, t);
    zpoly_translate(g, p.g, t);
    p.f = f;
    p.g = g;
}

DPoly dpoly_from(const ZPoly &f)
{
    if (f.deg() >= DP_MAX)
        throw std::length_error("dpoly_from: degree " + std::to_string(f.deg()) +
                                " exceeds DPoly's capacity");
    DPoly p;
    p.deg = f.deg();
    for (int i = 0; i <= f.deg(); i++)
        p.c[i] = mpz_get_d(f.c[i]);
    return p;
}

} // namespace ps

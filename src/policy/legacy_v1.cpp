#include "policy/legacy_v1.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ps {

std::string py_float_repr(double x)
{
    if (std::isnan(x))
        return "nan";
    if (std::isinf(x))
        return x < 0 ? "-inf" : "inf";
    /* the shortest digits that round-trip, closest to x on ties (what Python's
     * dtoa mode 0 produces), e.g. "-1.25e+07" */
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::scientific);
    const std::string sci(buf, res.ptr);
    const size_t e = sci.find('e');
    std::string mant = sci.substr(0, e);
    const int exp10 = atoi(sci.c_str() + e + 1);
    std::string sign;
    if (mant[0] == '-') {
        sign = "-";
        mant.erase(0, 1);
    }
    std::string digits;
    for (char c : mant)
        if (c != '.')
            digits += c;
    /* Python's format_float_short, type 'r': value = 0.DIGITS x 10^decpt; exponential
     * notation iff decpt <= -4 or decpt > 16 */
    const int decpt = exp10 + 1;
    const int nd = (int)digits.size();
    if (decpt <= -4 || decpt > 16) {
        std::string out = sign + digits.substr(0, 1);
        if (nd > 1)
            out += "." + digits.substr(1);
        char ebuf[16];
        snprintf(ebuf, sizeof ebuf, "e%+.02d", exp10);
        return out + ebuf;
    }
    if (decpt <= 0)
        return sign + "0." + std::string(-decpt, '0') + digits;
    if (decpt >= nd)
        return sign + digits + std::string(decpt - nd, '0') + ".0";
    return sign + digits.substr(0, decpt) + "." + digits.substr(decpt);
}

std::string cado_poly_text(const PolyPair &p, bool with_skew)
{
    std::string out;
    if (p.has_n)
        out += "n: " + p.n.str() + "\n";
    out += "Y0: " + p.g.c[0].str() + "\n";
    out += "Y1: " + p.g.c[1].str() + "\n";
    /* Python's polyfmt.degree counts the cN keys, including zero leading ones */
    const int d = std::max(p.declared_deg, p.f.deg());
    for (int i = 0; i <= d; i++)
        out += "c" + std::to_string(i) + ": " + (i <= p.f.deg() ? p.f.c[i].str() : "0") + "\n";
    if (with_skew)
        out += "skew: " + py_float_repr(p.skew) + "\n";
    return out;
}

std::string msieve_ms_line(const PolyPair &p, double proj, double exp_E)
{
    std::string out;
    const int d = std::max(p.declared_deg, p.f.deg());
    for (int i = d; i >= 0; i--)
        out += (i <= p.f.deg() ? p.f.c[i].str() : "0") + " ";
    char buf[96];
    snprintf(buf, sizeof buf, "%.2f %.2f 0", proj, exp_E);
    return out + p.g.c[1].str() + " " + p.g.c[0].str() + " " + buf;
}

Mpz normalize_content(PolyPair &p)
{
    Mpz content, g;
    zpoly_content(content, p.f);
    if (content.sign() == 0)
        throw std::runtime_error("polynomial content is zero");
    /* normalize_row: "invalid polynomial or mixed input n" if n is missing or <= 1 */
    if (!p.has_n || mpz_cmp_ui(p.n.get(), 1) <= 0)
        throw std::runtime_error("invalid polynomial or mixed input n");
    mpz_gcd(g, content, p.n);
    if (mpz_cmp_ui(g.get(), 1) != 0)
        throw std::runtime_error("polynomial content is zero or shares a factor with N");
    if (mpz_cmp_ui(content.get(), 1) != 0)
        for (Mpz &c : p.f.c)
            mpz_divexact(c, c, content);
    return content;
}

} // namespace ps

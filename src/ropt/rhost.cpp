/* Host helpers of the root optimization (ropt/rhost.h). */
#include "ropt/rhost.h"

#include <fstream>
#include <iomanip>
#include <set>

#include "score/alpha.h"
#include "sopt/gmp_bridge.h"

namespace ps { namespace ropt {

template <int L> bool rs_size_poly(RsizePoly<L> &R, const PolyPair &P)
{
    bool ok = P.f.deg() == RS_DEG && P.g.deg() == 1;
    for (int i = 0; i <= RS_DEG && ok; i++)
        ok = dev::from_mpz(R.f[i], P.f.c[i]);
    return ok && dev::from_mpz(R.g[0], P.g.c[0]) && dev::from_mpz(R.g[1], P.g.c[1]);
}
template bool rs_size_poly<RS_LP>(RsizePoly<RS_LP> &, const PolyPair &);

ZPoly rs_rotated(const PolyPair &seed, int64_t u, int64_t v)
{
    ZPoly f;
    zpoly_rotate(f, seed.f, seed.g, Mpz((long)u), 1);
    zpoly_rotate(f, f, seed.g, Mpz((long)v), 0);
    return f;
}

namespace {

/* f divided by its content c (left as is if c is 0 or 1) */
void divide_content(ZPoly &f, Mpz &c)
{
    zpoly_content(c, f);
    if (mpz_cmp_ui(c.get(), 1) > 0)
        for (Mpz &x : f.c)
            mpz_divexact(x, x, c);
}

} // namespace

void rs_written_poly(PolyPair &out, const PolyPair &seed, int64_t u, int64_t v, int64_t t, unsigned long &content)
{
    out.n = seed.n;
    out.has_n = true;
    out.skew = 0;
    out.has_skew = false;
    out.declared_deg = -1;
    out.f = rs_rotated(seed, u, v);
    out.g = seed.g;
    Mpz c;
    divide_content(out.f, c); /* translation keeps the content */
    content = mpz_fits_ulong_p(c.get()) ? mpz_get_ui(c.get()) : 0;
    translate_pair(out, Mpz((long)t));
}

RsExact rs_exact_cell(const PolyPair &seed, const RsizePoly<RS_LP> &R, int64_t u, int64_t v, int64_t &t,
                      unsigned long bound)
{
    /* f + (u x + v) g, its content divided out as the written polynomial has it */
    ZPoly f = rs_rotated(seed, u, v);
    Mpz c;
    divide_content(f, c);
    const double log_content = c.sign() ? log(mpz_get_d(c.get())) : 0.0;
    double A;
    try {
        A = get_alpha(f, bound);
    } catch (const AlphaRecursionError &) {
        A = NAN; /* not square-free: no alpha. Anything else (a bad bound) propagates */
    }
    return {rs_size(R, u, v, t, 1 << 10) - log_content, A};
}

bool rs_pool_write(const std::string &path, const PolyPair &seed, double aw, const std::vector<RsCandidate> &cells,
                   size_t count)
{
    std::ofstream out(path);
    out << "S23_ROPT_POOL 1\n" << std::setprecision(17) << aw << ' ' << true << '\n';
    out << seed.n.str() << '\n' << seed.g.c[0].str() << '\n' << seed.g.c[1].str() << '\n';
    for (int i = 0; i < 6; i++)
        out << seed.f.c[i].str() << '\n';
    out << count << '\n';
    for (size_t i = 0; i < count; i++) {
        const RsCandidate &c = cells[i];
        out << c.h.u << ' ' << c.h.v << ' ' << c.h.score << ' ' << c.key << ' ' << c.L << ' ' << c.t << '\n';
    }
    out << "END\n";
    out.close();
    return !out.fail();
}

bool rs_pool_read(const std::string &path, const PolyPair &seed, double aw, std::vector<RsCandidate> &cells)
{
    std::ifstream in(path);
    std::string word;
    int version, projective;
    double weight;
    if (!(in >> word >> version >> weight >> projective) || word != "S23_ROPT_POOL" || version != 1 ||
        weight != aw || projective != 1)
        return false;
    auto integer = [&](const Mpz &z) {
        Mpz value;
        return (bool)(in >> word) && mpz_set_str(value, word.c_str(), 10) == 0 && mpz_cmp(value, z) == 0;
    };
    if (!integer(seed.n) || !integer(seed.g.c[0]) || !integer(seed.g.c[1]))
        return false;
    for (int i = 0; i < 6; i++)
        if (!integer(seed.f.c[i]))
            return false;
    size_t n;
    if (!(in >> n) || !n || n > (1u << 24))
        return false;
    std::vector<RsCandidate> loaded;
    std::set<std::pair<int64_t, int64_t>> seen;
    for (size_t i = 0; i < n; i++) {
        RsCandidate c{};
        if (!(in >> c.h.u >> c.h.v >> c.h.score >> c.key >> c.L >> c.t) || !std::isfinite(c.h.score) ||
            !std::isfinite(c.key) || !std::isfinite(c.L) || !seen.emplace(c.h.u, c.h.v).second)
            return false;
        c.A = NAN;
        loaded.push_back(c);
    }
    if (!(in >> word) || word != "END" || (in >> word))
        return false;
    cells = std::move(loaded);
    return true;
}

} } // namespace ps::ropt

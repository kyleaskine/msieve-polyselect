/* The host side of the fixed-width port that its CPU and GPU batch drivers
 * (sopt_batch.cpp, sopt_gpu.cu) share: taking a raw pair into fixed width, storing the
 * port's result, and redoing a polynomial on the exact path. Host only. */
#pragma once

#include <cstring>
#include <exception>
#include <string>

#include "core/poly.h"
#include "sopt/gmp_bridge.h"
#include "sopt/sopt.h"
#include "sopt/sopt_exact.h"
#include "sopt/sopt_skew.h"

namespace ps {

/* the raw pair in fixed width, with the LLL skew (sopt_skew.h); false if the port can't
 * take it: not degree DEG over a linear g, or a value wider than LP limbs */
template <int LP, int DEG> bool sopt_load(dev::SoptPoly<LP, DEG> &p, const PolyPair &r)
{
    memset(&p, 0, sizeof p);
    if (r.f.deg() != DEG || r.g.deg() != 1)
        return false;
    for (int i = 0; i <= DEG; i++)
        if (!dev::from_mpz(p.f[i], r.f.c[i]))
            return false;
    if (!dev::from_mpz(p.g[0], r.g.c[0]) || !dev::from_mpz(p.g[1], r.g.c[1]))
        return false;
    Mpz skew;
    sopt_skew_mpz(skew, r.g.c[0], r.f.c[DEG], DEG);
    return dev::from_mpz(p.skew, skew);
}

/* the port's optimized pair */
template <int LP, int DEG> void sopt_store(PolyPair &o, const dev::SoptPoly<LP, DEG> &p)
{
    o.f.c.assign(DEG + 1, Mpz());
    for (int k = 0; k <= DEG; k++)
        dev::to_mpz(o.f.c[k], p.f_opt[k]);
    o.g.c.assign(2, Mpz());
    dev::to_mpz(o.g.c[0], p.g_opt[0]);
    dev::to_mpz(o.g.c[1], p.g_opt[1]);
    o.f.normalize();
    o.g.normalize();
}

/* opt <- raw optimized on the exact path; if that fails too, error says why and opt is
 * raw */
inline void sopt_redo_exact(PolyPair &opt, std::string &error, const PolyPair &raw, unsigned effort,
                            bool recover_roots = true)
{
    try {
        size_optimization(opt.f, opt.g, raw.f, raw.g, effort, recover_roots);
    } catch (const std::exception &e) {
        error = e.what();
        opt = raw;
    }
}

} // namespace ps

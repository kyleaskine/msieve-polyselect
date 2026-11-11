/* The refinement arithmetic of the best cells (s23_ropt -refine-gpu, from msieve-s
 * stage23_gpu/include/rscreen.h): per cell, the exact size by the cold t search from the
 * cell's start (bounded, so a device thread always ends) and alpha to the bound CADO's
 * MurphyE uses, both of the primitive polynomial. Alpha is Hanrot's valuation recurrence
 * (sopt/alpha_proj.h's special_val0, valid for every prime, no discriminant), summed in
 * prime order; it agrees with CADO's get_alpha mathematically but not in the last bits.
 * Overflow, recursion depth or iteration limits set ok = false, and the caller redoes the
 * cell on the host (rhost.h, rs_exact_cell). The same functions run on the host for the
 * CPU path, so CPU and GPU agree bit for bit. */
#pragma once

#include <cmath>
#include <vector>

#include "core/host_log.h"
#include "ropt/rsieve.h"
#include "ropt/rsize.h"
#include "sopt/alpha_proj.h"

namespace ps { namespace ropt {

enum { RS_SCREEN_MAX_BOUND = 2000, RS_SCREEN_MAX_PRIMES = 303 };

/* the primes up to bound (2..RS_SCREEN_MAX_BOUND) */
inline bool rs_screen_primes(int bound, std::vector<uint32_t> &primes)
{
    if (bound < 2 || bound > RS_SCREEN_MAX_BOUND)
        return false;
    primes = rs_primes(bound);
    return !primes.empty() && primes.size() <= RS_SCREEN_MAX_PRIMES;
}

/* Ea = L + aw A, +inf unless finite */
inline double rs_screen_key(double L, double A, double aw)
{
    const double key = L + aw * A;
    return std::isfinite(key) ? key : INFINITY;
}

/* f divided by its content (log_content: its log); false on overflow or f = 0 */
template <int L> PS_HD bool rs_screen_primitive(Int<L> *f, double &log_content)
{
    Int<L> content;
    dev::set_zero(content);
    /* from the leading coefficient: the content is usually tiny */
    for (int i = 5; i >= 0; --i) {
        Int<L> a = f[i], q, r;
        if (dev::is_neg(a) && !dev::neg(a, a))
            return false;
        while (!dev::is_zero(a)) {
            if (!dev::divmod_floor(q, r, content, a))
                return false;
            content = a;
            a = r;
        }
        if (dev::bitlen(content) == 1)
            break;
    }
    if (dev::is_zero(content))
        return false;
    log_content = matched_log::log(dev::get_d(content));
    if (dev::bitlen(content) > 1)
        for (int i = 0; i <= 5; ++i)
            if (!dev::div_exact(f[i], f[i], content))
                return false;
    return true;
}

/* the expected p-valuation of f's values, affine and projective, weighted as alpha's
 * term for p: (p v_aff + v_proj) / (p + 1) */
template <int L> PS_HD double rs_screen_valuation(const Int<L> *f, uint32_t p, bool &ok)
{
    const double pd = p;
    double v = dev::special_val0<L, 5>(f, p, 0, ok) * pd;
    if (ok && dev::mod_u32(f[5], p) == 0) {
        Int<L> g[6];
        if (!dev::projective_poly<L, 5>(g, f, p)) {
            ok = false;
            return 0;
        }
        v += dev::special_val0<L, 5>(g, p, 0, ok);
    }
    return v / (pd + 1.0);
}

/* alpha's term for prime p (log p from the host, so every build uses the same double) */
template <int L> PS_HD double rs_screen_term(const Int<L> *f, uint32_t p, double logp, bool &ok)
{
    return (1.0 / (p - 1) - rs_screen_valuation(f, p, ok)) * logp;
}

/* the cold t search from t, with the same first step as rs_exact_cell, at most 4096 steps */
template <int L> PS_HD double rs_screen_size(const Int<L> *f, int64_t &t, bool &ok)
{
    return rs_cold_size(f, t, 1 << 10, ok, 4096);
}

/* a cell's refinement as the device does it: f_{u,v} primitive in f, its size L at the
 * best translation from t (minus the content's log), and whether it went through */
template <int L>
PS_HD bool rs_screen_prepare(Int<L> *f, const RsizePoly<L> &r, int64_t u, int64_t v, int64_t &t, double &Lsize)
{
    bool ok = rs_rotate(f, r, u, v);
    double log_content = 0;
    Lsize = 0;
    if (ok)
        Lsize = rs_screen_size(f, t, ok);
    if (ok)
        ok = rs_screen_primitive(f, log_content);
    Lsize -= log_content;
    return ok && isfinite(Lsize);
}

} } // namespace ps::ropt

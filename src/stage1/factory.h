/* The arithmetic-progression factory of stage 1: msieve's stage1_roots.c (sieve_fb_*),
 * ported exactly. For a leading coefficient it produces each p (a product of small prime
 * powers, then, unless restricted to those, large primes) with the d-th roots of the
 * transformed N modulo p, lifted to p^2 and moved by trans_m0. The order of p and of
 * the roots is msieve's, which matters where a p has more roots than are kept. From
 * msieve (public domain, Jason Papadopoulos). Host code. */
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "core/mpz.h"
#include "stage1/coeff.h"
#include "stage1/prime_sieve.h"

namespace ps { namespace s1 {

const uint32_t kMaxRoots = 128;         /* MAX_ROOTS: roots kept per p */
/* msieve's P_SEARCH_DONE, 0xfffffffe, widened: p may pass 2^32 here (special-q above
   msieve's MAX_SPECIAL_Q), and no p reaches 2^64 - 1 */
const uint64_t kSearchDone = ~0ull;

using u128 = unsigned __int128;

/* called for each p with its roots (num_roots of them, already lifted to p^2, which
   passes 64 bits for p >= 2^32) */
using RootCallback = std::function<void(uint64_t p, uint32_t num_roots, const u128 *roots)>;

class AprogFactory {
  public:
    AprogFactory();
    /* sieve_fb_init: the p_i between factor_min and factor_max (at most 10^6) with
       between fb_roots_min and fb_roots_max roots; fb_only: no large prime p. As in
       msieve, factor_max <= factor_min leaves the previous list in place. */
    void init(const Coeff &c, uint32_t factor_min, uint32_t factor_max, uint32_t fb_roots_min,
              uint32_t fb_roots_max, bool fb_only);
    /* sieve_fb_reset: produce p in [p_min, p_max] with num_roots_min to num_roots_max
       roots (at most kMaxRoots) */
    void reset(uint64_t p_min, uint64_t p_max, uint32_t num_roots_min, uint32_t num_roots_max);
    /* sieve_fb_count: the (p, root) pairs a run would produce, if only smooth p are
       produced (0 otherwise); leaves the factory reset */
    uint64_t count(uint64_t p_min, uint64_t p_max, uint32_t num_roots_min, uint32_t num_roots_max);
    /* sieve_fb_next: the next p, its roots handed to callback; kSearchDone at the end */
    uint64_t next(const Coeff &c, const RootCallback &callback);
    /* whether next() is now producing large primes rather than products of the small
       list. kAlgoEnum is cleared when the enumeration runs out, before the first large
       prime is handed to the callback, so a callback may read this to learn which kind
       the p it was just given is. search.cpp uses it to find where a progression group's
       large-prime suffix starts, those being the only p provably coprime to every
       special-q (trans.h's PpInfo). */
    bool on_prime_algo() const { return !(avail_algos_ & kAlgoEnum); }
    /* whether this factory was built to emit only products of the small list, no large
       prime p. search.cpp's coprimality proof rests on the special-q factory being
       fb_only, since that is what bounds every prime factor of every q by the factory's
       factor_max; it reads this rather than assume it, so that enabling large-prime
       special-q turns the gcd skip off instead of making it unsound (trans.h's PpInfo). */
    bool fb_only() const { return fb_only_; }
    /* Restore a reset smooth-only factory immediately after it emitted p.
       If requested, regenerate p's roots in their original order. Returns false
       if this factory cannot have emitted p. */
    bool restore_after(const Coeff &c, uint64_t p, const RootCallback &callback);

  private:
    static const uint32_t kMaxFactors = 7, kMaxPowers = 4;
    struct Power {
        uint32_t power;
        uint32_t roots[kDegree + 1];
    };
    struct Aprog {
        uint32_t p, num_roots, max_power;
        Power powers[kMaxPowers];
        uint64_t cofactor_max;
    };
    void add_aprog(const Coeff &c, uint32_t p, uint32_t fb_roots_min, uint32_t fb_roots_max);
    uint64_t next_enum();
    uint32_t enum_roots();
    uint32_t combine_roots(uint64_t p, uint32_t num_factors, const uint32_t *p_i, const uint32_t *num_roots,
                           const uint32_t (*roots)[kDegree + 1]);
    template <typename Acc>
    uint32_t crt_roots(uint64_t p, uint32_t num_factors, const uint64_t *prod, const uint32_t *num_roots,
                       const uint32_t (*roots)[kDegree + 1]);
    void lift_roots(const Coeff &c, uint64_t p, uint32_t num_roots);

    static const uint32_t kAlgoEnum = 1, kAlgoPrime = 2;
    uint32_t num_roots_min_ = 0, num_roots_max_ = 0, avail_algos_ = 0, degree_ = kDegree;
    bool fb_only_ = false;
    uint64_t p_min_ = 0, p_max_ = 0;
    u128 roots_[kMaxRoots];
    std::vector<Aprog> aprogs_;
    size_t num_aprogs_ = 0;
    PrimeSieve p_prime_;
    struct Enum {
        uint32_t num_factors = 0;
        uint32_t curr_factor[kMaxFactors + 1] = {0};
        uint32_t curr_power[kMaxFactors + 1] = {0};
        uint64_t curr_prod[kMaxFactors + 1] = {0};
        uint32_t curr_num_roots[kMaxFactors + 1] = {0};
    } p_enum_;
    Mpz p_, pp_, nmodpp_, tmp1_, tmp2_, tmp3_, root_;
};

/* the nonzero roots of trans_N - x^d mod prime p (msieve's get_prime_roots), in
   msieve's order; 0 if p divides trans_N */
uint32_t prime_roots(const Coeff &c, uint32_t p, uint32_t *roots);

}} // namespace ps::s1

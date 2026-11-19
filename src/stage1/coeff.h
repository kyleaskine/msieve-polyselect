/* Stage 1's per-run and per-leading-coefficient parameters, and what turns a collision
 * into a polynomial: msieve's poly_param.c (the default stage 1 norm), stage1.c
 * (stage1_bounds_update, the a_d sieve, handle_collision) and stage2.c (pol_expand, the
 * |c_{d-2}| filter that is the only filter into msieve's .ms output). Degree 5 only.
 * From msieve (public domain, Jason Papadopoulos), ported exactly; msieve is built with
 * gcc -O3 -march=native in GNU C mode, which fuses multiply-adds, and the one fused
 * operation here (the norm interpolation) is an explicit fma(). Host code. */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/mpz.h"

namespace ps { namespace s1 {

const unsigned kDegree = 5;

/* msieve's default stage 1 norm for n (get_poly_params, degree 5): the table entry pair
   around n's digit count, interpolated exponentially. 0 if n is outside the table
   (100 to 220 digits). */
double default_stage1_norm(const Mpz &n);

/* one leading coefficient's search parameters (msieve's poly_coeff_t) */
struct Coeff {
    unsigned degree = kDegree;
    Mpz high_coeff;
    double coeff_max = 0;  /* bound on the third coefficient, in Kleinjung's sense */
    double m0 = 0;         /* about (N / a_d)^(1/d) */
    double p_size_max = 0; /* bound on the leading rational coefficient */
    double norm_max_effective = 0;
    Mpz trans_N, trans_m0; /* the transformed N and its d-th root (a_d = 1, a_{d-1} = 0) */
};

/* stage1_bounds_update: c.high_coeff set, fills the rest */
void coeff_bounds(Coeff &c, const Mpz &n, double norm_max);

/* handle_collision: the rational coefficient P = p * special_q and the correction to m
   for a collision; false if p and special_q aren't coprime or Kleinjung's condition
   (N' - m^d divisible by P^2) fails, otherwise P and m (msieve's m, which becomes -Y0's
   d in pol_expand) */
bool handle_collision(const Coeff &c, uint64_t p, uint64_t special_q, unsigned __int128 special_q_root, int64_t res,
                      Mpz &P, Mpz &m);

/* pol_expand of (a_d, P, m): the polynomial f = c[0..5] and g = Y1 x + Y0 (Y1 = P,
   Y0 = -m). Returns 2 if it passed the |c3| <= coeff_bound filter, 1 if it failed it,
   0 if the expansion failed (msieve prints "expand failed" for those; none are known). */
struct StagePoly {
    Mpz c[kDegree + 1];
    Mpz y1, y0;
};
int pol_expand(StagePoly &out, const Mpz &n, const Mpz &high_coeff, const Mpz &P, const Mpz &m,
               double coeff_bound);

/* a hit's record text as msieve's -nps writes it, without the n line: "c5: ...\nc4:
   ...\n...\nY0: ...\n" (each line ends in a newline) */
std::string record_text(const StagePoly &f);

/* The leading coefficients msieve's stage 1 searches between begin and end (its
   init_ad_sieve and find_next_ad): multiples of a multiplier (60 for 121 to 200 digits)
   whose quotient is smooth over the primes below 100, each prime to at most a power
   limit (2 there), with a sieve preselecting candidates. Exact, quirks included: msieve
   sets the sieve's offsets from begin / multiplier with mpz_divexact_ui before rounding
   begin up, so for a begin that isn't a multiple the sieve's offsets follow GMP's
   divexact of an inexact quotient (deterministic for a given GMP; trial division then
   decides). multiplier 0 picks msieve's default. */
class AdSequence {
  public:
    AdSequence(const Mpz &n, const Mpz &begin, const Mpz &end, uint32_t multiplier);
    /* the next a_d into out; false when past end */
    bool next(Mpz &out);
    uint32_t multiplier() const { return multiplier_; }
    uint32_t power_limit() const { return power_limit_; }

  private:
    void sieve_block();
    struct Prime {
        uint32_t p, r;
        uint8_t log_val;
    };
    Mpz begin_, end_, tmp_;
    uint32_t multiplier_ = 0, power_limit_ = 0, curr_offset_ = 0;
    bool done_ = false;
    std::vector<Prime> primes_;
    std::vector<uint8_t> sieve_;
};

}} // namespace ps::s1

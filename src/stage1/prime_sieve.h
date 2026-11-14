/* msieve's prime sieve (common/prime_sieve.c), ported exactly, quirks included, since
 * stage 1's factor bases follow it: a sieve made for [min, max] returns odd primes from
 * min upward, but never 2 unless min <= 1, and beyond max it may return composites (the
 * callers stop at the first value past their bound). From msieve (public domain, Jason
 * Papadopoulos). */
#pragma once

#include <cstdint>
#include <vector>

namespace ps { namespace s1 {

class PrimeSieve {
  public:
    PrimeSieve() = default;
    PrimeSieve(uint32_t min_prime, uint32_t max_prime) { init(min_prime, max_prime); }
    void init(uint32_t min_prime, uint32_t max_prime);
    uint32_t next();

  private:
    void next_block();
    struct Aux {
        uint32_t p, r;
    };
    std::vector<uint8_t> sieve_;
    std::vector<Aux> aux_;
    uint32_t num_aux_ = 0, curr_block_ = 0, curr_off_ = 0;
};

}} // namespace ps::s1

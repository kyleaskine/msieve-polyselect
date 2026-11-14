#include "stage1/prime_sieve.h"

#include <cmath>
#include <cstring>

namespace ps { namespace s1 {

namespace {

const uint32_t kBlockBits = 65536;
const uint32_t kBlockBytes = kBlockBits / 8;
const uint32_t kMaxSievePrimes = 6542; /* the primes below 2^16 */

const uint32_t kFactors[] = {3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,
                             47,  53,  59,  61,  67,  71,  73,  79,  83,  89,  97,  101, 103,
                             107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
                             179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251};

} // namespace

void PrimeSieve::next_block()
{
    uint8_t *sieve = sieve_.data();
    memset(sieve, 0, kBlockBytes);
    for (uint32_t i = 0; i < num_aux_; i++) {
        const uint32_t p = aux_[i].p;
        uint32_t r = aux_[i].r;
        while (r < kBlockBits) {
            sieve[r / 8] |= (uint8_t)(1 << (r % 8));
            r += p;
        }
        aux_[i].r = r - kBlockBits;
    }
}

void PrimeSieve::init(uint32_t min_prime, uint32_t max_prime)
{
    sieve_.assign(kBlockBytes, 0);
    aux_.assign(kMaxSievePrimes, Aux{0, 0});
    num_aux_ = 0;
    uint8_t *sieve = sieve_.data();

    /* the odd primes below 256, with the sieve holding odd entries only */
    uint32_t size = max_prime < 65536 / 2 ? max_prime : 65536 / 2;
    for (uint32_t p : kFactors) {
        uint32_t r = 3 * p / 2;
        while (r < size) {
            sieve[r / 8] |= (uint8_t)(1 << (r % 8));
            r += p;
        }
    }
    if (min_prime % 2)
        min_prime--;
    curr_block_ = min_prime / (2 * kBlockBits);
    curr_off_ = (min_prime % (2 * kBlockBits)) / 2;
    if (max_prime <= 65536)
        return;

    /* the odd primes up to sqrt(max_prime) sieve every block */
    size = (uint32_t)(sqrt((double)max_prime) + 1);
    uint32_t j = 0;
    for (uint32_t i = 1; i < kBlockBits; i++) {
        const uint32_t p = 2 * i + 1;
        if (p > size)
            break;
        if (!(sieve[i / 8] & (1 << (i % 8))))
            aux_[j++].p = p;
    }
    num_aux_ = j;
    const uint32_t block_start = curr_block_ * 2 * kBlockBits;
    for (uint32_t i = 0; i < num_aux_; i++) {
        const uint32_t p = aux_[i].p;
        if (block_start == 0) {
            aux_[i].r = 3 * p / 2;
        } else {
            uint32_t r = p - (block_start % p);
            if (r % 2 == 0)
                r += p;
            aux_[i].r = r / 2;
        }
    }
    next_block();
}

uint32_t PrimeSieve::next()
{
    uint32_t off = curr_off_;
    const uint8_t *sieve = sieve_.data();
    if (off == 0 && curr_block_ == 0) {
        curr_off_ = 1;
        return 2;
    }
    for (;;) {
        while (off < kBlockBits) {
            if (!(sieve[off / 8] & (1 << (off % 8)))) {
                curr_off_ = off + 1;
                return 2 * (curr_block_ * kBlockBits + off) + 1;
            }
            off++;
        }
        curr_block_++;
        off = 0;
        next_block();
        sieve = sieve_.data();
    }
}

}} // namespace ps::s1

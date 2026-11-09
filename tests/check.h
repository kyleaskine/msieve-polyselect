// Minimal test harness: each tests/test_*.cpp or .cu is its own program, run by
// tests/run.sh. A test reports every failed check and returns check_done().
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>

static int check_failures = 0;

#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);    \
            ++check_failures;                                                           \
        }                                                                               \
    } while (0)

// Bitwise equality of doubles: parity tests compare bits, not values (0.0 vs -0.0,
// NaN payloads).
static inline bool same_bits(double a, double b)
{
    uint64_t x, y;
    memcpy(&x, &a, sizeof x);
    memcpy(&y, &b, sizeof y);
    return x == y;
}

#define CHECK_BITS(a, b)                                                                \
    do {                                                                                \
        const double check_a_ = (a), check_b_ = (b);                                    \
        if (!same_bits(check_a_, check_b_)) {                                           \
            fprintf(stderr, "%s:%d: CHECK_BITS failed: %s = %a, %s = %a\n", __FILE__,    \
                    __LINE__, #a, check_a_, #b, check_b_);                              \
            ++check_failures;                                                           \
        }                                                                               \
    } while (0)

static inline int check_done(const char *name)
{
    if (check_failures) {
        fprintf(stderr, "%s: %d check(s) failed\n", name, check_failures);
        return 1;
    }
    printf("%s: ok\n", name);
    return 0;
}

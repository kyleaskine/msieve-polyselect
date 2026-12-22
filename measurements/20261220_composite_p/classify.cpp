// Classify stage 1 hits by how many of their two progressions were prime, and compute the
// rotation proxy nu. Pure CPU, no GPU.
//
// Y1 = q * p1 * p2. src/stage1/search.cpp:346-354 builds q from a factor base that stops at
// min(q_max, 200000) and the composite-p factory from primes in [100, 5000], while a prime p is
// larger than 200000 on these jobs. So every prime factor of Y1 above 200000 is a prime
// progression, and counting them with multiplicity classifies a hit exactly:
//   2 -> prime + prime, 1 -> prime + composite, 0 -> composite + composite.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <gmp.h>

typedef unsigned __int128 u128;
typedef unsigned long long u64;

static std::vector<u64> small_primes(u64 top)
{
    std::vector<bool> composite(top + 1, false);
    std::vector<u64> out;
    for (u64 i = 2; i <= top; i++) {
        if (!composite[i]) {
            out.push_back(i);
            for (u64 j = i * i; j <= top; j += i) composite[j] = true;
        }
    }
    return out;
}

static bool is_prime_u128(u128 n)
{
    if (n < 2) return false;
    mpz_t z;
    mpz_init(z);
    mpz_import(z, 2, -1, sizeof(u64), 0, 0, (const void *)&n);
    const bool p = mpz_probab_prime_p(z, 30) != 0;
    mpz_clear(z);
    return p;
}

// Pollard rho on a 128-bit semiprime cofactor.
static u128 pollard(u128 n)
{
    if (n % 2 == 0) return 2;
    for (u64 c = 1;; c++) {
        u128 x = 2, y = 2, d = 1;
        while (d == 1) {
            x = (x * x + c) % n;
            y = (y * y + c) % n; y = (y * y + c) % n;
            u128 diff = x > y ? x - y : y - x;
            if (diff == 0) break;
            // gcd
            u128 a = diff, b = n;
            while (b) { u128 t = a % b; a = b; b = t; }
            d = a;
        }
        if (d != 1 && d != n) return d;
    }
}

struct Rec {
    mpz_t c5, c4, c3, c2, Y1, Y0;
};

static void rec_init(Rec &r) { mpz_inits(r.c5, r.c4, r.c3, r.c2, r.Y1, r.Y0, nullptr); }
static void rec_clear(Rec &r) { mpz_clears(r.c5, r.c4, r.c3, r.c2, r.Y1, r.Y0, nullptr); }

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: classify FILE STRIDE [LIMIT]\n");
        return 2;
    }
    const char *path = argv[1];
    const long stride = atol(argv[2]);
    if (stride <= 0) { fprintf(stderr, "stride must be positive\n"); return 2; }
    const long limit = argc > 3 ? atol(argv[3]) : -1;

    const std::vector<u64> primes = small_primes(200000);
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }

    Rec r; rec_init(r);
    char line[4096];
    long seen = 0, kept = 0;
    bool have_Y1 = false, have_Y0 = false, have_c5 = false;
    bool have_c3 = false, have_c2 = false;
    mpz_t tmp; mpz_init(tmp);
    printf("# cls p1 p2 q nu_sign nu_abs c5 Y1\n");
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '\n' || line[0] == '\r') {
            // c3 and c2 are required too: nu is computed from them, and without a flag a record
        // missing either would be stratified on the previous record's value.
        if (have_Y1 && have_Y0 && have_c5 && have_c3 && have_c2) {
                seen++;
                if ((seen - 1) % stride == 0 && (limit < 0 || kept < limit)) {
                    kept++;
                    // --- classify Y1 ---
                    u128 R = 0;
                    {
                        // Check the width BEFORE exporting: mpz_export writes
                        // ceil(bits/64) words unconditionally, so testing cnt afterwards
                        // let anything over 256 bits overrun words[] and smash the frame.
                        if (mpz_sizeinbase(r.Y1, 2) > 128) {
                            fprintf(stderr, "Y1 exceeds 128 bits\n");
                            return 1;
                        }
                        size_t cnt = 0;
                        u64 words[2] = {0, 0};
                        mpz_export(words, &cnt, -1, sizeof(u64), 0, 0, r.Y1);
                        R = (u128)words[0] | ((u128)words[1] << 64);
                        if (R == 0) { fprintf(stderr, "Y1 is zero; truncated input?\n"); return 1; }
                    }
                    // Stop only once the cofactor is certainly a prime ABOVE 200000. A
                    // cofactor of 150000 also satisfies p*p > R early on, but it is a factor of
                    // q, not a progression, so breaking on that alone misclassifies the hit.
                    for (u64 p : primes) {
                        if (R > 200000 && (u128)p * p > R) break;
                        if (R == 1) break;
                        while (R % p == 0) R /= p;
                    }
                    u128 p1 = 0, p2 = 0, q = 0;
                    int cls;
                    if (R == 1) cls = 0;
                    else if (is_prime_u128(R)) { cls = 1; p1 = R; }
                    else {
                        cls = 2; p1 = pollard(R); p2 = R / p1;
                        if (p1 > p2) { u128 t = p1; p1 = p2; p2 = t; }
                        // cls 2 is reported as "two prime progressions", so both halves must
                        // actually be prime: a cofactor with three large factors would split
                        // into a prime and a composite and be labelled prime + prime anyway.
                        // Y1 = q*p1*p2 has exactly two progressions by construction and a
                        // 200,000-smooth q, and a Miller-Rabin check over 83,588 sampled hits
                        // from all five December 17 jobs found no three-factor cofactor
                        // (2026-12-22) -- but the label should not depend on that holding.
                        if (!is_prime_u128(p1) || !is_prime_u128(p2)) {
                            fprintf(stderr, "cofactor has three or more large factors\n");
                            return 1;
                        }
                    }
                    if (cls == 2) {
                        mpz_t big, pp; mpz_inits(big, pp, nullptr);
                        u64 w[2] = {(u64)(p1 * p2), (u64)((p1 * p2) >> 64)};
                        mpz_import(pp, 2, -1, sizeof(u64), 0, 0, w);
                        mpz_divexact(big, r.Y1, pp);
                        q = 0;
                        {
                            size_t cnt = 0; u64 qq[4] = {0,0,0,0};
                            mpz_export(qq, &cnt, -1, sizeof(u64), 0, 0, big);
                            q = (u128)qq[0] | ((u128)qq[1] << 64);
                        }
                        mpz_clears(big, pp, nullptr);
                    }
                    // --- nu = c3 + c2 * Y1 / |Y0| ---
                    const double c3d = mpz_get_d(r.c3), c2d = mpz_get_d(r.c2);
                    const double Y1d = mpz_get_d(r.Y1);
                    mpz_abs(tmp, r.Y0);
                    const double Y0d = mpz_get_d(tmp);
                    const double nu = c3d + c2d * (Y1d / Y0d);
                    char y1s[64]; gmp_snprintf(y1s, sizeof y1s, "%Zd", r.Y1);
                    printf("%d %llu %llu %llu %d %.10e %s %s\n", cls,
                           (unsigned long long)p1, (unsigned long long)p2, (unsigned long long)q,
                           nu < 0 ? -1 : 1, nu < 0 ? -nu : nu, mpz_get_str(nullptr, 10, r.c5), y1s);
                }
            }
            have_Y1 = have_Y0 = have_c5 = have_c3 = have_c2 = false;
            continue;
        }
        char *colon = strchr(line, ':');
        if (!colon) continue;
        *colon = 0;
        const char *key = line, *val = colon + 1;
        while (*val == ' ') val++;
        if (!strcmp(key, "Y1")) { mpz_set_str(r.Y1, val, 10); have_Y1 = true; }
        else if (!strcmp(key, "Y0")) { mpz_set_str(r.Y0, val, 10); have_Y0 = true; }
        else if (!strcmp(key, "c5")) { mpz_set_str(r.c5, val, 10); have_c5 = true; }
        else if (!strcmp(key, "c4")) mpz_set_str(r.c4, val, 10);
        else if (!strcmp(key, "c3")) { mpz_set_str(r.c3, val, 10); have_c3 = true; }
        else if (!strcmp(key, "c2")) { mpz_set_str(r.c2, val, 10); have_c2 = true; }
    }
    fprintf(stderr, "records=%ld kept=%ld\n", seen, kept);
    fclose(f); rec_clear(r); mpz_clear(tmp);
    return 0;
}

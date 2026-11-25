// The special-q work per band of q (README.md here): for N and each leading coefficient,
// the (q, root) pairs search_coefficient would produce in each half-decade of q, counted
// by the same factory call (src/stage1/search.cpp: q_fb.init(c, 2, min(q max, 200000),
// 1, degree, true), then count(lo, hi, degree, kMaxRoots)). A batch's work is its
// special-q roots times the coefficient's entries, so within a coefficient the roots
// are the work. Host only.
//
// Build and run, from the project root (one command each):
//   g++ -O2 -std=c++17 -Isrc -Ibuild measurements/20261115_as3366/qroots.cpp build/libps_host.a -lgmp -fopenmp -o build/qroots
//   build/qroots N_FILE A_D [A_D ...]
//   build/qroots N_FILE --window LO HI A_D [A_D ...]   the roots in [LO, HI] only (LO and HI
//                                                     may pass 2^32: 64-bit special-q)
//   build/qroots N_FILE --window-nobound LO HI A_D ... the same as --no-q-bound searches it:
//                                                     the whole window, past the size
//                                                     formula's bound too
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <string>

#include "stage1/coeff.h"
#include "stage1/factory.h"
#include "stage1/search.h"

using namespace ps;
using namespace ps::s1;

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: qroots N_FILE [--window LO HI | --window-nobound LO HI] A_D [A_D ...]\n");
        return 2;
    }
    int first = 2;
    uint64_t wlo = 0, whi = 0;
    const bool nobound = std::string(argv[2]) == "--window-nobound";
    if ((std::string(argv[2]) == "--window" || nobound) && argc >= 6) {
        wlo = strtoull(argv[3], nullptr, 10);
        whi = strtoull(argv[4], nullptr, 10);
        first = 5;
    }
    std::ifstream in(argv[1]);
    std::string ns;
    in >> ns;
    Mpz n;
    if (!n.set_str(ns.c_str()))
        return 2;
    const double norm = default_stage1_norm(n);
    for (int k = first; k < argc; k++) {
        Coeff c;
        mpz_set_str(c.high_coeff.get(), argv[k], 10);
        coeff_bounds(c, n, norm);
        SearchOptions o;
        o.stage1_norm = norm;
        if (whi) {
            o.qmin = wlo;
            o.qmax = whi;
            o.q_bound = !nobound;
        }
        const CoeffRanges r = coefficient_ranges(c, o);
        /* search_coefficient's factor base: up to the formula's bound, or without it up to
           the window's top too */
        const uint64_t fb_top = o.q_bound ? r.special_q_max : std::max(r.special_q_max, r.q_hi);
        AprogFactory q_fb;
        q_fb.init(c, 2, fb_top < 200000 ? (uint32_t)fb_top : 200000, 1, c.degree, true);
        if (whi) {
            const uint64_t cnt = r.q_lo <= r.q_hi ? q_fb.count(r.q_lo, r.q_hi, c.degree, kMaxRoots) : 0;
            printf("%s\twindow\t%llu\t%llu\t%llu\n", argv[k], (unsigned long long)r.q_lo, (unsigned long long)r.q_hi,
                   (unsigned long long)cnt);
            continue;
        }
        uint64_t total = 0;
        for (int h = 0; h < 20; h++) {
            const double lo_d = std::pow(10.0, h / 2.0), hi_d = std::pow(10.0, (h + 1) / 2.0);
            if (lo_d > (double)r.special_q_max)
                break;
            const uint32_t lo = (uint32_t)std::ceil(lo_d);
            const uint64_t hi = hi_d - 1 > (double)r.special_q_max ? r.special_q_max : (uint64_t)std::ceil(hi_d) - 1;
            const uint64_t cnt = q_fb.count(lo, hi, c.degree, kMaxRoots);
            total += cnt;
            printf("%s\t%.1f\t%u\t%llu\t%llu\n", argv[k], h / 2.0, lo, (unsigned long long)hi, (unsigned long long)cnt);
        }
        fprintf(stderr, "a_d %s: q 1..%llu, %llu q-roots\n", argv[k], (unsigned long long)r.special_q_max,
                (unsigned long long)total);
    }
    return 0;
}

// Locate a stage 1 special-q in the production factory's enumeration order.
// stdin: N a_d qmax q largest_prime_factor_of_q. Assumes qmin = 1 and q > 1.
#include <iostream>
#include <string>
#include "stage1/factory.h"
#include "stage1/search.h"

int main() {
    using namespace ps;
    using namespace ps::s1;
    std::string ns, ad;
    uint64_t q;
    uint32_t largest;
    SearchOptions opt;
    Mpz n;
    Coeff c;
    if (!(std::cin >> ns >> ad >> opt.qmax >> q >> largest) || !n.set_str(ns.c_str()) ||
        !c.high_coeff.set_str(ad.c_str()) || largest < 3 || largest > 200000 || q % largest)
        return 2;
    opt.stage1_norm = default_stage1_norm(n);
    coeff_bounds(c, n, opt.stage1_norm);
    auto r = coefficient_ranges(c, opt);
    if (q > r.q_hi || r.q_lo != 1 || largest > r.special_q_max)
        return 2;

    // next_enum visits all products of smaller primes before this largest prime.
    AprogFactory prefix, group, all;
    all.init(c, 2, 200000, 1, c.degree, true);
    const auto total = 1 + all.count(1, r.q_hi, c.degree, kMaxRoots);
    prefix.init(c, 2, largest - 1, 1, c.degree, true);
    uint64_t done = 1 + prefix.count(1, r.q_hi, c.degree, kMaxRoots); // includes q = 1
    group.init(c, 2, largest, 1, c.degree, true);
    const auto end = 1 + group.count(1, r.q_hi, c.degree, kMaxRoots);
    // The largest prime alone may have just one root. Include it to resume
    // the traversal, then apply the normal minimum of degree roots to each q.
    group.reset(1, r.q_hi, 1, kMaxRoots);
    bool found = false;
    auto visit = [&](uint64_t v, uint32_t count, const u128 *) {
        if (count < c.degree) return;
        if (v == q) {
            // One-based interval of root positions, total and logged q and p limits.
            std::cout << done+1 << ' ' << done+count << ' ' << total << ' ' << r.q_hi
                      << ' ' << r.p_min << ' ' << r.p_max << '\n';
            found = true;
        }
        done += count;
    };
    if (!group.restore_after(c, largest, visit)) return 1;
    while (group.next(c, visit) != kSearchDone) {}
    return found && done == end ? 0 : 1;
}

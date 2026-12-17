// Re-score each distinct algebraic/rational pair on the tracker's host-only scale.
#include "core/poly.h"
#include "score/msieve_poly.h"
#include <cstdio>
#include <iostream>
#include <map>

int main() {
    ps::PolyPair p;
    std::string error;
    std::map<std::string, ps::msieve839::Analysis> cache;
    int rc;
    while ((rc = ps::read_poly_block(std::cin, p, error, ps::ReadMode::Strict)) > 0) {
        std::string key;
        for (const auto *f : {&p.f, &p.g}) {
            key += "|";
            for (const auto &c : f->c)
                key += c.str() + ",";
        }
        if (!cache.count(key))
            cache.emplace(key, ps::msieve839::best_skew(p.f, p.g));
        const auto &a = cache.at(key);
        printf("%.5f\t%.8e\n", a.skew, a.e);
    }
    if (rc < 0) {
        std::cerr << error << "\n";
        return 1;
    }
}

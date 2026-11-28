// CPU audit for the fixture and C214 samples in README.md. Build against libps_host.a.
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/poly.h"
#include "score/stats.h"
#include "sopt/sopt_batch.h"
#include "sopt/sopt_port_host.h"

using namespace ps;
int main(int argc, char **argv)
{
    if (argc < 5 || argc > 6 || (argc == 6 && std::string(argv[5]) != "--stock-sopt")) {
        fprintf(stderr, "usage: %s INPUT EFFORT THREADS PRINT_ROOTS [--stock-sopt]\n", argv[0]);
        return 2;
    }
    const unsigned effort = std::stoul(argv[2]);
    const int threads = std::stoi(argv[3]);
    const bool check_roots = std::stoi(argv[4]);
    const bool recover_roots = argc == 5;
    std::ifstream in(argv[1]);
    if (!in)
        throw std::runtime_error("cannot open input");
    std::vector<PolyPair> raw, port;
    for (;;) {
        PolyPair p;
        std::string err;
        const int rc = read_poly_block(in, p, err, ReadMode::Cado);
        if (rc < 0)
            throw std::runtime_error(err);
        if (rc == 0)
            break;
        raw.push_back(std::move(p));
    }
    if (raw.empty())
        throw std::runtime_error("empty input");

    std::vector<std::string> errors;
    SoptBatchStats stats;
    sopt_batch_cpu(raw, port, errors, effort, threads, stats, recover_roots);
    std::vector<PolyPair> gmp = raw;
    std::vector<std::string> gmp_errors(raw.size());
    std::vector<double> scores(raw.size()), port_scores(raw.size());
    std::vector<int> same(raw.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
    for (size_t i = 0; i < raw.size(); ++i) {
        sopt_redo_exact(gmp[i], gmp_errors[i], raw[i], effort, recover_roots);
        if (!errors[i].empty() || !gmp_errors[i].empty())
            continue;
        const auto same_poly = [](const ZPoly &a, const ZPoly &b) {
            if (a.deg() != b.deg())
                return false;
            for (int j = 0; j <= a.deg(); ++j)
                if (mpz_cmp(a.c[j], b.c[j]) != 0)
                    return false;
            return true;
        };
        same[i] = same_poly(gmp[i].f, port[i].f) && same_poly(gmp[i].g, port[i].g);
        gmp[i].skew = 0;
        set_skewness_if_undefined(gmp[i]);
        scores[i] = compute_expected_stats(gmp[i]).exp_E;
        port[i].skew = 0;
        set_skewness_if_undefined(port[i]);
        port_scores[i] = same[i] ? scores[i] : compute_expected_stats(port[i]).exp_E;
    }
    fprintf(stderr, "%zu input polynomials, %zu fallbacks\n", raw.size(), stats.fallbacks.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (!errors[i].empty() || !gmp_errors[i].empty())
            throw std::runtime_error(std::to_string(i) + ": " + errors[i] + " / " + gmp_errors[i]);
        printf("%zu\t%.17g\t%.17g\t%d", i, scores[i], port_scores[i], same[i]);
        if (check_roots) {
            using namespace ps::dev;
            SoptPoly<16, 5> p;
            if (!sopt_load(p, raw[i]))
                throw std::runtime_error("cannot load input for root check");
            double roots[DP_MAX];
            const unsigned stock_n = stock_rotation_roots(roots, get_d(p.f[5]), get_d(p.f[4]),
                    get_d(p.f[3]), get_d(p.f[2]), get_d(p.g[1]), get_d(p.g[0]));
            unsigned n = stock_n;
            if (recover_roots && !recover_port_rotation_roots(roots, n, DP_MAX, p.f, p.g))
                throw std::runtime_error("root check overflow");
            printf("\t%u", stock_n);
            for (unsigned j = 0; j < n; ++j)
                printf("\t%.17g", roots[j]);
        }
        putchar('\n');
    }
}

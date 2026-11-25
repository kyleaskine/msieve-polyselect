// scratch: sopt (exact path, effort 0) over a CADO-format file; prints
// idx  printed-exp_E  lambda  roots-found-in-double  exact-discriminant-sign  roots-added
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "core/poly.h"
#include "score/stats.h"
#include "sopt/sopt_exact.h"
namespace ps { extern thread_local int jit_nb_double, jit_exact_sign, jit_added; }
using namespace ps;
int main(int argc, char **argv)
{
    std::ifstream in(argv[1]);
    std::string line;
    std::vector<ZPoly> F, G;
    ZPoly f, g;
    f.c.resize(6);
    g.c.resize(2);
    int have = 0;
    while (std::getline(in, line)) {
        if (line.size() < 4 || line[0] == 'n' || line[0] == '#' || line[0] == 's') continue;
        std::string k = line.substr(0, line.find(':')), v = line.substr(line.find(':') + 2);
        if (k[0] == 'c') { f.c[k[1] - '0'].set_str(v); have++; }
        else if (k == "Y0") { g.c[0].set_str(v); have++; }
        else if (k == "Y1") { g.c[1].set_str(v); have++; }
        if (have == 8) { F.push_back(f); G.push_back(g); have = 0; }
    }
    std::vector<double> X(F.size()), L(F.size());
    std::vector<int> nd(F.size()), es(F.size()), ad(F.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (long i = 0; i < (long)F.size(); i++) {
        ZPoly fo, go;
        size_optimization(fo, go, F[i], G[i], 0);
        nd[i] = jit_nb_double; es[i] = jit_exact_sign; ad[i] = jit_added;
        L[i] = mpz_get_d(fo.c[5]) / mpz_get_d(F[i].c[5]);
        PolyPair pp;
        pp.f = fo;
        pp.g = go;
        set_skewness_if_undefined(pp);
        X[i] = compute_expected_stats(pp).exp_E;
    }
    for (size_t i = 0; i < F.size(); i++)
        printf("%zu %.6f %.0f %d %d %d\n", i, X[i], L[i], nd[i], es[i], ad[i]);
}

// M2 forced fallback: this program compiles src/sopt/sopt_batch.cpp itself with tiny
// caps and narrow integers (Makefile: TEST_DEFS for this target; test_sopt_narrow.cpp
// builds it again with coefficients too narrow to load), so the fixed-width
// port flags or can't take many polynomials: recursion caps (best_norm2, special_val0),
// overflow of the polynomial and LLL integers, and inputs too wide to load. Every
// output must still be CADO's, through the exact fallback.
//
// The library's own sopt_batch.o is not linked into this program (this file defines
// sopt_batch_cpu), so the two builds never meet.

#include "../src/sopt/sopt_batch.cpp"

#include <fstream>
#include <sstream>

#include "check.h"
#include "sopt/sopt_output.h"

using namespace ps;

int main()
{
    std::ifstream in("fixtures/numeric/c188_e0_sample.txt");
    std::vector<std::string> raw_text, pair_text;
    std::vector<unsigned long> index;
    std::string line;
    int part = 0;
    while (std::getline(in, line)) {
        if (line.rfind("### Input raw polynomial (", 0) == 0) {
            index.push_back(strtoul(line.c_str() + 26, nullptr, 10));
            raw_text.emplace_back();
            pair_text.push_back("\n" + line + "\n");
            part = 1;
            continue;
        }
        if (part == 0)
            continue;
        if (line.rfind("### Size-optimized", 0) == 0)
            part = 2;
        else if (part == 1 && line.rfind("# ", 0) == 0 && line.rfind("# skew:", 0) != 0)
            raw_text.back() += line.substr(2) + "\n";
        if (!line.empty())
            pair_text.back() += line + "\n";
        if (part == 2 && line.rfind("# side ", 0) == 0)
            part = 0;
    }
    std::vector<PolyPair> raws;
    for (const std::string &t : raw_text) {
        std::istringstream s(t);
        PolyPair p;
        std::string err;
        CHECK(read_poly_block(s, p, err, ReadMode::Cado) == 1);
        raws.push_back(p);
    }
    std::vector<PolyPair> opts;
    std::vector<std::string> errors;
    SoptBatchStats st;
    sopt_batch_cpu(raws, opts, errors, 0, 4, st);
    int bad = 0;
    size_t flagged = 0, untaken = 0;
    for (const auto &f : st.fallbacks)
        (f.why == SoptRedo::flagged ? flagged : untaken)++;
    for (size_t i = 0; i < raws.size(); i++) {
        const std::string got = errors[i].empty() ? format_sopt_pair(index[i], raws[i], opts[i], false)
                                                  : "error: " + errors[i];
        if (got != pair_text[i] && bad++ < 3)
            fprintf(stderr, "pair %lu:\n--- CADO%s--- port%s", index[i], pair_text[i].c_str(),
                    got.c_str());
    }
    CHECK(bad == 0 && !raws.empty());
#ifdef PS_EXPECT_UNTAKEN
    /* coefficients wider than the port's integers: those polys are never loaded */
    CHECK(untaken > 0);
#else
    /* the caps must actually have bitten: some flagged by the port, some kept by it */
    CHECK(flagged > 0 && st.fallbacks.size() < raws.size());
#endif
    printf("sopt caps (recursion %d, val0 depth %d, %d/%d-bit integers): %zu polys, %zu flagged by the"
           " port, %zu not taken, all identical to CADO through the exact fallback\n",
           (int)dev::SOPT_MAX_RECURSION, (int)dev::VAL0_MAX_DEPTH, 32 * LP, 32 * LL, raws.size(), flagged,
           untaken);
    return check_done("test_sopt_caps");
}

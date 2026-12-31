/* report.txt's realizable-skew line, and the two settings parsers it shares with the
 * pipeline. Its own translation unit so that the host tests can link it: pipeline_cmd.o
 * pulls in the GPU backends and the generated source hash, which tests/test_driver.cpp
 * cannot. See pipeline.h for what the line is for.
 *
 * Copyright 2026 the msieve-polyselect authors, LGPL-2.1+.
 */
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "driver/json.h"
#include "driver/pipeline.h"

namespace ps {
namespace {

std::string fmt_g(const char *fmt, double x)
{
    char buf[64];
    snprintf(buf, sizeof buf, fmt, x);
    return buf;
}

} // namespace

bool parse_lattice(const std::string &text, int &log_i, long &j)
{
    char extra;
    return sscanf(text.c_str(), "%d,%ld%c", &log_i, &j, &extra) == 2 && log_i >= 2 && log_i <= 30 && j >= 1;
}

bool parse_qband(const std::string &text, double &lo)
{
    double hi;
    int points;
    char extra;
    return sscanf(text.c_str(), "%lf,%lf,%d%c", &lo, &hi, &points, &extra) == 3 &&
           3 <= lo && lo < hi && hi <= 0x1p52 && 2 <= points && points <= 10000 && (hi - lo) / (points - 1) >= 1;
}

/* A special-q lattice realizes a skew of at most about (2^logI / J) q, so a winner whose skew
 * is above that at qmin earns its band score on the upper part of the band
 * (measurements/20261230_qband_width/, measurements/20261123_c217_ad/). This is report.txt's
 * line saying how far the winner leads the best finalist that stays inside the lattice at
 * qmin: the band model runs about 2-4 points low in level on the lower-skew side, so a lead
 * thinner than that is not resolved by the model and a test sieve decides it. Ranking is
 * untouched. Empty without a usable --lattice and --qband. validated[0] is the winner. */
std::string realizable_skew_note(const std::vector<Json> &validated, const std::string &lattice,
                                 const std::string &qband)
{
    int log_i = 0;
    long lattice_j = 0;
    double qmin = 0;
    if (validated.empty() || lattice.empty() || !parse_lattice(lattice, log_i, lattice_j) ||
        !parse_qband(qband, qmin))
        return {};
    const Json &winner = validated[0];
    const double ceiling = std::ldexp(1.0, log_i) / (double)lattice_j * qmin;
    const double win_skew = std::fabs(winner.at("poly").at("skew").as_double());
    /* validated holds each polynomial once per skew configuration (declared, and the standard
       and job skew proposals), so a row differing from the winner only in its skew is the
       winner itself. Compare the coefficients, not just the skew, or the line can report the
       winner as leading itself. */
    auto same_poly = [](const Json &a, const Json &b) {
        for (const char *m : {"Y0", "Y1", "c0", "c1", "c2", "c3", "c4", "c5"})
            if (a.at("poly").at(m).number_text() != b.at("poly").at(m).number_text())
                return false;
        return true;
    };
    const Json *flat = nullptr;
    for (const Json &r : validated)
        if (std::fabs(r.at("poly").at("skew").as_double()) <= ceiling && !same_poly(r, winner) &&
            (!flat || r.at("score").as_double() > flat->at("score").as_double()))
            flat = &r;
    const std::string note = "Realizable skew at qmin ((2^logI/J)q): " + fmt_g("%.4g", ceiling) +
                             "; winner skew " + fmt_g("%.4g", win_skew);
    if (win_skew <= ceiling)
        return note + " (within it)\n";
    if (!flat || !(flat->at("score").as_double() > 0))
        return note + " (above it; no finalist under it)\n";
    return note + " (above it); lead over the best finalist under it (skew " +
           fmt_g("%.4g", std::fabs(flat->at("poly").at("skew").as_double())) + "): " +
           fmt_g("%.3g", 100.0 * (winner.at("score").as_double() / flat->at("score").as_double() - 1.0)) +
           "%\n";
}

} // namespace ps

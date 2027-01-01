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
 * untouched. Empty without a usable --lattice and --qband. validated[0] is the winner.
 *
 * The ceiling is an onset, not a cliff, so the lead is only worth printing beyond kTolerance
 * times it. The calibration is the one test-sieved pair at this geometry
 * (measurements/20261120_as3366_testsieve/, 16,32768 at qmin 8e7, ceiling 1.6e8): last2 at
 * 2.29e8, 1.43x the ceiling, won, while union at 5.52e8, 3.45x it, sieved 14% worse at 60M
 * and lost 1.2% overall. So the onset is between 1.43x and 3.45x, and 20261123_c217_ad/'s
 * window model agrees from the other side (flat to about 2.5x at I/J = 4, then 1.42 at 2.5x
 * and 1.12 at 5x against a 1.53 baseline).
 *
 * This tolerance is CEILING-relative, and that is a choice. cuda-sieve --auto reaches the
 * same effect from the other end by raising qmin to 0.25 skew once skew > 2e6
 * (bench/autoparam.c:745, and the same constant in its test-sieve recreation), i.e. it acts
 * at skew > 4 qmin, with no I/J term. Writing k = 2^logI/J so that ceiling = k qmin, this
 * note acts at skew > kTolerance k qmin while --auto acts at skew > 4 qmin, so the two
 * coincide exactly when k = 2 and differ by k/2 otherwise. polyselect-defaults.json has
 * k = 2 on 13 tiers and k = 4 on four (C179, C200, C204, C220), so at the calibration
 * geometry (16,32768, k = 2) kTolerance = 2 IS --auto's rule, and on the four k = 4 tiers
 * this note is twice as permissive as --auto. An earlier version of this comment called
 * --auto "a looser 4x" that "would go quiet on union": that was wrong, and wrong because it
 * compared a ceiling-relative threshold against a qmin-relative one. --auto in fact agrees
 * with the test sieve at k = 2 -- quiet on last2 at 2.86 qmin, firing on union at 6.90 qmin.
 * Ceiling-relative is kept because the ceiling is the quantity with the physics in it: it is
 * the aspect ratio the q-lattice can realize, and it carries the I/J that --auto omits. The
 * cost is that only k = 2 is calibrated by a test sieve; at k = 4 the sole support for 2x is
 * the window model's flat-to-2.5x. The user judges --auto's REMEDY -- raising qmin that far
 * -- more conservative than they would sieve, which is a separate question from where to
 * warn, and is why kSkewFloor is all that is taken from it.
 *
 * The ratio is printed whatever the verdict, since where a winner sits is more use than the
 * threshold, and no part of this pipeline test sieves: this is the band model arguing with
 * itself, 2-4 points low on the lower-skew side. kTolerance is one line. */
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
    /* flat is the best scoring OTHER polynomial under the ceiling; any_under also counts the
       winner's own lower-skew rows, so the two cases where flat is absent can be told apart:
       an empty region under the ceiling, and a region holding only the winner itself. */
    const Json *flat = nullptr;
    bool any_under = false;
    for (const Json &r : validated) {
        if (std::fabs(r.at("poly").at("skew").as_double()) > ceiling)
            continue;
        /* any_under answers "is anything under the ceiling", so it must not depend on the
           score filter: Pipeline::score throws on a non-positive or non-finite score today,
           which makes the filter dead, but if that ever relaxes "nothing is under it" would
           become a false statement rather than a missing comparison. The filter stays on the
           flat selection, which is the only place the division needs it. */
        any_under = true;
        if (!(r.at("score").as_double() > 0))
            continue;
        if (!same_poly(r, winner) && (!flat || r.at("score").as_double() > flat->at("score").as_double()))
            flat = &r;
    }
    /* The measured onset, and the floor below which skew never binds; see above. */
    constexpr double kTolerance = 2.0;
    constexpr double kSkewFloor = 2.0e6;
    /* %.4g, not %.3g: at %.3g a winner 0.03% above the ceiling prints "1x it", which is what
       a winner inside it prints too, and inside-versus-outside is the distinction this line
       exists to make. Every above-ceiling branch says "above it" for the same reason. */
    const std::string note = "Realizable skew at qmin ((2^logI/J)q): " + fmt_g("%.4g", ceiling) +
                             "; winner skew " + fmt_g("%.4g", win_skew) + ", " +
                             fmt_g("%.4g", win_skew / ceiling) + "x it";
    if (win_skew <= ceiling)
        return note + " (within it)";
    /* Tolerance before floor: the two quiet verdicts overlap on the small tiers, whose
       ceilings are 0.8e6 to 1.6e6 and so entirely below kSkewFloor, and of the two the flat
       region is the more informative -- it names a calibrated band rather than a bound. */
    if (win_skew <= kTolerance * ceiling)
        return note + " (above it, but within the measured flat region, which reaches about " +
               fmt_g("%.3g", kTolerance) + "x)";
    if (win_skew <= kSkewFloor)
        return note + " (above it, but a skew this low does not bind)";
    if (!flat)
        return note + (any_under ? " (above it; only the winner's own lower-skew rows are under it)"
                                 : " (above it; nothing in the pool is under it)");
    return note + "; lead over the best finalist under it (skew " +
           fmt_g("%.4g", std::fabs(flat->at("poly").at("skew").as_double())) + "): " +
           fmt_g("%.3g", 100.0 * (winner.at("score").as_double() / flat->at("score").as_double() - 1.0)) +
           "%";
}

} // namespace ps

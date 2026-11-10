#include "sopt/sopt_output.h"

#include <cstdio>

#include "score/stats.h"

namespace ps {

std::string format_cado_poly(const PolyPair &p, const char *prefix)
{
    const std::string pre = prefix ? prefix : "";
    std::string out = pre + "n: " + p.n.str() + "\n";
    for (int i = 0; i <= p.g.deg(); i++)
        out += pre + "Y" + std::to_string(i) + ": " + p.g.c[i].str() + "\n";
    for (int i = 0; i <= p.f.deg(); i++)
        out += pre + "c" + std::to_string(i) + ": " + p.f.c[i].str() + "\n";
    char buf[64];
    snprintf(buf, sizeof buf, "skew: %1.3f\n", p.skew);
    return out + pre + buf;
}

std::string format_sopt_pair(unsigned long index, const PolyPair &raw, const PolyPair &opt,
                             bool raw_stats)
{
    std::string out = "\n### Input raw polynomial (" + std::to_string(index) + ") ###\n";
    PolyPair r = raw;
    r.skew = 0; /* cio_to_cado */
    set_skewness_if_undefined(r);
    out += format_cado_poly(r, "# ");
    if (raw_stats)
        out += format_stats(compute_expected_stats(r), "# ");
    out += "### Size-optimized polynomial (" + std::to_string(index) + ") ###\n";
    PolyPair o = opt;
    o.skew = 0;
    set_skewness_if_undefined(o);
    const PolyStats st = compute_expected_stats(o);
    out += format_cado_poly(o, nullptr);
    out += format_stats(st, nullptr);
    return out;
}

} // namespace ps

/* MurphyE refinement (ropt/murphy_refine.h). The search is msieve-s
 * stage23_bench/tools/murphy_search.h's pattern_search_batched and refine_pair_batched;
 * the cell refinement is stage23_gpu/tools/murphy_rank.cpp's murphy_refine. */
#include "ropt/murphy_refine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <utility>
#include <vector>

#include "score/alpha.h"
#include "score/murphy.h"
#include "score/scorer.h"
#include "score/stats.h"

namespace ps { namespace ropt {

namespace {

DPoly as_dpoly(const double *c, int d)
{
    DPoly p;
    p.deg = d;
    for (int i = 0; i <= d; i++)
        p.c[i] = c[i];
    return p;
}

MurphyIntegralInput integral_input(const PolyPair &p, double skew, double af, double ag, const ScoreContext &c)
{
    MurphyIntegralInput in;
    in.degree = p.f.deg();
    const DPoly f = dpoly_from(p.f), g = dpoly_from(p.g);
    for (int i = 0; i <= in.degree; ++i)
        in.f[i] = f.c[i];
    for (int i = 0; i < 2; ++i)
        in.g[i] = g.c[i];
    in.skew = skew;
    in.af = af;
    in.ag = ag;
    in.Bf = c.Bf;
    in.Bg = c.Bg;
    in.area = c.area;
    in.K = c.K;
    return in;
}

void translate_by(PolyPair &p, long t)
{
    Mpz tt(t);
    translate_pair(p, tt);
}

/* f and g of p translated by t, into out's storage (the search's points; n unused) */
void translated(PolyPair &out, const PolyPair &p, long t, Mpz &tt)
{
    mpz_set_si(tt, t);
    zpoly_translate(out.f, p.f, tt);
    zpoly_translate(out.g, p.g, tt);
}

double host_murphy_at(const PolyPair &p, double skew, double af, double ag, const ScoreContext &c)
{
    return murphy_at(dpoly_from(p.f), dpoly_from(p.g), skew, af, ag, c);
}

/* best_skew's grid (2^(j/32) around |c0/cd|^(1/d), then 2^(k/256) around the best two),
 * with each stage's independent points evaluated as one batch */
double device_best_skew(const PolyPair &p, double af, double ag, const ScoreContext &c, MurphyEvaluator &e,
                        bool &ok)
{
    const ZPoly &f = p.f;
    double s0 = pow(fabs(mpz_get_d(f.c[0]) / mpz_get_d(f.c[f.deg()])), 1.0 / f.deg());
    if (!(s0 > 0 && std::isfinite(s0)))
        s0 = L2_skewness(f);
    if (!(s0 > 0 && std::isfinite(s0))) {
        ok = false;
        return NAN;
    }
    const int j0 = (int)floor(32 * log2(s0));
    const MurphyIntegralInput base = integral_input(p, s0, af, ag, c);
    std::vector<MurphyIntegralInput> inputs;
    auto append = [&](double skew) {
        inputs.push_back(base);
        inputs.back().skew = skew;
    };
    for (int j = j0 - 96; j <= j0 + 96; ++j)
        append(exp2(j / 32.0));
    std::vector<double> values(inputs.size());
    if (!e.evaluate(inputs.data(), inputs.size(), values.data())) {
        ok = false;
        return NAN;
    }
    double best = -1, second = -1;
    int j1 = j0, j2 = j0;
    for (size_t i = 0; i < values.size(); ++i) {
        const int j = j0 - 96 + int(i);
        if (values[i] > best) {
            second = best;
            j2 = j1;
            best = values[i];
            j1 = j;
        } else if (values[i] > second) {
            second = values[i];
            j2 = j;
        }
    }
    double skew = exp2(j1 / 32.0);
    inputs.clear();
    for (int j : {j1, j2})
        for (int k = -7; k <= 7; ++k)
            if (k)
                append(exp2((8 * j + k) / 256.0));
    values.resize(inputs.size());
    if (!e.evaluate(inputs.data(), inputs.size(), values.data())) {
        ok = false;
        return NAN;
    }
    for (size_t i = 0; i < values.size(); ++i)
        if (values[i] > best) {
            best = values[i];
            skew = inputs[i].skew;
        }
    return skew;
}

struct SearchPoint {
    long t;
    double z, value;
};

struct SearchResult {
    SearchPoint best, starts[2];
    double initial;
    int calls = 0;
    bool limited = false;
};

/* A bounded pattern search over (t, z) (translation, log2 skew offset), maximizing the
 * objective: a coarse grid of starts, then local searches from the best start and from
 * the best start at least two grid units from the first search's start and end, sharing
 * one cache and one budget of maxeval evaluations. Each batch of independent points is
 * admitted in scalar order, then evaluated together. */
template <typename BatchObjective> SearchResult pattern_search_batched(long scale, int maxeval, BatchObjective objective)
{
    SearchResult out{};
    const long radius = scale * 4;
    const long mint = std::max(1L, scale / 2048);
    const double mins = 1.0 / 512;
    std::map<std::pair<long, double>, double> cache;
    auto score = [&](SearchPoint *points, size_t n) {
        std::vector<SearchPoint> pending;
        pending.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const auto &p = points[i];
            if (p.t < -radius || p.t > radius || fabs(p.z) > 2)
                continue;
            const auto key = std::make_pair(p.t, p.z);
            if (cache.find(key) != cache.end())
                continue;
            if (out.calls + int(pending.size()) >= maxeval) {
                out.limited = true;
                continue;
            }
            cache[key] = NAN; /* a duplicate in this batch uses one evaluation */
            pending.push_back(p);
        }
        if (!pending.empty()) {
            std::vector<double> values(pending.size());
            objective(pending.data(), pending.size(), values.data());
            out.calls += int(pending.size());
            for (size_t i = 0; i < pending.size(); ++i)
                cache[{pending[i].t, pending[i].z}] = std::isfinite(values[i]) ? values[i] : -1.0;
        }
        for (size_t i = 0; i < n; ++i) {
            const auto it = cache.find({points[i].t, points[i].z});
            points[i].value = it == cache.end() ? -1.0 : it->second;
        }
    };
    std::vector<SearchPoint> starts{{0, 0, 0}};
    /* a small broad grid helps cross a shallow dip before local refinement */
    for (int a : {-4, -2, -1, 0, 1, 2, 4})
        for (double z : {-1.0, 0.0, 1.0})
            if (a || z != 0) /* the unchanged polynomial is already present */
                starts.push_back({a * scale, z, 0});
    score(starts.data(), starts.size());
    SearchPoint best = starts[0];
    out.initial = best.value;
    std::stable_sort(starts.begin(), starts.end(),
                     [](const SearchPoint &a, const SearchPoint &b) { return a.value > b.value; });
    SearchPoint first_end = starts[0];
    for (size_t k = 0; k < 2; k++) {
        SearchPoint start = starts[0];
        if (k) {
            auto separated = [&](const SearchPoint &a, const SearchPoint &b) {
                const double x = (double)(a.t - b.t) / scale, z = a.z - b.z;
                return x * x + z * z >= 4;
            };
            const auto it = std::find_if(starts.begin(), starts.end(), [&](const SearchPoint &p) {
                return separated(p, starts[0]) && separated(p, first_end);
            });
            if (it == starts.end())
                break;
            start = *it;
        }
        SearchPoint cur = out.starts[k] = start;
        long dt = scale;
        double dz = 0.25;
        /* cached evaluations stay usable at the budget; limited only if an uncached,
           in-bounds evaluation is refused */
        while (!out.limited) {
            SearchPoint next = cur;
            std::array<SearchPoint, 8> neighbors;
            size_t count = 0;
            for (int a = -1; a <= 1; a++)
                for (int b = -1; b <= 1; b++) {
                    if (!a && !b)
                        continue;
                    neighbors[count++] = {cur.t + a * dt, cur.z + b * dz, 0};
                }
            score(neighbors.data(), count);
            for (const auto &q : neighbors)
                if (q.value > next.value)
                    next = q;
            if (next.value > cur.value)
                cur = next;
            else {
                if (dt <= mint && dz <= mins)
                    break;
                dt = std::max(mint, dt / 2);
                dz = std::max(mins, dz / 2);
            }
        }
        if (cur.value > best.value)
            best = cur;
        if (!k)
            first_end = cur;
    }
    out.best = best;
    return out;
}

struct Refinement {
    double start_skew = 0, skew = 0, train0 = 0, train1 = 0, eval0 = 0, eval1 = 0, e0 = 0, e1 = 0;
    long t = 0;
    int calls = 0;
    bool limited = false;
};

/* the search from initial_skew (> 0), or from the grid's best skew (0), then control and
 * proposal through `evaluate`; leaves p at the proposal's translation */
template <typename BatchObjective, typename Validation>
Refinement refine_pair_batched(PolyPair &p, double af, double ag, const ScoreContext &train, double initial_skew,
                               int maxeval, BatchObjective objective, Validation evaluate)
{
    Refinement out;
    double s0 = initial_skew;
    if (!(s0 > 0 && std::isfinite(s0)))
        best_skew(dpoly_from(p.f), dpoly_from(p.g), af, ag, train, s0);
    if (!(s0 > 0 && std::isfinite(s0)) || s0 > (double)std::numeric_limits<long>::max() / 32)
        return out;
    out.start_skew = s0;
    const long scale = std::max(1L, (long)llround(s0 / 2));
    const auto search = pattern_search_batched(
        scale, maxeval, [&](const SearchPoint *points, size_t n, double *values) { objective(s0, points, n, values); });
    out.train0 = search.initial;
    out.train1 = search.best.value;
    out.calls = search.calls;
    out.limited = search.limited;
    out.t = search.best.t;
    out.skew = s0 * exp2(search.best.z);
    const auto control = evaluate(s0);
    out.eval0 = control[0];
    out.e0 = control[1];
    translate_by(p, out.t);
    const auto proposal = evaluate(out.skew);
    out.eval1 = proposal[0];
    out.e1 = proposal[1];
    return out;
}

bool proposal_improves(const Refinement &r)
{
    return std::isfinite(r.train0) && r.train0 > 0 && std::isfinite(r.train1) && r.train1 > r.train0 &&
           std::isfinite(r.eval0) && r.eval0 > 0 && std::isfinite(r.eval1) && r.eval1 > r.eval0;
}

struct EvaluationStopped {};

} // namespace

double murphy_integral_reference(const MurphyIntegralInput &in)
{
    ScoreContext c;
    c.Bf = in.Bf;
    c.Bg = in.Bg;
    c.area = in.area;
    c.K = in.K;
    return murphy_at(as_dpoly(in.f, in.degree), as_dpoly(in.g, 1), in.skew, in.af, in.ag, c);
}

bool murphy_config_valid(const MurphyConfig &c)
{
    return std::isfinite(c.Bf) && c.Bf > 1 && std::isfinite(c.Bg) && c.Bg > 1 && std::isfinite(c.area) &&
           c.area > 0 && c.K >= 16000 && (long long)c.Keval >= 4LL * c.K && c.maxeval >= 32;
}

MurphyResult murphy_refine(PolyPair &q, const MurphyConfig &c, MurphyEvaluator *evaluator, const double *known_alpha)
{
    MurphyResult out;
    if (!murphy_config_valid(c) || q.f.deg() < 1 || q.f.deg() > 5 || q.g.deg() != 1)
        return out;
    if (evaluator && evaluator->cancelled())
        return out;
    PolyPair p = q;
    ScoreContext train, eval;
    train.Bf = eval.Bf = c.Bf;
    train.Bg = eval.Bg = c.Bg;
    train.area = eval.area = c.area;
    train.K = c.K;
    eval.K = c.Keval;
    /* one alpha for the CPU, the GPU and fallbacks: CADO's */
    double af, ag;
    try {
        af = get_alpha(p.f, ALPHA_BOUND);
        ag = get_alpha(p.g, ALPHA_BOUND);
    } catch (const AlphaRecursionError &) {
        return out; /* not square-free: CADO has no alpha */
    }
    try {
        if (evaluator &&
            (evaluator->cancelled() || (known_alpha && !evaluator->check_alpha(*known_alpha, af))))
            throw EvaluationStopped{};
        auto score = [&](double skew, const ScoreContext &ctx) -> double {
            if (!evaluator)
                return host_murphy_at(p, skew, af, ag, ctx);
            double value = NAN;
            const auto in = integral_input(p, skew, af, ag, ctx);
            if (evaluator->cancelled() || !evaluator->evaluate(&in, 1, &value))
                throw EvaluationStopped{};
            return value;
        };
        bool ok = true;
        const double initial = evaluator ? device_best_skew(p, af, ag, train, *evaluator, ok) : 0;
        if (!ok)
            throw EvaluationStopped{};
        PolyPair pt = p; /* the search's translated points, in reused storage */
        Mpz tt;
        const Refinement r = refine_pair_batched(
            p, af, ag, train, initial, c.maxeval,
            [&](double s0, const SearchPoint *points, size_t n, double *values) {
                std::vector<MurphyIntegralInput> inputs;
                if (evaluator)
                    inputs.reserve(n);
                for (size_t i = 0; i < n; ++i) {
                    translated(pt, p, points[i].t, tt);
                    const double skew = s0 * exp2(points[i].z);
                    if (evaluator)
                        inputs.push_back(integral_input(pt, skew, af, ag, train));
                    else
                        values[i] = host_murphy_at(pt, skew, af, ag, train);
                }
                if (evaluator && (evaluator->cancelled() || !evaluator->evaluate(inputs.data(), n, values)))
                    throw EvaluationStopped{};
            },
            [&](double skew) {
                const double e = score(skew, eval);
                return std::array<double, 2>{e, e};
            });
        out.gpu = evaluator != nullptr;
        out.calls = r.calls;
        out.limited = r.limited;
        out.control = r.eval0;
        out.proposal = r.eval1;
        out.valid = out.control > 0 && std::isfinite(out.control);
        out.accepted = out.valid && proposal_improves(r);
        out.score = out.accepted ? out.proposal : out.control;
        out.skew = out.accepted ? r.skew : r.start_skew;
        out.translation = out.accepted ? r.t : 0;
        if (!out.accepted)
            translate_by(p, -r.t);
        if (out.valid) {
            out.lognorm = L2_lognorm(p.f, out.skew);
            out.valid = std::isfinite(out.lognorm);
            if (out.valid)
                q = p;
        }
    } catch (const EvaluationStopped &) {
        /* cancelled: an audit failure (fatal: never hidden by finishing the cell on the
           host) or a device failure (the caller redoes every cell on the host); otherwise
           the evaluator refused this cell's input, and the host does the cell */
        if (evaluator->cancelled())
            return out;
        out = murphy_refine(q, c);
        out.fallback = true;
    }
    return out;
}

} } // namespace ps::ropt

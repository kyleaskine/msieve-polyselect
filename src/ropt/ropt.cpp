/* Root optimization of one seed (ropt/ropt.h): msieve-s s23_ropt.cu's ropt_job,
 * search mode, without its experimental options. */
#include "ropt/ropt.h"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ropt/murphy_cell.h"
#include "ropt/rblock.h"
#include "ropt/rhost.h"
#include "ropt/ropt_gpu.h"
#include "ropt/rscreen.h"
#include "ropt/rsieve.h"
#include "ropt/rsize.h"
#include "score/alpha.h"

namespace ps { namespace ropt {

namespace {

int parse_count(const char *s)
{
    char *end;
    errno = 0;
    const long n = strtol(s, &end, 10);
    return !*s || *end || errno || n < 0 || n > INT_MAX ? -1 : (int)n;
}

double parse_bound(const char *s)
{
    char *end;
    errno = 0;
    const double n = strtod(s, &end);
    return !*s || *end || errno ? NAN : n;
}

/* calls seg(a, b, L0, dL) for each piece of a line's band between knots, where the
 * lognorm is L0 + dL (v - a) */
template <class F> void band_segments(const RsLine &L, F seg)
{
    const size_t n = L.kv.size();
    if (n < 2) {
        if (L.v_lo <= L.v_hi)
            seg(L.v_lo, L.v_hi, n ? L.kL[0] : L.L_min, 0.0);
        return;
    }
    for (size_t i = 0; i + 1 < n; i++) {
        const int64_t a = L.kv[i], b = i + 2 < n ? L.kv[i + 1] - 1 : L.kv[i + 1];
        if (b < a)
            continue;
        const double dL = L.kv[i + 1] > L.kv[i] ? (L.kL[i + 1] - L.kL[i]) / (double)(L.kv[i + 1] - L.kv[i]) : 0;
        seg(a, b, L.kL[i], dL);
    }
}

/* the CPU sieve: the GPU kernels' choice, block by block, in chunks of 1024 blocks */
size_t cpu_sieve(const RsSeed &S, const std::vector<float> &PT, const std::vector<Seg> &segs, int seg_log, int k,
                 float aw, const std::function<void(const Hit *, size_t)> &keep)
{
    BlockGen gen(segs, seg_log);
    Blk B;
    bool more = gen.next(B);
    const size_t chunk = 1024;
    std::vector<Blk> batch;
    std::vector<Hit> part(chunk * k);
    while (more) {
        batch.clear();
        while (more && batch.size() < chunk) {
            batch.push_back(B);
            more = gen.next(B);
        }
        const size_t nb = batch.size();
#pragma omp parallel
        {
            std::vector<float> T(S.ntab), acc(1 << 16);
#pragma omp for schedule(dynamic, 1)
            for (size_t b = 0; b < nb; b++)
                cpu_block(S, PT.data(), batch[b], k, aw, &part[b * k], T, acc);
        }
        keep(part.data(), nb * k);
    }
    return gen.made;
}

/* the refinement arithmetic of rscreen.h on the host, cell by cell: what the GPU's
 * refine computes, bit for bit */
void host_refine(const RsizePoly<RS_LP> &r, std::vector<RsRefineCell> &cells, int bound)
{
    std::vector<uint32_t> primes;
    if (!rs_screen_primes(bound, primes)) { /* a bound the arithmetic doesn't cover: CADO's values */
        for (RsRefineCell &c : cells) {
            c.A = 0;
            c.failed = true;
        }
        return;
    }
    std::vector<double> logs;
    for (uint32_t p : primes)
        logs.push_back(log(double(p)));
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < cells.size(); i++) {
        RsRefineCell &c = cells[i];
        Int<RS_LP> f[6];
        c.failed = !rs_screen_prepare(f, r, c.u, c.v, c.t, c.L);
        c.A = 0;
        if (c.failed)
            continue;
        std::vector<double> terms(primes.size());
        bool ok = true;
        for (size_t j = 0; j < primes.size(); j++) {
            bool okj = true;
            terms[j] = rs_screen_term(f, primes[j], logs[j], okj);
            ok = ok && okj && std::isfinite(terms[j]);
        }
        double a = terms[0];
        for (size_t j = 1; j < terms.size(); ++j)
            a += terms[j];
        c.A = a;
        c.failed = !ok;
    }
}

/* an exception thrown in an OpenMP loop's body can't leave it: the first is kept here
   (call from a catch block) and rethrown after the loop */
void keep_first(std::exception_ptr &first)
{
#pragma omp critical(ropt_keep_first)
    if (!first)
        first = std::current_exception();
}

/* a + b in decimal, exactly (a cell's total translation, t plus MurphyE's, needn't fit
   64 bits) */
std::string sum_str(int64_t a, long b)
{
    const __int128 s = (__int128)a + b;
    unsigned __int128 m = s < 0 ? -(unsigned __int128)s : (unsigned __int128)s;
    char buf[48], *p = buf + sizeof buf;
    *--p = 0;
    do {
        *--p = char('0' + (int)(m % 10));
        m /= 10;
    } while (m);
    if (s < 0)
        *--p = '-';
    return p;
}

double secs_since(std::chrono::steady_clock::time_point a)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
}

void print_poly(FILE *o, const PolyPair &q, const double *skew)
{
    fprintf(o, "n: %s\nY0: %s\nY1: %s\n", q.n.str().c_str(), q.g.c[0].str().c_str(), q.g.c[1].str().c_str());
    if (skew)
        fprintf(o, "skew: %.17g\n", *skew);
    for (int i = 0; i <= 5; i++)
        fprintf(o, "c%d: %s\n", i, q.f.c[i].str().c_str());
    fprintf(o, "\n");
}

} // namespace

bool parse_ropt_args(int argc, char **argv, RoptOptions &o, bool &cpu, int &dev, std::string &err)
{
    bool murphy_options = false;
    for (int i = 1; i < argc; i++) {
        const bool has = i + 1 < argc;
        const char *a = argv[i];
        if (!strcmp(a, "-poly") && has)
            o.poly = argv[++i];
        else if (!strcmp(a, "-pool-in") && has)
            o.pool_in = argv[++i];
        else if (!strcmp(a, "-pool-out") && has)
            o.pool_out = argv[++i];
        else if (!strcmp(a, "-out") && has)
            o.out = argv[++i];
        else if (!strcmp(a, "-search") || !strcmp(a, "-refine-gpu") || !strcmp(a, "-murphy-gpu"))
            ; /* search is the only mode; the GPU is the default */
        else if (!strcmp(a, "-murphy-check"))
            o.murphy_check = true;
        else if (!strcmp(a, "-cpu"))
            cpu = true;
        else if (!strcmp(a, "-dev") && has)
            dev = atoi(argv[++i]);
        else if (!strcmp(a, "-budget") && has)
            o.budget = atof(argv[++i]);
        else if (!strcmp(a, "-aw") && has)
            o.aw = atof(argv[++i]);
        else if (!strcmp(a, "-maxcells") && has)
            o.maxcells = atof(argv[++i]);
        else if (!strcmp(a, "-maxlines") && has)
            o.maxlines = atoi(argv[++i]);
        else if (!strcmp(a, "-launch") && has)
            o.launch_log2 = atoi(argv[++i]);
        else if (!strcmp(a, "-patience") && has)
            o.patience = atoi(argv[++i]);
        else if (!strcmp(a, "-umax") && has)
            o.umax = atoll(argv[++i]);
        else if (!strcmp(a, "-refine") && has)
            o.refine = atoi(argv[++i]);
        else if (!strcmp(a, "-rerank") && has) {
            o.rerank = parse_count(argv[++i]);
            if (o.rerank > (1 << 24))
                o.rerank = -1;
        } else if (!strcmp(a, "-top") && has)
            o.top = atoi(argv[++i]);
        else if (!strcmp(a, "-k") && has)
            o.k = atoi(argv[++i]);
        else if (!strcmp(a, "-seg") && has)
            o.seg_log = atoi(argv[++i]);
        else if (!strcmp(a, "-t") && has)
            o.threads = atoi(argv[++i]);
        else if (!strcmp(a, "-murphy"))
            o.murphy = true;
        else if (!strcmp(a, "-Bf") && has) {
            o.mc.Bf = parse_bound(argv[++i]);
            murphy_options = true;
        } else if (!strcmp(a, "-Bg") && has) {
            o.mc.Bg = parse_bound(argv[++i]);
            murphy_options = true;
        } else if (!strcmp(a, "-area") && has) {
            o.mc.area = parse_bound(argv[++i]);
            murphy_options = true;
        } else if ((!strcmp(a, "-murphy-points") || !strcmp(a, "-K")) && has) {
            o.mc.K = parse_count(argv[++i]);
            murphy_options = true;
        } else if ((!strcmp(a, "-murphy-eval-points") || !strcmp(a, "-Keval")) && has) {
            o.mc.Keval = parse_count(argv[++i]);
            murphy_options = true;
        } else if (!strcmp(a, "-maxeval") && has) {
            o.mc.maxeval = parse_count(argv[++i]);
            murphy_options = true;
        } else {
            err = std::string("bad argument '") + a + "'";
            return false;
        }
    }
    if (o.poly.empty() || o.k < 1 || o.k > K_MAX || o.seg_log < 12 || o.seg_log > 30 || !(o.budget > 0) ||
        !(o.aw > 0) || o.launch_log2 < 20 || o.launch_log2 > 40 || o.top < 1 || o.refine < 0 || o.rerank < 1 ||
        o.threads < 1 || o.maxlines < 0 || o.patience < 1 || o.umax < 0 || dev < 0) {
        err = "need -poly; 1 <= -k <= " + std::to_string(K_MAX) +
              ", 12 <= -seg <= 30, -budget and -aw > 0, 20 <= -launch <= 40, -top >= 1, -refine >= 0, "
              "-rerank from 1 to 2^24, -t >= 1, -maxlines >= 0, -patience >= 1, -umax >= 0, -dev >= 0";
        return false;
    }
    if (!o.pool_in.empty() && !o.pool_out.empty()) {
        err = "a replayed pool (-pool-in) can't be written again (-pool-out)";
        return false;
    }
    if ((murphy_options || o.murphy_check) && !o.murphy) {
        err = "MurphyE options require -murphy";
        return false;
    }
    if (o.murphy && !murphy_config_valid(o.mc)) {
        err = "-murphy requires explicit finite -Bf/-Bg > 1 and -area > 0, -murphy-points >= 16000, "
              "-murphy-eval-points >= 4*points, -maxeval >= 32";
        return false;
    }
    if (o.murphy_check && cpu) {
        err = "-murphy-check audits the GPU's integrals: not with -cpu";
        return false;
    }
    return true;
}

int ropt_job(const RoptOptions &o, RoptGpu *gpu, FILE *log, FILE *diag, const std::atomic<bool> *cancel)
{
    auto check_cancel = [cancel] {
        if (cancel && cancel->load(std::memory_order_relaxed))
            throw RoptCancelled();
    };
    if (o.murphy_check && !gpu) { /* the caller asked for an audit: never skip it quietly */
        fprintf(diag, "polyselect ropt: -murphy-check audits the GPU's MurphyE, and the GPU is unavailable\n");
        return 2;
    }
    omp_set_num_threads(o.threads);
    const double aw = o.aw;
    PolyPair P;
    {
        std::ifstream in(o.poly);
        if (!in) {
            fprintf(diag, "polyselect ropt: %s: %s\n", o.poly.c_str(), strerror(errno));
            return 2;
        }
        std::string err;
        if (read_poly_block(in, P, err, ReadMode::Cado) != 1) {
            fprintf(diag, "polyselect ropt: %s: no polynomial%s%s\n", o.poly.c_str(), err.empty() ? "" : ": ",
                    err.c_str());
            return 2;
        }
    }
    RsSeed S{};
    RsizePoly<RS_LP> R{};
    if (!rs_seed_from_poly(S, P) || !rs_size_poly(R, P)) {
        fprintf(diag, "polyselect ropt: only degree 5 (and coefficients up to 512 bits)\n");
        return 2;
    }
    std::vector<float> PT;
    rs_proj_tables(S, PT);

    /* ---- the size model's bands ---- */
    std::vector<Seg> segs;
    std::map<int64_t, RsLine> lines;
    std::vector<RsLine *> kept, all;
    double L_best = INFINITY, budget_used = o.budget;
    auto band_cells = [](const RsLine *L) { return L->v_lo <= L->v_hi ? (double)(L->v_hi - L->v_lo) + 1 : 0.0; };
    /* every line's band at L_best + b: the cells */
    auto bands_at = [&](double b) {
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < all.size(); i++)
            rs_line_band(*all[i], R, L_best + b, 1, 0);
        double c = 0;
        for (auto *L : all)
            c += band_cells(L);
        return c;
    };
    size_t lines_dropped = 0, lines_trimmed = 0;
    const auto t0 = std::chrono::steady_clock::now();
    double t_scan = 0, t_bands = 0, t_knots = 0;
    int n_bands = 0;
    if (o.pool_in.empty()) {
        /* line minima from u = 0 outwards, warm-started from the neighbour; a direction
         * stops after `patience` lines beyond the budget, or after maxlines / 2 lines within
         * it (a seed whose size is flat in u would otherwise run to umax) */
        int64_t u_best = 0;
        for (int dir = 1; dir >= -1; dir -= 2) {
            const auto anchor = lines.find(0);
            int64_t v = dir > 0 || anchor == lines.end() ? 0 : anchor->second.v_min;
            int64_t t = dir > 0 || anchor == lines.end() ? 0 : anchor->second.t_min;
            int beyond = 0, within = 0;
            for (int64_t u = dir > 0 ? 0 : -1; u <= o.umax && u >= -o.umax; u += dir) {
                RsLine L;
                rs_line_min(L, R, u, v, t, 1 << 20);
                v = L.v_min;
                t = L.t_min;
                lines[u] = L;
                if (L.L_min < L_best) {
                    L_best = L.L_min;
                    u_best = u;
                }
                beyond = L.L_min > L_best + o.budget + 0.3 ? beyond + 1 : 0;
                within += L.L_min <= L_best + o.budget;
                if (beyond >= o.patience || (o.maxlines > 0 && 2 * within >= o.maxlines))
                    break;
            }
        }
        if (!std::isfinite(L_best)) {
            fprintf(diag, "polyselect ropt: no finite line minimum found\n");
            return 1;
        }
        /* the band edges at the budget; with maxcells, the budget is lowered in steps of
         * 0.25 (not below 0.5) until the bands hold at most that many cells, and if they
         * still hold more, only the lines nearest the best line are kept. Knots last, for
         * the kept lines. */
        t_scan = secs_since(t0);
        const auto tb = std::chrono::steady_clock::now();
        for (auto &kv : lines)
            all.push_back(&kv.second);
        for (;;) {
            const double c = bands_at(budget_used);
            n_bands++;
            if (o.maxcells <= 0 || c <= o.maxcells || budget_used <= 0.5)
                break;
            budget_used = std::max(0.5, budget_used - 0.25);
        }
        t_bands = secs_since(tb);
        for (auto *L : all)
            if (band_cells(L) > 0)
                kept.push_back(L);
        std::stable_sort(kept.begin(), kept.end(), [&](const RsLine *a, const RsLine *b) {
            return std::llabs(a->u - u_best) < std::llabs(b->u - u_best);
        });
        double c = 0;
        size_t nkeep = 0;
        for (; nkeep < kept.size() && o.maxcells > 0; nkeep++) {
            RsLine *L = kept[nkeep];
            const double room = o.maxcells - c;
            if (room < 1)
                break;
            if (band_cells(L) > room) { /* the last line, trimmed around its minimum */
                const int64_t half = (int64_t)((room - 1) / 2); /* 2 half + 1 <= room cells */
                L->v_lo = std::max(L->v_lo, L->v_min - half);
                L->v_hi = std::min(L->v_hi, L->v_min + half);
                lines_trimmed++;
            }
            c += band_cells(L);
        }
        if (o.maxcells <= 0)
            nkeep = kept.size();
        for (size_t i = nkeep; i < kept.size(); i++) {
            kept[i]->v_lo = 1;
            kept[i]->v_hi = 0;
        }
        lines_dropped = kept.size() - nkeep;
        kept.resize(nkeep);
        const auto tk = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < kept.size(); i++)
            rs_line_knots(*kept[i], R, 64);
        t_knots = secs_since(tk);
    }
    for (auto *L : kept)
        band_segments(*L, [&](int64_t a, int64_t b, double L0, double dL) { segs.push_back({L->u, a, b, L0, dL}); });
    size_t nblk = 0;
    double ncells = 0;
    for (const Seg &G : segs) {
        nblk += seg_blocks(G, o.seg_log);
        ncells += (double)seg_cells(G);
    }
    const double t_model = secs_since(t0);

    /* ---- the sieve, keeping hits by the proxy; or a saved pool ---- */
    std::vector<RsCandidate> best;
    std::map<int64_t, RsCandidate> line_best;
    /* a total order, so the kept set doesn't depend on how the hits arrive */
    auto order = [](const RsCandidate &a, const RsCandidate &b) {
        return a.key < b.key || (a.key == b.key && (a.h.u < b.h.u || (a.h.u == b.h.u && a.h.v < b.h.v)));
    };
    const size_t cap = (size_t)std::max<int64_t>({4 * (int64_t)std::max(o.top, o.refine), o.rerank, 4096});
    auto keep = [&](const Hit *h, size_t n) {
        check_cancel(); /* after each launch, outside any parallel region */
        for (size_t i = 0; i < n; i++) {
            if (!(h[i].score > -INFINITY))
                continue;
            RsCandidate c{};
            c.h = h[i];
            c.A = NAN;
            c.L = rs_line_interp(lines.at(h[i].u), h[i].v, c.t);
            c.key = c.L + aw * (S.alpha0 - h[i].score);
            auto it = line_best.find(h[i].u);
            if (it == line_best.end() || order(c, it->second))
                line_best[h[i].u] = c;
            best.push_back(c);
        }
        if (best.size() > 4 * cap) {
            std::nth_element(best.begin(), best.begin() + cap, best.end(), order);
            best.resize(cap);
        }
    };
    check_cancel();
    const auto t1 = std::chrono::steady_clock::now();
    size_t made = 0;
    std::string sieve_report;
    if (!o.pool_in.empty()) {
        if (!rs_pool_read(o.pool_in, P, aw, best)) {
            fprintf(diag, "polyselect ropt: invalid, truncated or incompatible candidate pool %s\n",
                    o.pool_in.c_str());
            return 2;
        }
        fprintf(log, "# replaying %zu saved candidates; no size model or sieve\n", best.size());
    } else if (gpu) {
        made = gpu->sieve(S, PT, segs, o.seg_log, o.k, (float)aw, o.launch_log2, keep, sieve_report);
        fprintf(log, "%s\n", sieve_report.c_str());
    } else
        made = cpu_sieve(S, PT, segs, o.seg_log, o.k, (float)aw, keep);
    const double t_sieve = secs_since(t1);
    if (made != nblk) { /* seg_blocks and the generator split pieces the same way */
        fprintf(diag, "polyselect ropt: internal error: sieved %zu blocks, counted %zu\n", made, nblk);
        return 2;
    }
    std::sort(best.begin(), best.end(), order);

    /* ---- refinement: the best nref by the proxy get the exact lognorm (host, from the
       interpolated t) and alpha to 2000 (the GPU's or the same arithmetic on the host);
       cells the arithmetic can't finish get CADO's values on the host ---- */
    const auto t2 = std::chrono::steady_clock::now();
    const size_t nout = (size_t)std::max(o.refine, o.top);
    const size_t nref = std::min(best.size(), std::max(nout, (size_t)o.rerank));
    if (!o.pool_out.empty() && !rs_pool_write(o.pool_out, P, aw, best, nref)) {
        fprintf(diag, "polyselect ropt: cannot write candidate pool %s\n", o.pool_out.c_str());
        return 2;
    }
    best.resize(nref);
    std::vector<RsRefineCell> cells(nref);
    for (size_t i = 0; i < nref; i++)
        cells[i] = {best[i].h.u, best[i].h.v, best[i].t, 0, 0, false};
    check_cancel();
    const bool on_gpu = gpu && gpu->refine(R, cells, (int)ALPHA_BOUND, diag);
    if (!on_gpu)
        host_refine(R, cells, (int)ALPHA_BOUND);
    size_t fallbacks = 0;
    std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : fallbacks)
    for (size_t i = 0; i < nref; i++) {
        RsCandidate &c = best[i];
        const RsRefineCell &d = cells[i];
        try {
            if (d.failed) { /* CADO's alpha and size, from the cell's start */
                const RsExact x = rs_exact_cell(P, R, c.h.u, c.h.v, c.t, ALPHA_BOUND);
                c.L = x.L;
                c.A = x.A;
                fallbacks++;
            } else { /* the arithmetic's alpha; the size from the cell's start, on the host */
                c.A = d.A;
                Int<RS_LP> f[6];
                double content = 0;
                const bool ok = rs_rotate(f, R, c.h.u, c.h.v) && rs_screen_primitive(f, content);
                c.L = ok ? rs_size(R, c.h.u, c.h.v, c.t, 1 << 10) - content : INFINITY;
            }
            c.key = rs_screen_key(c.L, c.A, aw);
        } catch (...) {
            keep_first(error);
        }
    }
    if (error)
        std::rethrow_exception(error);
    /* a cell without a value is not a result: counted, and left out before any ranking */
    size_t not_square_free = 0, no_size = 0;
    for (const RsCandidate &c : best) {
        not_square_free += std::isnan(c.A);
        no_size += !std::isnan(c.A) && !std::isfinite(c.key);
    }
    best.erase(std::remove_if(best.begin(), best.end(), [](const RsCandidate &c) { return !std::isfinite(c.key); }),
               best.end());
    fprintf(log, "# refinement %s: %zu cells, alpha bound %lu, %zu host fallbacks", on_gpu ? "GPU" : "CPU", nref,
            ALPHA_BOUND, fallbacks);
    if (not_square_free || no_size)
        fprintf(log, "; left out: %zu not square-free (no alpha), %zu without a finite size", not_square_free,
                no_size);
    fprintf(log, "\n");

    /* ---- with murphy: MurphyE translation and skew for every refined cell before the
       output cut, ranked by the validated value ---- */
    std::vector<std::unique_ptr<MurphyCell>> murphy_cells;
    size_t murphy_skipped = 0, murphy_failed = 0, murphy_accepted = 0, murphy_limited = 0, murphy_count = 0;
    if (o.murphy) {
        const size_t nm = best.size();
        fprintf(diag, "polyselect ropt: MurphyE refining %zu cells before the %zu-output cut "
                        "(K=%d, Keval=%d, maxeval=%d)\n",
                nm, nout, o.mc.K, o.mc.Keval, o.mc.maxeval);
        murphy_cells.resize(nm);
        MurphyJobFlags flags;
        std::vector<MurphyGpuEvaluator *> workers;
        if (gpu)
            workers = gpu->murphy_evaluators((size_t)omp_get_max_threads(), o.murphy_check);
        struct Detach { /* the flags die with this scope, on every way out of it */
            const std::vector<MurphyGpuEvaluator *> &w;
            ~Detach()
            {
                for (auto *e : w)
                    e->end_job();
            }
        } detach{workers};
        for (auto *w : workers)
            w->begin_job(flags, diag);
        /* every cell on the device (a cancelled stage stops at the next cell) or every
           cell on the host */
        auto refine_all = [&](bool device) {
            size_t completed = 0;
            std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 1)
            for (size_t i = 0; i < nm; i++) {
                if ((device && (flags.audit_failed.load(std::memory_order_relaxed) ||
                                flags.device_failed.load(std::memory_order_relaxed))) ||
                    (cancel && cancel->load(std::memory_order_relaxed)))
                    continue;
                try {
                    RsCandidate &c = best[i];
                    auto m = std::make_unique<MurphyCell>();
                    MurphyEvaluator *evaluator = device ? workers[omp_get_thread_num()] : nullptr;
                    m->refine(P, c.h.u, c.h.v, c.t, c.L, c.A, o.mc, evaluator);
                    c.key = m->result.valid ? -m->result.score : INFINITY;
                    murphy_cells[i] = std::move(m);
                } catch (...) {
                    keep_first(error);
                }
#pragma omp critical
                {
                    completed++;
                    if (completed % 64 == 0 || completed == nm)
                        fprintf(diag, "polyselect ropt: MurphyE %zu/%zu cells\n", completed, nm);
                }
            }
            if (error)
                std::rethrow_exception(error);
        };
        refine_all(gpu != nullptr);
        check_cancel(); /* before anything reads the cells a cancel skipped */
        if (flags.audit_failed.load()) {
            fprintf(diag, "polyselect ropt: GPU MurphyE audit failed; nothing written\n");
            return 2;
        }
        if (flags.device_failed.load()) {
            /* which cells had finished on the device depends on the thread schedule, so
               none of them is kept */
            fprintf(diag, "polyselect ropt: GPU MurphyE failed; redoing all %zu cells on the CPU\n", nm);
            fprintf(log, "# MurphyE GPU: the device failed during the job; all %zu cells redone on the host\n", nm);
            refine_all(false);
            check_cancel();
        } else if (gpu) {
            size_t gpu_cells = 0, gpu_fallbacks = 0, calls = 0, integrals = 0, uploads = 0;
            double error = 0, alpha_error = 0;
            for (const auto &m : murphy_cells) {
                gpu_cells += m->result.gpu;
                gpu_fallbacks += m->result.fallback;
            }
            for (const auto *w : workers) {
                calls += w->calls;
                integrals += w->integrals;
                uploads += w->uploads;
                error = std::max(error, w->max_relative_error);
                alpha_error = std::max(alpha_error, w->max_alpha_error);
            }
            fprintf(log,
                    "# MurphyE GPU: %zu cells, %zu host fallbacks%s; max integral relative error %.12g; "
                    "max alpha error %.12g\n",
                    gpu_cells, gpu_fallbacks, o.murphy_check ? " (CPU integral and alpha audit)" : " (unchecked)",
                    error, alpha_error);
            fprintf(log, "# MurphyE GPU work: %zu calls, %zu integrals, %zu angle uploads\n", calls, integrals,
                    uploads);
        }
        std::vector<size_t> ranked;
        for (size_t i = 0; i < nm; i++) {
            const auto &m = *murphy_cells[i];
            murphy_count += m.attempted;
            murphy_skipped += !m.attempted;
            murphy_failed += m.failed();
            murphy_accepted += m.result.valid && m.result.accepted;
            murphy_limited += m.result.limited;
            if (m.failed())
                fprintf(diag, "polyselect ropt: no MurphyE value for u %lld v %lld (left out)\n",
                        (long long)best[i].h.u, (long long)best[i].h.v);
            if (m.result.valid)
                ranked.push_back(i);
        }
        std::sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) { return order(best[a], best[b]); });
        ranked.resize(std::min(ranked.size(), nout));
        std::vector<RsCandidate> chosen;
        std::vector<std::unique_ptr<MurphyCell>> selected;
        for (size_t i : ranked) {
            chosen.push_back(best[i]);
            selected.push_back(std::move(murphy_cells[i]));
        }
        best = std::move(chosen);
        murphy_cells = std::move(selected);
    } else {
        std::sort(best.begin(), best.end(), order);
        best.resize(std::min(best.size(), nout));
    }
    const double t_refine = secs_since(t2);

    /* ---- the report and the output ---- */
    if (!o.pool_in.empty())
        fprintf(log, "# polyselect ropt: %s, saved-pool replay", o.poly.c_str());
    else
        fprintf(log, "# polyselect ropt: %s, search: %.3g cells, sieve %.2f s (%.3g cells/s, %s)", o.poly.c_str(),
                ncells, t_sieve, ncells / t_sieve, gpu ? "GPU" : "CPU");
    fprintf(log, ", size model %.2f s, refine %.2f s\n", t_model, t_refine);
    {
        int64_t ulo = INT64_MAX, uhi = INT64_MIN;
        size_t nl = 0;
        for (auto &kv : lines)
            if (kv.second.v_lo <= kv.second.v_hi) {
                ulo = std::min(ulo, kv.first);
                uhi = std::max(uhi, kv.first);
                nl++;
            }
        if (!nl)
            ulo = uhi = 0;
        if (o.pool_in.empty()) {
            fprintf(log, "# size model: best line minimum %.4f; %zu lines within %.2f (u %lld..%lld), %zu lines scanned",
                    L_best, nl, budget_used, (long long)ulo, (long long)uhi, lines.size());
            if (lines_dropped || lines_trimmed)
                fprintf(log, "; -maxcells dropped %zu lines and trimmed %zu", lines_dropped, lines_trimmed);
            fprintf(log, "; line scan %.2f s, bands %.2f s at %d budgets, knots %.2f s\n", t_scan, t_bands, n_bands,
                    t_knots);
        }
        if (o.murphy)
            fprintf(log,
                    "# best %d by validated MurphyE: %zu optimized, %zu accepted, %zu limited, %zu without a value, %zu "
                    "skipped before MurphyE; Bf %.17g Bg %.17g area %.17g K %d Keval %d maxeval %d\n",
                    o.top, murphy_count, murphy_accepted, murphy_limited, murphy_failed, murphy_skipped, o.mc.Bf,
                    o.mc.Bg, o.mc.area, o.mc.K, o.mc.Keval, o.mc.maxeval);
        else
            fprintf(log,
                    "# best %d by Ea = lognorm + %.2f alpha (p <= %lu; content divided out), of the best %d by the "
                    "proxy E = lognorm + %.2f alpha_s (affine roots p^e <= 200, projective p^(e+3); exact "
                    "translation):\n",
                    o.top, aw, ALPHA_BOUND, std::max({o.rerank, o.refine, o.top}), aw);
    }
    for (int i = 0; i < o.top && i < (int)best.size(); i++) {
        const RsCandidate &c = best[i];
        if (o.murphy) {
            const auto &m = murphy_cells[i]->result;
            fprintf(log,
                    "u %6lld  v %16lld  t %14s  MurphyE %.17g  skew %.17g  lognorm %.6f  lognorm_at_murphy_skew %.6f  "
                    "alpha %.6f\n",
                    (long long)c.h.u, (long long)c.h.v, sum_str(c.t, m.translation).c_str(), m.score, m.skew, c.L,
                    m.lognorm, c.A);
        } else
            fprintf(log, "u %6lld  v %16lld  t %14lld  Ea %.4f  lognorm %.4f  alpha %.4f  alpha_s %.4f\n",
                    (long long)c.h.u, (long long)c.h.v, (long long)c.t, c.key, c.L, c.A, S.alpha0 - c.h.score);
    }
    {
        std::vector<RsCandidate> lb;
        for (auto &kv : line_best)
            lb.push_back(kv.second);
        std::sort(lb.begin(), lb.end(), order);
        if (o.pool_in.empty())
            fprintf(log, "# best cell of the best 10 lines (E with interpolated lognorm):\n");
        for (int i = 0; i < 10 && i < (int)lb.size(); i++)
            fprintf(log, "u %6lld  v %16lld  E~ %.4f  lognorm~ %.4f  alpha_s %.4f\n", (long long)lb[i].h.u,
                    (long long)lb[i].h.v, lb[i].key, lb[i].L, S.alpha0 - lb[i].h.score);
    }
    if (!o.out.empty()) {
        FILE *f = fopen(o.out.c_str(), "w");
        if (!f) {
            fprintf(diag, "polyselect ropt: %s: %s\n", o.out.c_str(), strerror(errno));
            return 2;
        }
        size_t nwritten = 0;
        PolyPair q;
        for (size_t j = 0; j < best.size(); j++) {
            const RsCandidate &c = best[j];
            unsigned long content;
            const PolyPair *w = &q;
            if (o.murphy) {
                w = &murphy_cells[j]->poly;
                content = murphy_cells[j]->content;
            } else
                rs_written_poly(q, P, c.h.u, c.h.v, c.t, content);
            nwritten++;
            if (o.murphy) {
                const auto &m = murphy_cells[j]->result;
                fprintf(f,
                        "# u %lld v %lld t %s MurphyE %.17g lognorm %.6f lognorm_at_murphy_skew %.6f alpha_s %.6f "
                        "control %.17g proposal %.17g accepted %d calls %d limited %d",
                        (long long)c.h.u, (long long)c.h.v, sum_str(c.t, m.translation).c_str(), m.score, c.L,
                        m.lognorm, S.alpha0 - c.h.score, m.control, m.proposal, m.accepted, m.calls, m.limited);
            } else
                fprintf(f, "# u %lld v %lld t %lld Ea %.6f lognorm %.6f alpha_s %.6f", (long long)c.h.u,
                        (long long)c.h.v, (long long)c.t, c.key, c.L, S.alpha0 - c.h.score);
            fprintf(f, " alpha %.6f%s\n", c.A, content != 1 ? " content divided" : "");
            print_poly(f, *w, o.murphy ? &murphy_cells[j]->result.skew : nullptr);
        }
        const bool bad = ferror(f) != 0;
        if (fclose(f) != 0 || bad) {
            fprintf(diag, "polyselect ropt: %s: write failed\n", o.out.c_str());
            return 2;
        }
        fprintf(log, "# wrote %zu polynomials to %s\n", nwritten, o.out.c_str());
    }
    /* 1: MurphyE left nothing valid. Cells without a value (above) are not failures of
       the search: every cell has its exact host value or has none */
    return o.murphy && best.empty() ? 1 : 0;
}

} } // namespace ps::ropt

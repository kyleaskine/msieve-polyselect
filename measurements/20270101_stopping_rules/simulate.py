#!/usr/bin/env python3
"""Offline comparison of stage-1 stopping rules over finished runs.

Replays each finished run's own recorded data and asks what each candidate stopping rule
would have decided, then prices the decision as total job time:

    T_total(k) = stage1(0..k) + funnel + T_sieve_full / score_ratio(k) ** 1   (elasticity 1)

The funnel term is identical for every rule on a run, so it cannot change the ranking; it
is carried only so the totals mean something. Nothing is re-run and nothing is written.

Inputs, all from each run directory:
  logs/stage1.log     per-coefficient wall seconds ("coeff A: N polys in T s")
  stream/e0.log       per-unit hit counts, and the Y1 -> unit join (as in curve.py)
  seeds.json          seed -> Y1
  scores/*.json       every scored candidate, joined to the unit its seed came from

T_sieve comes from a fit over 28 finished cuda-factor jobs (C104-C158, real measured sieve
seconds on this box): ln T = -6.5701 + 0.0981 * digits, R2 0.989. See the README for its
validation at C208 and for the sensitivity sweep, which is the honest way to use it.

Rules compared:
  full      run every coefficient (what these runs did)
  tstar     stop at the first unit boundary with elapsed stage 1 >= eps*sigma*T_sieve
  third     stop at the first boundary with >= 33% of the run's hits
  adaptive  stop when eps*T_sieve(S1)*sigma*r_hat(S1) <= 1, r_hat from leaderboard gaps
  oracle    the best boundary in hindsight -- a bound on any rule, not a rule
"""
import bisect, json, math, os, re, statistics as st, sys

E_HDR = re.compile(rb"E (\d+) (-?\d+) (\d+) (\d+) recovered")
Y1RE = re.compile(rb"Y1: *(-?\d+)")
COEFF_T = re.compile(r"^coeff (\d+): (\d+) polys in ([0-9.]+) s")

SIEVE_A, SIEVE_B = -6.5701, 0.0981      # ln seconds = A + B * digits
EPS = 1.0                               # d(log sieve time) / d(log score); 20261223 + C208
SIGMA = 0.033                           # score per ln(pool), 20261230_ad_tail_law


def coeff_times(run):
    """[(a_d, seconds)] in log order, or None if the log is incomplete."""
    p = os.path.join(run, "logs", "stage1.log")
    out = []
    for line in open(p, errors="replace"):
        m = COEFF_T.match(line)
        if m:
            out.append((int(m.group(1)), float(m.group(3))))
    return out


def units_and_join(run, seeds):
    """(per-unit hit counts, seed id -> unit), by matching Y1 inside e0.log's E blocks."""
    want = {abs(s["poly"]["Y1"]) for s in seeds}
    found = {}
    with open(os.path.join(run, "stream", "e0.log"), "rb") as f:
        mm = __import__("mmap").mmap(f.fileno(), 0, access=__import__("mmap").ACCESS_READ)
        with mm:
            hdr = [(m.start(), int(m.group(1)), int(m.group(3))) for m in E_HDR.finditer(mm)]
            starts = [h[0] for h in hdr]
            for m in Y1RE.finditer(mm):
                v = abs(int(m.group(1)))
                if v in want and v not in found:
                    i = bisect.bisect_right(starts, m.start()) - 1
                    if i >= 0:
                        found[v] = hdr[i][1]
    nunits = (max(h[1] for h in hdr) + 1) if hdr else 0
    hits = [0] * nunits
    for _, idx, cnt in hdr:
        hits[idx] += cnt
    by_id = {}
    for s in seeds:
        u = found.get(abs(s["poly"]["Y1"]))
        if u is not None:
            by_id[s["search"]] = u
    return hits, by_id


def scored(run, by_id):
    """[(unit, score)] -- one entry per distinct family (its best row).

    The stopping rule is specified over "top K distinct breadth families". A single breadth
    search emits about 32 rows whose scores differ in the third digit, so ranking raw rows
    would make the top 20 a handful of families' near-duplicates, drive every gap to ~0 and
    inflate r_hat. Families are keyed by the seed the search came from (`s0019_d3` -> s0019),
    which is also what `by_id` joins on.
    """
    fam = {}
    for fname in ("final.json", "depth.json", "breadth.json"):
        p = os.path.join(run, "scores", fname)
        if not os.path.exists(p):
            continue
        try:
            rows = json.load(open(p))
        except Exception:
            continue
        for r in rows:
            sid, sc = r.get("search"), r.get("score")
            if sid is None or sc is None:
                continue
            try:
                sc = float(sc)
            except (TypeError, ValueError):
                continue
            base = sid.split("_")[0]
            u = by_id.get(sid, by_id.get(base))
            if u is None or sc <= 0:
                continue
            if sc > fam.get(base, (None, 0.0))[1]:
                fam[base] = (u, sc)
    return list(fam.values())


def gap_scale(board):
    """sigma fitted from this leaderboard's own gaps: u_1 - u_k = sigma * ln k.

    The rule puts (u_1 - u_k)/sigma in an exponent, so it is exponentially sensitive to
    sigma matching the leaderboard it is applied to. Least squares through the origin.
    """
    if len(board) < 6:
        return None
    u = [math.log(x) for x in board]
    ks = range(2, min(20, len(u)) + 1)
    den = sum(math.log(k) ** 2 for k in ks)
    if den <= 0:
        return None
    return sum((u[0] - u[k - 1]) * math.log(k) for k in ks) / den


def r_hat(board, elapsed, sigma):
    """Gemini's self-calibrated leader-arrival rate, from the gap to the chasing pack."""
    if len(board) < 6 or elapsed <= 0:
        return None
    u1 = math.log(board[0])
    est = []
    for k in range(5, min(20, len(board)) + 1):
        gap = u1 - math.log(board[k - 1])
        est.append((k - 1) * math.exp(-gap / sigma))
    return st.median(est) / elapsed if est else None


def simulate(run, tsieve_scale=1.0, sigma=SIGMA, eps=EPS):
    name = os.path.basename(run.rstrip("/"))
    try:
        seeds = json.load(open(os.path.join(run, "seeds.json")))
        digits = len(str(json.load(open(os.path.join(run, "stage1", "summary.json")))["n"]))
    except Exception:
        return None
    times = coeff_times(run)
    hits, by_id = units_and_join(run, seeds)
    nunits = len(hits)
    if nunits == 0 or len(times) != nunits or nunits < 3:
        return dict(name=name, digits=digits, units=nunits, timed=len(times), skip=True)

    cand = scored(run, by_id)
    if not cand:
        return dict(name=name, digits=digits, units=nunits, timed=len(times), skip=True)

    t_cum, h_cum, tot = [], [], 0.0
    for i in range(nunits):
        tot += times[i][1]
        t_cum.append(tot)
        h_cum.append((h_cum[-1] if h_cum else 0) + hits[i])
    H = h_cum[-1]

    # best reachable score and the prefix leaderboard, per boundary
    best, board = [0.0] * nunits, []
    per_unit = [[] for _ in range(nunits)]
    for u, s in cand:
        per_unit[u].append(s)
    run_best, cur = [], 0.0
    for k in range(nunits):
        cur = max(cur, max(per_unit[k]) if per_unit[k] else 0.0)
        run_best.append(cur)
        board.extend(per_unit[k])
        best[k] = len(board)
    full_best = run_best[-1]
    if full_best <= 0:
        return dict(name=name, digits=digits, units=nunits, timed=len(times), skip=True)
    ratio = [rb / full_best for rb in run_best]

    T_sieve = math.exp(SIEVE_A + SIEVE_B * digits) * tsieve_scale

    def total(k):
        return t_cum[k] + T_sieve / (ratio[k] ** eps) if ratio[k] > 0 else float("inf")

    # --- the rules ---
    k_full = nunits - 1
    k_star = next((k for k in range(nunits) if t_cum[k] >= eps * sigma * T_sieve), k_full)
    k_third = next((k for k in range(nunits) if h_cum[k] >= 0.33 * H), k_full)

    k_ad, k_cal, boards = k_full, k_full, []
    running, fired_ad, fired_cal = [], False, False
    for k in range(nunits):
        running.extend(per_unit[k])
        running.sort(reverse=True)
        rh = r_hat(running, t_cum[k], sigma)
        se = gap_scale(running)
        rh_cal = r_hat(running, t_cum[k], se) if se and se > 0 else None
        boards.append((len(running), rh, se))
        if not fired_ad and rh is not None and eps * (T_sieve / ratio[k]) * sigma * rh <= 1.0:
            k_ad, fired_ad = k, True
        if (not fired_cal and rh_cal is not None and se
                and eps * (T_sieve / ratio[k]) * se * rh_cal <= 1.0):
            k_cal, fired_cal = k, True

    k_or = min(range(nunits), key=total)
    return dict(name=name, digits=digits, units=nunits, timed=len(times), skip=False,
                H=H, t_stage1=t_cum[-1], T_sieve=T_sieve, ratio=ratio, t_cum=t_cum,
                h_cum=h_cum, boards=boards,
                k=dict(full=k_full, tstar=k_star, third=k_third, adaptive=k_ad,
                       adapt_cal=k_cal, oracle=k_or),
                total={r: total(v) for r, v in
                       dict(full=k_full, tstar=k_star, third=k_third, adaptive=k_ad,
                            adapt_cal=k_cal, oracle=k_or).items()})


def main(runs):
    scale = float(os.environ.get("TSIEVE_SCALE", "1.0"))
    sigma = float(os.environ.get("SIGMA", str(SIGMA)))
    res = [r for r in (simulate(r, scale, sigma) for r in runs) if r]
    usable = [r for r in res if not r["skip"]]
    for r in res:
        if r["skip"]:
            print("skip %-26s units %2d, timed coeff lines %2d" % (r["name"], r["units"], r["timed"]))
    print("\nT_sieve scale %.2gx, sigma %.3g, elasticity %.3g\n" % (scale, sigma, EPS))
    print("%-22s %4s %3s %8s %8s %8s   %s"
          % ("run", "dig", "u", "stage1 h", "sieve h", "full h", "unit each rule stops at"))
    for r in usable:
        k = r["k"]
        print("%-22s %4d %3d %8.2f %8.2f %8.2f   t*=%-3d 1/3=%-3d ad=%-3d cal=%-3d orcl=%-3d"
              % (r["name"][:22], r["digits"], r["units"], r["t_stage1"] / 3600,
                 r["T_sieve"] / 3600, r["total"]["full"] / 3600,
                 k["tstar"], k["third"], k["adaptive"], k["adapt_cal"], k["oracle"]))
    if not usable:
        print("(no usable runs)")
        return
    print()
    print("Saving against running every coefficient, per run (the sum is meaningless here:")
    print("the C217 is 97% of it), plus the decision point each rule picked.\n")
    print("%-22s %8s %8s %8s %9s %8s"
          % ("run", "t*", "1/3", "adaptive", "adapt-cal", "oracle"))
    for r in usable:
        f = r["total"]["full"]
        print("%-22s %7.1f%% %7.1f%% %7.1f%% %8.1f%% %7.1f%%"
              % (r["name"][:22], 100 * (r["total"]["tstar"] / f - 1),
                 100 * (r["total"]["third"] / f - 1),
                 100 * (r["total"]["adaptive"] / f - 1),
                 100 * (r["total"]["adapt_cal"] / f - 1),
                 100 * (r["total"]["oracle"] / f - 1)))
    print()
    for rule in ("tstar", "third", "adaptive", "adapt_cal", "oracle"):
        v = sorted(100 * (r["total"][rule] / r["total"]["full"] - 1) for r in usable)
        print("%-9s median %+6.1f%%   best %+6.1f%%   worst %+6.1f%%"
              % (rule, st.median(v), v[0], v[-1]))
    print()
    print("At each decision point: families / r_hat*t at sigma=%.3g / sigma fitted there." % sigma)
    print("r_hat*t near 1 is the intended average-case behaviour.\n")
    for r in usable:
        cells = " ".join("%d/%s/%s" % (n, ("%.2f" % (rh * r["t_cum"][i])) if rh else "-",
                                       ("%.3f" % se) if se else "-")
                         for i, (n, rh, se) in enumerate(r["boards"]))
        print("  %-22s %s" % (r["name"][:22], cells))


if __name__ == "__main__":
    main(sys.argv[1:])

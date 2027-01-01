#!/usr/bin/env python3
"""Phase B: how much worse would stopping after k stage-1 units have been?

Phase A (origin.py) maps each seed to the unit its hit came from, via Y1. This joins that
to the per-candidate scores the run already stored in scores/*.json, and reports, for each
prefix k, the best score reachable from seeds originating in units 0..k -- as a fraction of
the full run's best.

What this is and is not -- and the bound runs the strong way. A truncated run re-ranks a
smaller e0 pool, so it does not pick the same seeds. But the pool is the top `extract` by
exp_E, and units 0..k are a *subset* of all units: a candidate from unit j <= k that made
the full run's top `extract` beat all but `extract`-1 entries globally, so within the subset
it can only rank higher and is still in the prefix-k run's pool. Every early-unit seed of
the full run is therefore also available to the prefix-k run, which makes this curve a
**lower** bound on what stopping at k would have scored, not an upper one -- the real
truncated run has these seeds plus others promoted from below the global cut.

Two caveats on that. The seed step takes the top 300 of resopt's 1000, so a prefix-k run
whose pool holds extra candidates could in principle drop one of these from the 300; that is
second order but not zero. And the scores joined here come from the breadth, depth and final
tables, so a seed the full run never deepened contributes only its breadth score. Both
understate the curve, which is the safe direction for a stopping rule.
"""
import bisect, json, mmap, os, re, sys

E_HDR = re.compile(rb"E (\d+) (-?\d+) (\d+) (\d+) recovered")
Y1RE = re.compile(rb"Y1: *(-?\d+)")


def seed_units(run, seeds):
    """seed id -> unit index, by matching Y1 inside e0.log's per-unit E blocks."""
    want = {abs(s["poly"]["Y1"]) for s in seeds}
    found, units = {}, []
    with open(os.path.join(run, "stream", "e0.log"), "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            units = [(m.start(), int(m.group(1)), int(m.group(3)), int(m.group(4)))
                     for m in E_HDR.finditer(mm)]
            starts = [u[0] for u in units]
            for m in Y1RE.finditer(mm):
                v = abs(int(m.group(1)))
                if v in want and v not in found:
                    i = bisect.bisect_right(starts, m.start()) - 1
                    if i >= 0:
                        found[v] = units[i][1]
    by_id = {}
    for s in seeds:
        u = found.get(abs(s["poly"]["Y1"]))
        if u is not None:
            by_id[s["search"]] = u
    return by_id, units


def best_by_prefix(run, by_id, nunits):
    """prefix k -> best score among candidates whose seed came from a unit <= k."""
    best = [0.0] * nunits
    for fname in ("final.json", "depth.json", "breadth.json"):
        p = os.path.join(run, "scores", fname)
        if not os.path.exists(p):
            continue
        try:
            rows = json.load(open(p))
        except Exception:
            continue
        for r in rows:
            sid = r.get("search")
            sc = r.get("score")
            if sc is None:
                sc = r.get("window") or r.get("lattice_score")
            if sid is None or sc is None:
                continue
            # a depth search is "s0002_d3": its origin is the seed it was deepened from
            base = sid.split("_")[0]
            u = by_id.get(sid, by_id.get(base))
            if u is None:
                continue
            try:
                sc = float(sc)
            except (TypeError, ValueError):
                continue
            if sc > best[u]:
                best[u] = sc
    run_best = [0.0] * nunits
    cur = 0.0
    for k in range(nunits):
        cur = max(cur, best[k])
        run_best[k] = cur
    return run_best


def main(runs):
    print("%-30s %5s %6s  %s" % ("run", "units", "best", "best score reachable by prefix (% of full run)"))
    for run in runs:
        name = os.path.basename(run.rstrip("/"))
        try:
            seeds = json.load(open(os.path.join(run, "seeds.json")))
        except Exception:
            continue
        by_id, units = seed_units(run, seeds)
        if not units:
            continue
        n = len(units)
        curve = best_by_prefix(run, by_id, n)
        top = curve[-1]
        if not top:
            print("%-30s %5d  (no joinable scores)" % (name, n))
            continue
        total = units[-1][3] + units[-1][2]
        cum = [(u[3] + u[2]) / total for u in units]
        cells = " ".join("%3.0f" % (100 * curve[k] / top) for k in range(n))
        print("%-30s %5d %6.3g  %s" % (name, n, top, cells))
        print("%-30s %5s %6s  %s" % ("", "", "hits%", " ".join("%3.0f" % (100 * c) for c in cum)))
        sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv[1:])

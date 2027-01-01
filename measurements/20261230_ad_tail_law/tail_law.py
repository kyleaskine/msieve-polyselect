#!/usr/bin/env python3
"""The exp_E tail law, from per_ad.tsv.

Stage 1 keeps the extreme lower tail of exp_E, so what a change to a_d is worth is set by
the tail, not the mean. For a parent with an exponential lower tail of scale theta, the
k-th best sits about theta*ln(k) above the best, so a shift of d nats in the tail is worth
exp(d/theta) times the hits. This prints theta, the equal-rank-fraction comparison between
a run's a_d, and what each costs in hits.

Usage: tail_law.py [per_ad.tsv]
"""
import math, sys

PATH = sys.argv[1] if len(sys.argv) > 1 else "per_ad.tsv"
RANKS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]


def fit(xs, ys):
    """least squares slope, intercept, R^2"""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    ss = sum((y - my) ** 2 for y in ys)
    res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    return b, a, (1 - res / ss if ss else float("nan"))


rows = []
with open(PATH) as fh:
    head = fh.readline().rstrip("\n").split("\t")
    for line in fh:
        t = line.rstrip("\n").split("\t")
        if len(t) == len(head):
            rows.append(dict(zip(head, t)))


def theta(r, lo, hi):
    """slope of exp_E at rank k against ln k, over k in [lo, hi]"""
    xs, ys = [], []
    for k in RANKS:
        if lo <= k <= hi and r["r%d" % k] != "-":
            xs.append(math.log(k))
            ys.append(float(r["r%d" % k]))
    return fit(xs, ys) if len(xs) >= 3 else None


print("=== theta: how steep the tail is (nats per e-fold of rank) ===")
print("  broad = ranks 20-5000, the body of the tail; min = ranks 1-20, where the winner sits\n")
print("  %-24s %9s %7s %7s %8s %7s %7s" % ("run / a_d", "n", "broad", "R2", "min", "R2", "x hits"))
broad, mins = [], []
for r in rows:
    b, m = theta(r, 20, 5000), theta(r, 1, 20)
    if not b or not m or int(r["n"]) < 20000:
        continue
    broad.append(b[0])
    mins.append(m[0])
    print("  %-24s %9s %7.4f %7.4f %8.4f %7.4f %7.2f"
          % (r["name"][:14] + " " + r["a_d"], r["n"], b[0], b[2], m[0], m[2], math.exp(0.1 / m[0])))
broad.sort()
mins.sort()
med = mins[len(mins) // 2]
print("\n  %d a_d with n >= 20000: broad theta %.3f-%.3f, min theta %.3f-%.3f, median min %.4f"
      % (len(mins), broad[0], broad[-1], mins[0], mins[-1], med))
print("  at median min theta: 0.1 nat = %.2fx hits; 2x hits = %.3f nats; 1 nat = %.0fx hits"
      % (math.exp(0.1 / med), med * math.log(2), math.exp(1.0 / med)))

print("\n=== equal rank fraction: each a_d's exp_E at the top 0.2%, against the run's smallest a_d ===")
print("  a positive delta is worse; 'x hits' is exp(delta/theta_min), the extra hits it would")
print("  take to make up the gap at the median min theta above\n")
print("  %-26s %8s %10s %9s %8s %8s" % ("run", "a_d", "mean", "f0.002", "delta", "x hits"))
runs = {}
for r in rows:
    runs.setdefault(r["name"], []).append(r)
for name in sorted(runs):
    rs = [r for r in runs[name] if r["f0.002"] != "-" and int(r["n"]) >= 5000]
    if len(rs) < 2:
        continue
    rs.sort(key=lambda r: int(r["a_d"]))
    base = float(rs[0]["f0.002"])
    best = min(rs, key=lambda r: float(r["f0.002"]))
    for r in rs:
        d = float(r["f0.002"]) - base
        mark = "  <- best tail" if r is best else ""
        print("  %-26s %8s %10.3f %9.3f %+8.3f %8.2f%s"
              % (name[:26], r["a_d"], float(r["mean"]), float(r["f0.002"]),
                 d, math.exp(d / med), mark))
    sp = max(float(r["mean"]) for r in rs) - min(float(r["mean"]) for r in rs)
    print("  %-26s mean exp_E spread across these a_d: %.3f nats" % ("", sp))

# The four AS1464 (C158) A/B arms are one N searched with different a_d, so their rows
# compare directly. They are the only set on disk that isolates a_d at fixed N over a 33x
# range. Their raw e0 extracts no longer exist; these rows are what survives of them.
arms = [r for r in rows if r["name"].startswith("arm_")]
if arms:
    print("\n=== AS1464 (C158): one N, six a_d over a 33x range, the four A/B arms pooled ===")
    print("  The mean barely moves and has no trend; the tail degrades as a_d grows. The mean")
    print("  is not what stage 1 delivers, so the tail is the number that decides.\n")
    print("  %8s %10s %10s %9s %+9s %8s %8s" % ("a_d", "hits", "mean", "f0.002", "d mean", "d tail", "x hits"))
    arms.sort(key=lambda r: int(r["a_d"]))
    m0, t0 = float(arms[0]["mean"]), float(arms[0]["f0.002"])
    for r in arms:
        dm = float(r["mean"]) - m0
        dt = float(r["f0.002"]) - t0
        print("  %8s %10s %10.4f %9.4f %+9.4f %+8.4f %8.2f"
              % (r["a_d"], r["n"], float(r["mean"]), float(r["f0.002"]), dm, dt, math.exp(dt / med)))
    print("\n  mean spread %.3f nats; tail spread %.3f nats; tail cost of the largest a_d %.2fx hits"
          % (max(float(r["mean"]) for r in arms) - min(float(r["mean"]) for r in arms),
             max(float(r["f0.002"]) for r in arms) - min(float(r["f0.002"]) for r in arms),
             math.exp((float(arms[-1]["f0.002"]) - t0) / med)))

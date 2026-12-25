#!/usr/bin/env python3
"""Turn a directory of test-sieve arm outputs into one table, and fit the
MurphyE-to-sieve-time elasticity.

    python3 -I arms_table.py <arm-dir> [qmin qmax width target]

Reads <arm-dir>/arms.tsv (written by pick_arms.py) and <arm-dir>/armN.out
(written by run_arms.sh), and prints `points` and `arms` tables.

Why it re-integrates instead of reading testsieve.sh's projection line: that
line reports GPU days to two decimals, and a C130 band is 0.005 d, so every arm
would print the same 0.01.  The trapezoid here is the same rule, over the same
normalized per-point densities the script prints, at full precision.  Spot-check
`n-relations` against the script's own column to confirm they agree.
"""
import math
import re
import sys

ROW = re.compile(r"^\s{2}(\d{5,})\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\S*)\s+"
                 r"([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\S+)\s*$")
PROJ = re.compile(r"^\s{2}(\d+,\d+)\s+(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(.*)$")


def integrate(dens, lo, hi):
    """Trapezoid with flat extrapolation outside the samples (testsieve.sh)."""
    tot = 0.0
    xs = [d[0] for d in dens]
    for i in range(len(dens) - 1):
        (xa, ya), (xb, yb) = dens[i], dens[i + 1]
        a, b = max(lo, xa), min(hi, xb)
        if b <= a:
            continue
        fa = ya + (yb - ya) * (a - xa) / (xb - xa)
        fb = ya + (yb - ya) * (b - xa) / (xb - xa)
        tot += (fa + fb) / 2 * (b - a)
    if lo < xs[0]:
        tot += dens[0][1] * (min(hi, xs[0]) - lo)
    if hi > xs[-1]:
        tot += dens[-1][1] * (hi - max(lo, xs[-1]))
    return tot


def parse(path, width):
    pts, proj = [], None
    for line in open(path):
        m = ROW.match(line)
        if m:
            q0, pairs, exp, nyield = int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))
            relpair, ms, rels = float(m.group(6)), float(m.group(7)), int(m.group(8))
            bw = m.group(9)
            pts.append(dict(q0=q0, pairs=pairs, exp=exp, nyield=nyield, relpair=relpair,
                            ms=ms, rels=rels, watt=(float(bw) if bw != "n/a" else 0.0),
                            nsecs=exp * ms / 1000.0))
            continue
        m = PROJ.match(line)
        if m and proj is None:
            proj = dict(geom=m.group(1), nrel=float(m.group(2)), days=float(m.group(3)),
                        target=m.group(6).strip())
    return pts, proj


def main():
    d = sys.argv[1].rstrip("/")
    qmin = int(float(sys.argv[2]) * 1e6) if len(sys.argv) > 2 else 2000000
    qmax = int(float(sys.argv[3]) * 1e6) if len(sys.argv) > 3 else 6000000
    width = int(sys.argv[4]) if len(sys.argv) > 4 else 50000
    target = float(sys.argv[5]) * 1e6 if len(sys.argv) > 5 else 20e6

    arms = []
    for line in open(d + "/arms.tsv").read().splitlines()[1:]:
        f = line.split("\t")
        arms.append(dict(arm=f[0], search=f[2], phase=f[3], skew=float(f[5]),
                         window=float(f[6]), murphy=float(f[7]), ratio=float(f[8])))

    print("# points: one line per sampled q interval, width %d, as printed by testsieve.sh" % width)
    print("arm\tmurphyE\tq0\tpairs\texp_pairs\tn_yield\trel_per_pair\tms_per_pair\trel_per_s\tboard_W")
    for a in arms:
        pts, proj = parse("%s/%s.out" % (d, a["arm"].split(".")[0]), width)
        a["pts"], a["proj"] = pts, proj
        for p in pts:
            print("%s\t%.6e\t%d\t%d\t%.1f\t%.1f\t%.2f\t%.3f\t%d\t%.1f"
                  % (a["arm"], a["murphy"], p["q0"], p["pairs"], p["exp"], p["nyield"],
                     p["relpair"], p["ms"], p["rels"], p["watt"]))

    print()
    print("# arms: projection over [%d, %d), target %.0f relations" % (qmin, qmax, target))
    print("arm\tsearch\tphase\tskew\twindow\tmurphyE\tE_ratio\tband_rel\tband_s"
          "\tmean_rel_q\tmean_ms_q\ttarget_q\ttarget_s\ttarget_min\ttime_ratio\tscript_rel\tscript_target")
    base = None
    for a in arms:
        pts = a["pts"]
        if not pts:
            print("%s\tNO POINTS" % a["arm"])
            continue
        rel_dens = sorted((p["q0"], p["nyield"] / width) for p in pts)
        time_dens = sorted((p["q0"], p["nsecs"] / width) for p in pts)
        band_rel = integrate(rel_dens, qmin, qmax)
        band_s = integrate(time_dens, qmin, qmax)
        band_pairs = integrate(sorted((p["q0"], p["exp"] / width) for p in pts), qmin, qmax)
        tq = ts = float("nan")
        if band_rel >= target:
            lo, hi = qmin, qmax
            for _ in range(80):
                mid = (lo + hi) / 2
                if integrate(rel_dens, qmin, mid) < target:
                    lo = mid
                else:
                    hi = mid
            tq, ts = hi, integrate(time_dens, qmin, hi)
        if base is None:
            base = ts
        a["target_s"] = ts
        a["mean_rel_q"] = band_rel / band_pairs
        a["mean_ms_q"] = 1000 * band_s / band_pairs
        print("%s\t%s\t%s\t%.0f\t%.4e\t%.6e\t%.4f\t%.4e\t%.1f\t%.2f\t%.3f\t%.0f\t%.1f\t%.2f\t%.4f\t%.3g\t%s"
              % (a["arm"], a["search"], a["phase"], a["skew"], a["window"], a["murphy"],
                 a["ratio"], band_rel, band_s, band_rel / band_pairs, 1000 * band_s / band_pairs,
                 tq, ts, ts / 60.0, ts / base,
                 a["proj"]["nrel"] if a["proj"] else float("nan"),
                 a["proj"]["target"] if a["proj"] else "-"))

    def fit(name, rows, key, note):
        """log-log least squares of key against MurphyE, with a standard error."""
        rows = [a for a in rows if a.get(key) and a[key] == a[key]]
        if len(rows) < 3:
            print("\n# %s: only %d usable arms, not fitted" % (name, len(rows)))
            return
        xs = [math.log(a["murphy"]) for a in rows]
        ys = [math.log(a[key]) for a in rows]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        pred = [my + slope * (x - mx) for x in xs]
        ss_res = sum((y - q) ** 2 for y, q in zip(ys, pred))
        ss_tot = sum((y - my) ** 2 for y in ys)
        se = math.sqrt(ss_res / (n - 2) / sxx) if n > 2 else float("nan")
        print()
        print("# %s: d(log %s) / d(log MurphyE), %d arms" % (name, key, n))
        print("slope\t%.3f" % slope)
        print("stderr\t%.3f" % se)
        print("r2\t%.4f" % (1 - ss_res / ss_tot if ss_tot else float("nan")))
        print("per_10pct\t%+.1f%%\t# what 10%% more MurphyE predicts for %s" % (
            100 * (1.10 ** slope - 1), key))
        print("# %s" % note)

    fit("yield", arms, "mean_rel_q",
        "slope +1 is 'relations per special-q move with MurphyE one for one'")
    fit("cost per q", arms, "mean_ms_q",
        "slope 0 is 'time per special-q does not depend on the polynomial'")
    fit("sieve time", arms, "target_s",
        "slope -1 is '10% more MurphyE buys 10% less sieve time'")


main()

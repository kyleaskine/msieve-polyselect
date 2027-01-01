#!/usr/bin/env python3
"""Is the scored q band too wide, and does the winner depend on its top?

Read-only over runs/.  Three modes:

  width        each band's relation supply against the job's ideal count
  sensitivity  re-pick every run's winner with the band truncated to a fraction f
  pair         the one test-sieved C208 pair, scored under the identical model

Usage: python3 qband.py {width|sensitivity|pair} [runs-dir]
"""
import json, glob, math, os, re, statistics as st, sys

ROOT = sys.argv[2] if len(sys.argv) > 2 else "/home/kylea/msieve-polyselect/runs"


def load(rd):
    """(logI, J, q points, [(skew, [rel per q point])]) for a run, or None."""
    try:
        s = json.load(open(os.path.join(rd, "settings.json")))
    except Exception:
        return None
    lat, qb = s.get("lattice", ""), s.get("qband", "")
    if not lat or not qb:
        return None
    try:
        log_i, j = (int(x) for x in lat.split(","))
        p = qb.split(",")
        q0, q1, nq = float(p[0]), float(p[1]), int(p[2])
    except Exception:
        return None
    q = [math.floor(q0 + (q1 - q0) * k / (nq - 1)) for k in range(nq)]
    rows = []
    try:
        fh = open(os.path.join(rd, "scores", "final.tsv"))
    except OSError:
        return None
    for line in fh:
        t = line.split("\t")
        if len(t) < 4 + nq:
            continue
        try:
            rows.append((float(t[2]), [float(x) for x in t[4:4 + nq]]))
        except ValueError:
            pass
    return (log_i, j, q, rows, s) if len(rows) >= 20 else None


def cum(q, rel, upto):
    """Trapezoid of rel(q)/log q over [q[0], upto]: relations from sieving that far."""
    total = 0.0
    for k in range(len(q) - 1):
        a, b = q[k], q[k + 1]
        if a >= upto:
            break
        bb = min(b, upto)
        ra = rel[k]
        rb = rel[k] + (rel[k + 1] - rel[k]) * (bb - a) / (b - a)
        total += 0.5 * (bb - a) * (ra / math.log(a) + rb / math.log(bb))
    return total


def specialq(q0, q1, steps=400):
    """Count of special-q in [q0, q1] ~ integral dq/log q; sieving time is per special-q."""
    n = 0.0
    for k in range(steps):
        a = q0 + (q1 - q0) * k / steps
        b = q0 + (q1 - q0) * (k + 1) / steps
        n += (b - a) / math.log(0.5 * (a + b))
    return n


def runs():
    seen = set()
    for fp in sorted(glob.glob(ROOT + "/*/scores/final.tsv") + glob.glob(ROOT + "/*/*/scores/final.tsv")):
        rd = os.path.dirname(os.path.dirname(fp))
        if rd in seen:
            continue
        seen.add(rd)
        L = load(rd)
        if L:
            yield os.path.relpath(rd, ROOT), L


def width():
    print("Relations the scored band supplies, against pi(2^lpbr) + pi(2^lpba).")
    print("A job needs raw relations above its ideal count by the duplicate factor, about 1.3-2x,")
    print("so a ratio near 1.0-1.7 means the band is about the range that will really be sieved.\n")
    print("%-28s %-24s %11s %11s %9s %7s" % ("run", "params", "q range", "special-q", "band rels", "ratio"))
    ratios = []
    for name, (log_i, j, q, rows, s) in runs():
        pr = s.get("params", "")
        if not pr.startswith("job:"):
            continue
        try:
            lpbr, lpba = (float(x) for x in pr[4:].split(",")[:2])
        except Exception:
            continue
        need = 2 ** lpbr / (lpbr * math.log(2)) + 2 ** lpba / (lpba * math.log(2))
        mean_rel = st.median([st.mean(r[1]) for r in rows])
        sq = specialq(q[0], q[-1])
        supply = sq * mean_rel
        ratios.append(supply / need)
        print("%-28s %-24s %4.3g-%-6.3g %11.3g %11.3g %6.2fx"
              % (name[:28], pr, q[0], q[-1], sq, supply, supply / need))
    if not ratios:
        print("\nno runs matched (this mode reads only runs whose params start with 'job:')")
        return
    ratios.sort()
    print("\n%d runs: min %.2fx, median %.2fx, max %.2fx"
          % (len(ratios), ratios[0], st.median(ratios), ratios[-1]))


FS = [round(0.40 + 0.05 * k, 2) for k in range(13)]


def sensitivity():
    print("Winner re-picked with the band truncated at q0 + f*(q1-q0).  f=1.00 is today's score.")
    print("'flips at' is the largest f below 1.00 whose winner differs from today's.")
    print("'lead' is how far today's winner is ahead of that alternative on the full band.\n")
    print("%-28s %11s %11s %11s %9s %9s"
          % ("run", "(I/J)qmin", "winner skew", "alternative", "flips at", "lead"))
    changed = total = 0
    for name, (log_i, j, q, rows, s) in runs():
        total += 1
        ceiling = 2 ** log_i / j * q[0]
        best = lambda up: max(range(len(rows)), key=lambda i: cum(q, rows[i][1], up))
        full = best(q[-1])
        flip = None
        for f in reversed(FS):
            if f < 1.0 and best(q[0] + f * (q[-1] - q[0])) != full:
                flip = f
                break
        if flip is None:
            continue
        changed += 1
        alt = best(q[0] + flip * (q[-1] - q[0]))
        a, b = cum(q, rows[full][1], q[-1]), cum(q, rows[alt][1], q[-1])
        print("%-28s %11.3g %11.3g %11.3g %9.2f %+8.2f%%"
              % (name[:28], ceiling, rows[full][0], rows[alt][0], flip, 100 * (a / b - 1)))
    print("\nwinner changes somewhere in f in [%.2f, 0.95]: %d of %d runs" % (FS[0], changed, total))


def pair():
    a, b = "as3366_c208_union", "as3366_c208_last2"
    La, Lb = load(os.path.join(ROOT, a)), load(os.path.join(ROOT, b))
    if not La or not Lb:
        print("need %s and %s in %s" % (a, b, ROOT))
        return
    if La[2] != Lb[2] or La[0] != Lb[0] or La[1] != Lb[1]:
        print("the two runs were not scored under the same lattice and band")
        return
    log_i, j, q = La[0], La[1], La[2]

    def winner(rd, L):
        skew = None
        for line in open(os.path.join(ROOT, rd, "results", "best.poly")):
            m = re.match(r"^skew: ([\d.]+)", line)
            if m:
                skew = float(m.group(1))
                break
        return min(L[3], key=lambda r: abs(r[0] - skew)), skew

    (ua, usk), (ub, bsk) = winner(a, La), winner(b, Lb)
    print("The one test-sieved pair, both runs at lattice %d,%d and qband %g-%g." % (log_i, j, q[0], q[-1]))
    print("realizable skew (2^I/J)q: %.3g at qmin, %.3g at qmax\n" % (2 ** log_i / j * q[0], 2 ** log_i / j * q[-1]))
    print("%-18s skew %.3g" % (a, usk))
    print("%-18s skew %.3g\n" % (b, bsk))
    print("%12s %12s %12s %9s %12s" % ("q", a[:12], b[:12], "per q", "cumulative"))
    for k in range(len(q)):
        c = "%.4f" % (cum(q, ub[1], q[k]) / cum(q, ua[1], q[k])) if k else "-"
        print("%12.3g %12.4g %12.4g %9.4f %12s" % (q[k], ua[1][k], ub[1][k], ub[1][k] / ua[1][k], c))
    print("\nband score truncated at f:")
    for f in (0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 1.0):
        up = q[0] + f * (q[-1] - q[0])
        r = cum(q, ub[1], up) / cum(q, ua[1], up)
        print("  f=%.2f (q=%.3g): %s/%s = %.4f -> %s wins"
              % (f, up, b[:12], a[:12], r, b if r > 1 else a))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("width", "sensitivity", "pair"):
        print(__doc__)
        sys.exit(2)
    {"width": width, "sensitivity": sensitivity, "pair": pair}[mode]()

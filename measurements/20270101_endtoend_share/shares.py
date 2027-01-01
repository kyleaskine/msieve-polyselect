#!/usr/bin/env python3
"""Both tables in this directory's README, from finished cuda-factor jobs.

Per-stage seconds come from each job's state.json. The within-polyselect split comes from
mtimes of the checkpoints the pipeline writes one per step, so it is the wall time between
steps finishing, not instrumented timing: a step that waited on the card is charged for the
wait, which is the number that matters for end-to-end share but is not a kernel time.
"""
import glob, json, os, sys

JOBS = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/code/cuda-factor/jobs")

rows = []
for sj in glob.glob(os.path.join(JOBS, "*", "state.json")):
    try:
        d = json.load(open(sj))
    except Exception:
        continue
    st = d.get("stages", {})
    g = lambda k: (st.get(k) or {}).get("seconds")
    p, s, po = g("poly"), g("sieve"), g("post")
    if p is None:
        continue
    tot = sum(x for x in (p, s, po) if x)
    rows.append((len(str(d.get("n", ""))), os.path.basename(os.path.dirname(sj)), p, s, po, tot))
rows.sort()
print("%-5s %-28s %9s %9s %9s %9s %7s" % ("dig", "job", "poly s", "sieve s", "post s", "total s", "poly%"))
for dig, j, p, s, po, tot in rows:
    print("%-5d %-28s %9.1f %9s %9s %9.1f %6.1f%%"
          % (dig, j[:28], p, ("%.1f" % s) if s else "-", ("%.1f" % po) if po else "-",
             tot, 100 * p / tot if tot else 0))

STEPS = [("stage1", "logs/stage1.log"), ("e0", "logs/stream.log"), ("resopt", "logs/resopt.log"),
         ("breadth", "checkpoints/breadth"), ("depth", "checkpoints/depth"),
         ("murphy", "checkpoints/murphy"), ("export", "results/report.txt")]
print()
print("within polyselect (seconds, and share of polyselect):")
for dig, j, p, s, po, tot in rows:
    d = os.path.join(JOBS, j, "polysel")
    if not os.path.isdir(d):
        continue
    ev = sorted((os.path.getmtime(f), f) for f in glob.glob(os.path.join(d, "**", "*"), recursive=True)
                if os.path.isfile(f))
    if not ev:
        continue
    t0, tend = ev[0][0], ev[-1][0]
    span = tend - t0
    if span <= 0:
        continue
    out, prev = [], 0.0
    for name, pat in STEPS:
        m = [t for t, f in ev if pat in f]
        if not m:
            continue
        t = max(m) - t0
        out.append("%s %.0f(%.0f%%)" % (name, t - prev, 100 * (t - prev) / span))
        prev = t
    print("  C%-4d %-26s total %6.0fs | %s" % (dig, j[:26], span, "  ".join(out)))

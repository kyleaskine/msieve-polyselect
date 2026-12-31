#!/usr/bin/env python3
"""Reproduce the report.txt line that src/driver/pipeline_cmd.cpp now writes.

It reads results/summary.json, whose "finalists" array is exactly the `validated`
vector the export step iterates, so this prints what a run would have said.

Usage: python3 report_line.py [runs-dir]
"""
import glob, json, math, os, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/home/kylea/msieve-polyselect/runs"


def g(fmt, x):
    """CADO/this project's %g formatting, as fmt_g() produces it."""
    return ("%" + fmt) % x


for fp in sorted(glob.glob(ROOT + "/*/results/summary.json") + glob.glob(ROOT + "/*/*/results/summary.json")):
    try:
        s = json.load(open(fp))
    except Exception:
        continue
    st = s.get("settings", {})
    lat, qb = st.get("lattice", ""), st.get("qband", "")
    fin = s.get("finalists") or []
    if not lat or not qb or not fin:
        continue
    try:
        log_i, j = (int(x) for x in lat.split(","))
        qmin = float(qb.split(",")[0])
    except Exception:
        continue
    ceiling = 2.0 ** log_i / j * qmin
    win = fin[0]
    win_skew = abs(float(win["poly"]["skew"]))
    # finalists holds each polynomial once per skew configuration, so a row differing from
    # the winner only in skew is the winner itself: match on the coefficients, as the code does.
    def same_poly(a, b):
        return all(str(a["poly"][m]) == str(b["poly"][m]) for m in ("Y0", "Y1", "c0", "c1", "c2", "c3", "c4", "c5"))

    flat = None
    for r in fin:
        if (abs(float(r["poly"]["skew"])) <= ceiling and not same_poly(r, win)
                and (flat is None or float(r["score"]) > float(flat["score"]))):
            flat = r
    line = "Realizable skew at qmin ((2^logI/J)q): %s; winner skew %s" % (g(".4g", ceiling), g(".4g", win_skew))
    if win_skew <= ceiling:
        line += " (within it)"
    elif flat is None or not float(flat["score"]) > 0:
        line += " (above it; no finalist under it)"
    else:
        line += " (above it); lead over the best finalist under it (skew %s): %s%%" % (
            g(".4g", abs(float(flat["poly"]["skew"]))),
            g(".3g", 100.0 * (float(win["score"]) / float(flat["score"]) - 1.0)))
    print("%-28s %s" % (os.path.relpath(os.path.dirname(os.path.dirname(fp)), ROOT)[:28], line))

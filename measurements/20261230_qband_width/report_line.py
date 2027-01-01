#!/usr/bin/env python3
"""Reproduce the report.txt line that src/driver/skew_note.cpp now writes.

It reads results/summary.json, whose "finalists" array is exactly the `validated`
vector the export step iterates, so this prints what a run would have said.

Usage: python3 report_line.py [runs-dir]
"""
import glob, json, math, os, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/home/kylea/msieve-polyselect/runs"

# Mirrors of src/driver/skew_note.cpp's two constexprs, which that file declares together just
# above the note's branches. Nothing checks this copy against the C++, so a retune has to
# change both; they are named alike to make a mismatch easy to see in a diff. The branch order
# below mirrors it too -- tolerance before floor, because the small tiers' ceilings are under
# the floor and a winner can satisfy both tests at once.
kTolerance = 2.0
kSkewFloor = 2.0e6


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
    # Mirror parse_lattice/parse_qband in src/driver/skew_note.cpp: where they reject,
    # polyselect prints no line at all, so this substitute must skip the run rather than
    # compute a ceiling the program would never have shown (and J of 0 would divide by zero).
    try:
        log_i, j = (int(x) for x in lat.split(","))
        qmin_s, qmax_s, points_s = qb.split(",")
        qmin, qmax = float(qmin_s), float(qmax_s)
        # int(), not int(float()): polyselect parses this field with %d and rejects anything
        # else, so "4e6,9e6,5.5" must skip the run here too rather than truncate to 5.
        points = int(points_s)
    except Exception:
        continue
    if not (2 <= log_i <= 30 and j >= 1):
        continue
    if not (3 <= qmin < qmax <= 2.0 ** 52 and 2 <= points <= 10000
            and (qmax - qmin) / (points - 1) >= 1):
        continue
    ceiling = 2.0 ** log_i / j * qmin
    win = fin[0]
    win_skew = abs(float(win["poly"]["skew"]))
    # finalists holds each polynomial once per skew configuration, so a row differing from
    # the winner only in skew is the winner itself: match on the coefficients, as the code does.
    def same_poly(a, b):
        return all(str(a["poly"][m]) == str(b["poly"][m]) for m in ("Y0", "Y1", "c0", "c1", "c2", "c3", "c4", "c5"))

    # flat: the best scoring OTHER polynomial under the ceiling. any_under also counts the
    # winner's own lower-skew rows, so the two absent-flat cases can be told apart.
    flat, any_under = None, False
    for r in fin:
        if abs(float(r["poly"]["skew"])) > ceiling:
            continue
        # any_under answers "is anything under the ceiling", so it must not depend on the
        # score filter; the filter stays on the flat selection. Mirrors skew_note.cpp.
        any_under = True
        if not float(r["score"]) > 0:
            continue
        if not same_poly(r, win) and (flat is None or float(r["score"]) > float(flat["score"])):
            flat = r
    line = "Realizable skew at qmin ((2^logI/J)q): %s; winner skew %s, %sx it" % (
        g(".4g", ceiling), g(".4g", win_skew), g(".4g", win_skew / ceiling))
    if win_skew <= ceiling:
        line += " (within it)"
    elif win_skew <= kTolerance * ceiling:
        line += (" (above it, but within the measured flat region, which reaches about %sx)"
                 % g(".3g", kTolerance))
    elif win_skew <= kSkewFloor:
        line += " (above it, but a skew this low does not bind)"
    elif flat is None:
        line += (" (above it; only the winner's own lower-skew rows are under it)" if any_under
                 else " (above it; nothing in the pool is under it)")
    else:
        line += "; lead over the best finalist under it (skew %s): %s%%" % (
            g(".4g", abs(float(flat["poly"]["skew"]))),
            g(".3g", 100.0 * (float(win["score"]) / float(flat["score"]) - 1.0)))
    print("%-28s %s" % (os.path.relpath(os.path.dirname(os.path.dirname(fp)), ROOT)[:28], line))

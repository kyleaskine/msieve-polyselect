#!/usr/bin/env python3
"""Does the scoring-parameter mismatch change what polyselect picks?

The pipeline ranks with the `sieve` table of polyselect-defaults.json (Gimarel's
ggnfs parameters); cuda-sieve's --auto then picks its own lpb, geometry and q band.
This rescores the saved candidates of a finished run under both parameter sets and
compares the orderings:

  finalists  results/finalists.poly, the last ranking that picks the winner
  screen     scores/breadth.json, the band screen that promotes depth families

Usage: rescore_ab.py ROOT [JOB ...]   (ROOT as in summarize.py)
Needs build/polyselect; CPU only, nice 19.
"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
POLY = os.environ.get("POLYSELECT", os.path.join(HERE, "..", "..", "..", "build", "polyselect"))


def params_pair(jd):
    pl = open(os.path.join(jd, "polyselect.log")).read()
    m = re.search(r"job:(\d+),(\d+),(\d+),(\d+)\s+--lattice (\d+),(\d+)\s+--qband (\d+),(\d+),(\d+)", pl)
    sl_path = os.path.join(jd, "sieve.log")
    if not (m and os.path.exists(sl_path)):
        return None, None
    scored = dict(lpbr=int(m[1]), lpba=int(m[2]), logI=int(m[5]), J=int(m[6]),
                  q0=int(m[7]), q1=int(m[8]), area_q=int(m[4]))
    sl = open(sl_path).read()
    a = re.search(r"lpbr / lpba: (\d+) / (\d+)", sl)
    g = re.search(r"geometry:\s+logI=(\d+), J=(\d+)", sl)
    b = re.search(r"band:\s+qmin=(\d+) \(proj qmax ~([\d.]+)M", sl)
    if not (a and g and b):
        return scored, None
    actual = dict(lpbr=int(a[1]), lpba=int(a[2]), logI=int(g[1]), J=int(g[2]),
                  q0=int(b[1]), q1=int(float(b[2]) * 1e6), area_q=int(b[1]))
    return scored, actual


def score(path, p):
    """polyselect score at each record's own skew: (band score, skew, MurphyE)."""
    area = 2 ** (2 * p["logI"] - 1) * p["area_q"]
    cmd = ["nice", "-n", "19", POLY, "score", "-t", "4", "-useskew",
           "-Bf", repr(float(2 ** p["lpba"])), "-Bg", repr(float(2 ** p["lpbr"])),
           "-area", repr(float(area)), "-lattice", f"{p['logI']},{p['J']}",
           "-qband", f"{p['q0']},{p['q1']},7", path]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"polyselect score failed: {out.stderr.strip()[:200]}")
    rows = [l.split("\t") for l in out.stdout.strip().splitlines()]
    return [(int(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in rows]


def fmt(p):
    return f"lpb {p['lpbr']}/{p['lpba']}  logI {p['logI']},{p['J']}  q {p['q0']/1e6:.2f}-{p['q1']/1e6:.2f}M"


def finalists(jd, scored, actual, out):
    fin = os.path.join(jd, "polysel", "results", "finalists.poly")
    if not os.path.exists(fin):
        return
    labels = [l.strip()[2:] for l in open(fin) if l.startswith("#")]
    s, a = score(fin, scored), score(fin, actual)
    amap = {r[0]: r for r in a}
    ws, wa = max(s, key=lambda r: r[1]), max(a, key=lambda r: r[1])
    short = (wa[1] - amap[ws[0]][1]) / wa[1] * 100
    near = sum(1 for r in a if r[1] >= wa[1] * 0.995)
    out.append(f"  finalists ({len(s)} records)")
    out.append(f"    picked under scored params : #{ws[0]:3d} {labels[ws[0]][:56]:56s} band {ws[1]:.4e}")
    out.append(f"    best under actual params   : #{wa[0]:3d} {labels[wa[0]][:56]:56s} band {wa[1]:.4e}")
    out.append(f"    the picked one, rescored   : band {amap[ws[0]][1]:.4e}  shortfall {short:.2f}%"
               f"   MurphyE {amap[ws[0]][3]:.4e} vs best {max(r[3] for r in a):.4e}")
    out.append(f"    records within 0.5% of the actual-param best: {near}")


def screen(jd, scored, actual, out):
    bj = os.path.join(jd, "polysel", "scores", "breadth.json")
    if not os.path.exists(bj):
        return
    rows = json.load(open(bj))
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"screen_{os.path.basename(jd)}.poly")
    with open(tmp, "w") as f:
        for r in rows:
            p = r["poly"]
            f.write(f"n: {p['n']}\nskew: {p['skew']!r}\nY0: {p['Y0']}\nY1: {p['Y1']}\n")
            for i in range(6):
                f.write(f"c{i}: {p['c%d' % i]}\n")
            f.write("\n")
    nfam = int(re.search(r"(\d+) depth families", open(os.path.join(jd, "polyselect.log")).read())[1])
    s, a = score(tmp, scored), score(tmp, actual)
    os.unlink(tmp)
    searches = [r["search"] for r in rows]
    def by_search(vals):
        best = {}
        for name, v in zip(searches, vals):
            best[name] = max(best.get(name, -1.0), v)
        return sorted(best.items(), key=lambda kv: -kv[1])
    rec = by_search([r["score"] for r in rows])
    new = by_search([r[1] for r in s])
    act = by_search([r[1] for r in a])
    promoted, best_act = {k for k, _ in rec[:nfam]}, {k for k, _ in act[:nfam]}
    kept = max(v for k, v in act if k in promoted)
    out.append(f"  breadth screen ({len(rows)} rows, {len(set(searches))} seeds, {nfam} promoted)")
    out.append(f"    recorded screen top{nfam}      : {[k for k, _ in rec[:nfam]]}")
    out.append(f"    rescored, scored params top{nfam}: {[k for k, _ in new[:nfam]]}")
    out.append(f"    rescored, actual params top{nfam}: {[k for k, _ in act[:nfam]]}")
    out.append(f"    same seeds promoted: {len(promoted & best_act)}/{nfam}; "
               f"best promoted seed under actual params {kept:.4e} vs overall {act[0][1]:.4e} "
               f"(shortfall {(act[0][1]-kept)/act[0][1]*100:.2f}%)")


def main():
    root = sys.argv[1]
    want = sys.argv[2:]
    for d in sorted(os.listdir(root)):
        jd = os.path.join(root, d)
        if want and d not in want:
            continue
        if not os.path.isdir(os.path.join(jd, "polysel")):
            continue
        scored, actual = params_pair(jd)
        if not (scored and actual):
            continue
        out = [f"== {d}", f"  scored: {fmt(scored)}", f"  actual: {fmt(actual)}"]
        finalists(jd, scored, actual, out)
        screen(jd, scored, actual, out)
        print("\n".join(out))


if __name__ == "__main__":
    main()

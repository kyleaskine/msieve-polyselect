#!/usr/bin/env python3
"""Composite-p parity between the raw hits and the e0 shortlist. CPU only."""
import statistics
import sys
from pathlib import Path

JOBS = ["c159", "c177", "c189", "c193", "c197"]
OUT = Path("build/composite_p")


def read(path):
    rows = []
    for i, line in enumerate(path.read_text().splitlines()):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        rows.append({
            "cls": int(f[0]), "p1": int(f[1]), "p2": int(f[2]), "q": int(f[3]),
            "sign": int(f[4]), "nu": float(f[5]), "c5": f[6], "Y1": f[7],
            "rank": len(rows) + 1,
        })
    return rows


def share(rows):
    comp = sum(1 for r in rows if r["cls"] < 2)
    return comp, len(rows), (100.0 * comp / len(rows) if rows else 0.0)


def odds(a, b):
    """odds ratio of composite membership: a=(comp,total) top, b=(comp,total) corpus"""
    ac, at = a
    bc, bt = b
    ap, bp = at - ac, bt - bc
    if ac == 0 or ap == 0 or bc == 0 or bp == 0:
        return float("nan")
    return (ac / ap) / (bc / bp)


def quartile_edges(vals):
    v = sorted(vals)
    if len(v) < 4:
        return []
    return [v[len(v) // 4], v[len(v) // 2], v[3 * len(v) // 4]]


def bucket(x, edges):
    return sum(1 for e in edges if x > e)


def med(xs, fmt):
    """statistics.median raises on an empty list, which would abort the whole report after
    printing part of a table. A job whose top 1000 holds no row of one class is a real
    possibility -- the percentages below already guard it with max(1, len(...)) -- and "n/a"
    is the honest answer for it."""
    return format(statistics.median(xs), fmt) if xs else "n/a"


def main():
    print("# Scan 1: composite-p parity, raw hits against the e0 best 1,000")
    print()
    print("| job | corpus sampled | corpus composite | top 1000 composite | odds ratio |")
    print("|---|---:|---:|---:|---:|")
    tot_top = [0, 0]
    tot_cor = [0, 0]
    per_job = {}
    for j in JOBS:
        cf, tf = OUT / f"{j}.corpus.txt", OUT / f"{j}.top.txt"
        if not cf.exists() or not tf.exists():
            continue
        cor, top = read(cf), read(tf)
        per_job[j] = (cor, top)
        cc, cn, cp = share(cor)
        tc, tn, tp = share(top)
        tot_cor[0] += cc; tot_cor[1] += cn
        tot_top[0] += tc; tot_top[1] += tn
        print(f"| {j} | {cn:,} | {cc:,} ({cp:.2f}%) | {tc} of {tn} ({tp:.2f}%) | "
              f"{odds((tc, tn), (cc, cn)):.3f} |")
    print(f"| **all five** | {tot_cor[1]:,} | {tot_cor[0]:,} "
          f"({100.0*tot_cor[0]/tot_cor[1]:.2f}%) | {tot_top[0]} of {tot_top[1]} "
          f"({100.0*tot_top[0]/tot_top[1]:.2f}%) | "
          f"{odds(tuple(tot_top), tuple(tot_cor)):.3f} |")

    # --- metric 2: Mantel-Haenszel across (job, c5, sign, |nu| quartile) ---
    num = den = 0.0
    strata = 0
    for j, (cor, top) in per_job.items():
        c5s = {r["c5"] for r in cor} | {r["c5"] for r in top}
        for c5 in c5s:
            for sg in (-1, 1):
                base = [r for r in cor if r["c5"] == c5 and r["sign"] == sg]
                head = [r for r in top if r["c5"] == c5 and r["sign"] == sg]
                if not base or not head:
                    continue
                edges = quartile_edges([r["nu"] for r in base])
                for qb in range(4):
                    bb = [r for r in base if bucket(r["nu"], edges) == qb]
                    hh = [r for r in head if bucket(r["nu"], edges) == qb]
                    if not bb or not hh:
                        continue
                    a = sum(1 for r in hh if r["cls"] < 2)
                    b = len(hh) - a
                    c = sum(1 for r in bb if r["cls"] < 2)
                    d = len(bb) - c
                    n = a + b + c + d
                    if n == 0:
                        continue
                    num += a * d / n
                    den += b * c / n
                    strata += 1
    print()
    print(f"**Mantel-Haenszel odds ratio** across {strata} strata of "
          f"(job, c5, sign(nu), |nu| quartile): "
          f"**{num/den:.3f}**" if den else "no strata")

    # --- metric 3: rank of composite vs prime+prime inside the top 1000 ---
    print()
    print("| job | median e0 rank, composite | median e0 rank, prime+prime |")
    print("|---|---:|---:|")
    for j, (_, top) in per_job.items():
        cr = [r["rank"] for r in top if r["cls"] < 2]
        pr = [r["rank"] for r in top if r["cls"] == 2]
        print(f"| {j} | {med(cr, '.0f')} (n={len(cr)}) | "
              f"{med(pr, '.0f')} (n={len(pr)}) |")

    # --- metric 4: does the composite class sit elsewhere in nu? ---
    print()
    print("| job | median abs(nu) composite | median abs(nu) prime+prime | "
          "negative-nu share composite | negative-nu share prime+prime |")
    print("|---|---:|---:|---:|---:|")
    for j, (cor, _) in per_job.items():
        cv = [r["nu"] for r in cor if r["cls"] < 2]
        pv = [r["nu"] for r in cor if r["cls"] == 2]
        cneg = 100.0 * sum(1 for r in cor if r["cls"] < 2 and r["sign"] < 0) / max(1, len(cv))
        pneg = 100.0 * sum(1 for r in cor if r["cls"] == 2 and r["sign"] < 0) / max(1, len(pv))
        print(f"| {j} | {med(cv, '.4e')} | {med(pv, '.4e')} | "
              f"{cneg:.1f}% | {pneg:.1f}% |")


main()

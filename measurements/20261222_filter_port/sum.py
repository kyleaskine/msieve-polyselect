#!/usr/bin/env python3
"""Summarise the production filter A/B.

  python3 -I measurements/20261222_filter_port/sum.py [build/filter_port_ab/results.txt]

Reports, per window, each arm's median wall time and range, the paired per-round ratio
(the figure to quote, since it cancels drift in machine load) and how many rounds the
Bloom won. A round counts only when both arms of it produced the window's expected hit
set; a MISMATCH line is reported and excluded, because a timing comparison between two
different hit sets means nothing.
"""
import statistics
import sys
from collections import defaultdict


def main(path):
    rows = defaultdict(dict)          # (window) -> {round: {arm: wall}}
    shas = defaultdict(set)
    bad = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        if len(f) < 7:
            continue
        r, w, arm, wall, polys, sha = f[0], f[1], f[2], f[3], f[4], f[5]
        if "MISMATCH" in line or wall == "FAIL":
            bad.append(f"round {r} {w} {arm}: {line.strip()}")
            continue
        rows[w].setdefault(int(r), {})[arm] = float(wall)
        shas[w].add(sha)

    for w in sorted(rows):
        per = rows[w]
        paired = {r: a for r, a in per.items() if "bloom" in a and "packed" in a}
        print(f"\n=== {w} ===   hit hash {sorted(shas[w])}")
        for arm in ("packed", "bloom"):
            v = sorted(a[arm] for a in per.values() if arm in a)
            if v:
                print(f"  {arm:7} n={len(v)}  median {statistics.median(v):8.2f} s"
                      f"   min {v[0]:8.2f}   max {v[-1]:8.2f}")
        if paired:
            ratios = [paired[r]["packed"] / paired[r]["bloom"] for r in sorted(paired)]
            wins = sum(1 for x in ratios if x > 1.0)
            print(f"  paired packed/bloom: median {statistics.median(ratios):.4f}x, "
                  f"bloom faster in {wins} of {len(ratios)} rounds")
            print("  per round: " + " ".join(f"{x:.3f}" for x in ratios))
        if len(shas[w]) > 1:
            print(f"  ** the arms disagree on the hit set: {sorted(shas[w])}")
    if bad:
        print("\nexcluded:")
        for b in bad:
            print("  " + b)


main(sys.argv[1] if len(sys.argv) > 1 else "build/filter_port_ab/results.txt")

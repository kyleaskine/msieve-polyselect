#!/usr/bin/env python3
"""Wall A/B of item 4 step 1, from wall_ab.sh's results file.

Two estimators, because the noise here is one-sided: contention only ever makes a run
slower, never faster. The median of per-round paired ratios is the headline, and the ratio
of each arm's fastest round is the check on it -- if a few contended rounds are carrying
the result, the two disagree.
"""
import statistics
import sys
from collections import defaultdict

rows = defaultdict(dict)
for line in open(sys.argv[1] if len(sys.argv) > 1 else "build/hensel_wall_ab/results.txt"):
    if line.startswith("#") or not line.strip():
        continue
    f = line.split()
    if len(f) < 5 or f[3] == "FAIL":
        print("skipping:", line.strip())
        continue
    rows[f[1]][(int(f[0]), f[2])] = float(f[3])

print(f"{'window':8} {'rounds':>6} {'med x':>7} {'min x':>7}  "
      f"{'hensel0 s':>22}  {'hensel1 s':>22}")
for w in sorted(rows, key=lambda w: int(w[1:])):
    d = rows[w]
    rounds = sorted({r for r, _ in d})
    ratios, a0, a1 = [], [], []
    for r in rounds:
        x, y = d.get((r, "hensel0")), d.get((r, "hensel1"))
        if x and y:
            ratios.append(x / y); a0.append(x); a1.append(y)
    if not ratios:
        continue
    print(f"{w:8} {len(ratios):6d} {statistics.median(ratios):7.4f} "
          f"{min(a0) / min(a1):7.4f}  {min(a0):8.1f}-{max(a0):<13.1f}  "
          f"{min(a1):8.1f}-{max(a1):<13.1f}")
    print(f"{'':8} per round: " + "  ".join(f"r{r}={v:.4f}" for r, v in zip(rounds, ratios)))

#!/usr/bin/env python3
"""Per-a_d order statistics of effort-0 exp_E, from a run's stream/e0.log.

exp_E = lognorm + expected_rotation_gain (src/score/stats.cpp:136) and lower is better;
it is the key the e0 ranking sorts on (src/driver/pyformats.h:95). What survives stage 1
is the extreme lower tail of this distribution, so the summary keeps the order statistics
the tail law needs, not the hits.

Usage: summarize_e0.py NAME stream/e0.log [stream/e0.log ...]   > one TSV row per a_d
       summarize_e0.py --extract[=COL] NAME extract.txt          (a_d in field 1, exp_E in
                                                                field COL, default 2)

Emits: name, a_d, n, mean, sd, then exp_E at ranks 1,2,5,10,20,50,100,200,500,1000,2000,5000
and at rank fractions 0.001, 0.002, 0.005, 0.01 (rank = ceil(frac*n)), counting from the
best. "-" where n is too small for that rank.
"""
import math, re, sys

RANKS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
FRACS = [0.001, 0.002, 0.005, 0.01]
HEAD = (["name", "a_d", "n", "mean", "sd"] + ["r%d" % r for r in RANKS]
        + ["f%g" % f for f in FRACS])


def read_log(paths):
    """(a_d, exp_E) from e0.log: '# c5: <a_d>' then '# side 1 ... exp_E <x>, ...'."""
    ad = None
    for p in paths:
        with open(p, errors="replace") as fh:
            for line in fh:
                if line.startswith("# c5:"):
                    ad = line.split(":", 1)[1].strip()
                elif ad is not None and "exp_E" in line:
                    m = re.search(r"exp_E\s+(-?[\d.]+(?:[eE][-+]?\d+)?)", line)
                    if m:
                        yield ad, float(m.group(1))
                        ad = None


def read_extract(paths, col=2):
    """field 1 is a_d, field `col` is exp_E. The arm extracts are
    a_d, lognorm, exp_E, alpha, proj, so they need col=3; the HIST files are a_d, exp_E."""
    for p in paths:
        with open(p, errors="replace") as fh:
            for line in fh:
                t = line.split()
                if len(t) >= col:
                    try:
                        yield t[0], float(t[col - 1])
                    except ValueError:
                        pass


def main():
    args = sys.argv[1:]
    extract, col = False, 2
    if args and args[0].startswith("--extract"):
        extract = True
        if "=" in args[0]:
            col = int(args[0].split("=", 1)[1])
        args = args[1:]
    if len(args) < 2:
        print(__doc__)
        return 2
    name, paths = args[0], args[1:]
    by = {}
    for ad, x in (read_extract(paths, col) if extract else read_log(paths)):
        by.setdefault(ad, []).append(x)
    print("\t".join(HEAD))
    for ad in sorted(by, key=lambda a: int(a) if a.lstrip("-").isdigit() else 0):
        v = sorted(by[ad])  # ascending: v[0] is the best
        n = len(v)
        mean = sum(v) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0
        cells = ["%.4f" % v[r - 1] if n >= r else "-" for r in RANKS]
        cells += ["%.4f" % v[max(1, math.ceil(f * n)) - 1] if n >= 1 / f else "-" for f in FRACS]
        print("\t".join([name, ad, str(n), "%.4f" % mean, "%.4f" % sd] + cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())

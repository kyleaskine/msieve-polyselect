#!/usr/bin/env python3
"""Does the closed form for projective alpha predict what stage 1 actually produces?

For p^e exactly dividing a_d (the leading coefficient), the expected projective alpha
contributed by p is

    E[alpha_proj(p^e || a_d)] = -(log p / (p - 1)) * (1 - p^-e)

summed over the prime powers of a_d. Its marginal value per step up a prime power is 1/p^e,
which is what makes the classic ladder 60, 420, 840, 2520, 27720, 360360 a ladder.

This compares the formula's prediction against the mean projective alpha of every effort-0
hit of the AS1464 (C158) A/B arms, which searched six a_d at one N.

Usage: alpha_proj.py EXTRACT [EXTRACT ...]   (a_d, lognorm, exp_E, alpha, proj per line)
"""
import math, sys
from collections import defaultdict


def factor(n):
    f, d = {}, 2
    while d * d <= n:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f


def predicted(ad):
    return -sum(math.log(p) / (p - 1) * (1 - p ** -e) for p, e in factor(ad).items())


tot, cnt = defaultdict(float), defaultdict(int)
lognorm, expe = defaultdict(float), defaultdict(float)
for path in sys.argv[1:]:
    with open(path, errors="replace") as fh:
        for line in fh:
            t = line.split()
            if len(t) >= 5:
                try:
                    tot[int(t[0])] += float(t[4])
                    lognorm[int(t[0])] += float(t[1])
                    expe[int(t[0])] += float(t[2])
                    cnt[int(t[0])] += 1
                except ValueError:
                    pass
if not cnt:
    print(__doc__)
    sys.exit(2)

print("Mean projective alpha of every effort-0 hit, against the closed form.\n")
print("  %8s %10s %12s %12s %9s" % ("a_d", "hits", "measured", "predicted", "diff"))
base = min(cnt)
for ad in sorted(cnt):
    m = tot[ad] / cnt[ad]
    print("  %8d %10d %12.4f %12.4f %+9.4f" % (ad, cnt[ad], m, predicted(ad), m - predicted(ad)))
print("\n  Differences between a_d (the formula is a per-prime expectation, so the level carries")
print("  an offset; the differences are what it claims to predict):\n")
print("  %18s %12s %12s %9s" % ("pair", "measured", "predicted", "diff"))
ads = sorted(cnt)
worst = 0.0
for ad in ads[1:]:
    dm = tot[ad] / cnt[ad] - tot[base] / cnt[base]
    dp = predicted(ad) - predicted(base)
    worst = max(worst, abs(dm - dp))
    print("  %18s %12.4f %12.4f %+9.4f" % ("%d -> %d" % (base, ad), dm, dp, dm - dp))
print("\n  worst disagreement over a %.3f-nat range: %.4f nats"
      % (max(predicted(a) for a in ads) - min(predicted(a) for a in ads), worst))

# Why the projective gain does not reach exp_E. exp_E = lognorm + expected_rotation_gain,
# and expected_rotation_gain = proj_alpha + expected_alpha(log S) + incr (stats.cpp:101), so
#     d exp_E = d lognorm + d proj + d (the rest of the rotation gain).
# A larger a_d buys lognorm and projective alpha and pays for both in rotation room.
print("\n=== why it does not reach exp_E: the mean decomposition, against the smallest a_d ===\n")
print("  %8s %10s %10s %10s %10s %10s" % ("a_d", "lognorm", "d lognorm", "d proj", "d rest", "d exp_E"))
for ad in sorted(cnt):
    dl = lognorm[ad] / cnt[ad] - lognorm[base] / cnt[base]
    dp = tot[ad] / cnt[ad] - tot[base] / cnt[base]
    de = expe[ad] / cnt[ad] - expe[base] / cnt[base]
    print("  %8d %10.4f %+10.4f %+10.4f %+10.4f %+10.4f" % (ad, lognorm[ad] / cnt[ad], dl, dp, de - dl - dp, de))
print("\n  Each row is an identity: d lognorm + d proj + d rest = d exp_E. The first two are")
print("  gains and the third is what they cost; across a 33x range of a_d they nearly cancel.")

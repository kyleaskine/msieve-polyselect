#!/usr/bin/env python3
"""Net cost of a_d per nat, from phase 1 (rate) and phase 2 (tail position).

    tail shift per nat of ln(a_d)      c       (phase 2, at several tail depths)
    rate gain per nat of ln(a_d)       r       (phase 1, interleaved)
    what a nat of tail is worth        theta   (slope of exp_E vs ln rank, ranks 1-20)
    net cost per nat                   c - theta*r
    include p at exponent e+1 while    p^(e+1) < 1/net

Every arm ran at the SAME effective stage-1 norm (7.6e29, below 1637.8*m0^0.7 for every a_d
here), so none of this is the norm cap that contaminated the published 720720 arm.
"""
import math, os, statistics as st

W = "/home/kylea/msieve-polyselect/build/adtest2"


def factor(n):
    f, d = {}, 2
    while d * d <= n:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1; n //= d
        d += 1
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f


def alpha_proj(ad):
    return sum(-(math.log(p) / (p - 1)) * (1 - p ** -e) for p, e in factor(ad).items())


def fit(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss = sum((y - my) ** 2 for y in ys)
    res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    se = math.sqrt(res / (n - 2) / sxx) if n > 2 and sxx else float("nan")
    return b, a, (1 - res / ss if ss else float("nan")), se


# ---- phase 1: the rate exponent r ---------------------------------------------------
print("=== phase 1: hit rate against a_d (interleaved, serpentine within each round) ===")
rate = {}
path = W + "/out/rate.tsv"
rounds = {}
if os.path.exists(path):
    for line in open(path).read().splitlines()[1:]:
        t = line.split("\t")
        if len(t) == 5:
            rd, ad, h, s, hs = int(t[0]), int(t[1]), int(t[2]), int(t[3]), float(t[4])
            rate.setdefault(ad, []).append(hs)
            rounds.setdefault(rd, {})[ad] = hs

if not rate:
    print("  (no rate data yet)")
else:
    print("  %-10s %7s %9s %8s %8s" % ("a_d", "rounds", "hits/s", "sd", "ln rate"))
    for ad in sorted(rate):
        v = rate[ad]
        print("  %-10d %7d %9.3f %8.3f %8.4f"
              % (ad, len(v), st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, math.log(st.mean(v))))
    # pooled slope, and a slope per complete round for an honest spread
    ads = sorted(rate)
    f = fit([math.log(a) for a in ads], [math.log(st.mean(rate[a])) for a in ads])
    per_round = []
    for rd, d in sorted(rounds.items()):
        if len(d) == len(ads):
            g = fit([math.log(a) for a in sorted(d)], [math.log(d[a]) for a in sorted(d)])
            if g:
                per_round.append(g[0])
    print("\n  pooled r = %.4f  (R^2 %.5f, s.e. %.4f)" % (f[0], f[2], f[3]))
    if per_round:
        print("  per complete round: " + " ".join("%.4f" % x for x in per_round))
        if len(per_round) > 1:
            print("  across rounds: mean %.4f sd %.4f" % (st.mean(per_round), st.stdev(per_round)))
    r_hat = st.mean(per_round) if per_round else f[0]

# ---- phase 2: the tail slope c, at several depths -----------------------------------
print("\n=== phase 2: exp_E tail position against a_d, at one common norm ===")
T = W + "/out/per_ad.tsv"
rows = {}
if os.path.exists(T):
    lines = open(T).read().splitlines()
    head = lines[0].split("\t")
    for line in lines[1:]:
        t = line.split("\t")
        if len(t) == len(head):
            rows[int(t[1])] = dict(zip(head, t))

if len(rows) < 2:
    print("  (%d arm(s) so far -- need 2 for a slope)" % len(rows))
    c_by_depth = {}
else:
    print("  %-10s %9s %9s %10s %10s" % ("a_d", "n", "alpha_proj", "mean", "f0.002"))
    for ad in sorted(rows):
        print("  %-10d %9s %9.4f %10s %10s"
              % (ad, rows[ad]["n"], alpha_proj(ad), rows[ad]["mean"], rows[ad]["f0.002"]))
    print("\n  tail - alpha_proj = const + c*ln(a_d):")
    print("  %-10s %9s %9s %9s" % ("depth", "c", "R^2", "s.e."))
    c_by_depth = {}
    for col in ("f0.001", "f0.002", "f0.005", "f0.01"):
        ads = [a for a in sorted(rows) if rows[a].get(col, "-") != "-"]
        if len(ads) < 2:
            continue
        g = fit([math.log(a) for a in ads], [float(rows[a][col]) - alpha_proj(a) for a in ads])
        if g:
            c_by_depth[col] = g[0]
            print("  %-10s %9.4f %9.5f %9.4f" % (col, g[0], g[2], g[3]))

    # theta from the rank columns, ranks 1-20, where the winner actually sits.
    # NOTE: this is the FIRST theta estimate, and analysis.txt's 0.4141 is its output. It is
    # not what the README reports: over ranks 1-20 theta scatters 0.23-0.81 between arms, so
    # the README fits every rank in a window instead and gets 0.4083 on 1-1000 with sd
    # 0.0216. That table was computed from the expE_*.txt files directly, not here. Kept as
    # run, since analysis.txt is its transcript -- and superseded twice over, because the
    # equal-time comparison the README now leads with needs no theta at all.
    RANKS = [1, 2, 5, 10, 20]
    thetas = []
    for ad in sorted(rows):
        xs, ys = [], []
        for k in RANKS:
            v = rows[ad].get("r%d" % k, "-")
            if v != "-":
                xs.append(math.log(k)); ys.append(float(v))
        g = fit(xs, ys) if len(xs) >= 3 else None
        if g:
            thetas.append(g[0])
    if thetas:
        theta = st.median(thetas)
        print("\n  theta (nats per e-fold of rank, ranks 1-20): per arm " +
              " ".join("%.3f" % t for t in thetas) + ", median %.4f" % theta)

        # ---- the net, and the rule ---------------------------------------------
        if rate and c_by_depth:
            print("\n=== net cost of a_d per nat, and the rule it implies ===")
            print("  net = c - theta*r;  include p at exponent e+1 while p^(e+1) < 1/net")
            print("  %-10s %9s %9s %9s %9s" % ("depth", "c", "theta*r", "net", "1/net"))
            for col, c in c_by_depth.items():
                credit = theta * r_hat
                net = c - credit
                print("  %-10s %9.4f %9.4f %9.4f %9s"
                      % (col, c, credit, net, ("%.1f" % (1 / net)) if net > 0 else "inf"))
            print("\n  (the published sweep read c = 0.1185 at f0.002, theta*r = 0.047,")
            print("   net = 0.0715 and a threshold of 14, from four arms over 13x with its")
            print("   720720 point at a different effective norm.)")

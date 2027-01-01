"""What is the actual Gumbel scale of the distinct-family leaderboard?

The adaptive rule puts (u_1 - u_k)/sigma in an exponent, so it is exponentially sensitive to
sigma being right. sigma is an input to the rule, not something it calibrates. Fit
u_1 - u_k = sigma_emp * ln k over the leaderboard each run actually had.
"""
import sys, os, math, statistics as st
sys.path.insert(0, os.path.abspath("measurements/20270101_stopping_rules"))
import json
import simulate as S

for run in sys.argv[1:]:
    try:
        seeds = json.load(open(os.path.join(run, "seeds.json")))
    except Exception:
        continue
    try:
        hits, by_id = S.units_and_join(run, seeds)
    except Exception:
        continue
    cand = S.scored(run, by_id)
    if len(cand) < 10:
        continue
    sc = sorted((s for _, s in cand), reverse=True)
    u = [math.log(x) for x in sc]
    ks = list(range(2, min(20, len(u)) + 1))
    # least squares through the origin: sigma = sum(g*lnk)/sum(lnk^2)
    num = sum((u[0] - u[k - 1]) * math.log(k) for k in ks)
    den = sum(math.log(k) ** 2 for k in ks)
    sig = num / den
    g5 = u[0] - u[4] if len(u) > 4 else float("nan")
    print("%-24s families %3d  sigma_emp %.4f  gap(1->5) %.4f  = %.1fx sigma=0.033"
          % (os.path.basename(run.rstrip("/"))[:24], len(cand), sig, g5, sig / 0.033))

# Do seeds with small lambda gain more in root optimization than effort-50 exp_E predicts?
# log(best breadth window) = a + b exp_E + c log2(lambda) over each job's seeds. Read only.
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skew_ad import lam, ols, med
for run in sys.argv[1:]:
    seeds = json.load(open(os.path.join(run, 'seeds.json')))
    best = {}
    for r in json.load(open(os.path.join(run, 'scores', 'breadth.json'))):
        best[r['parent']] = max(best.get(r['parent'], 0.0), r['score'])
    pts = [(s['poly']['exp_E'], math.log2(lam(s['poly'])), math.log(best[s['parent']]), float(s['poly']['skew']))
           for s in seeds if s['parent'] in best and 'exp_E' in s['poly']]
    y = [p[2] for p in pts]
    b, se, sd = ols([[p[0], p[1]] for p in pts], y)
    b2, se2, _ = ols([[p[1]] for p in pts], [p[0] for p in pts])
    lo = [p for p in pts if p[1] <= math.log2(8)]; hi = [p for p in pts if p[1] >= math.log2(512)]
    print('%-20s %3d seeds: window vs exp_E, per doubling of lambda %+.2f%% (se %.2f%%); exp_E vs log2 lambda %+.3f nats a doubling (se %.3f); seeds lambda<=8: %d, >=512: %d' % (
        run, len(pts), 100 * b[2], 100 * se[2], b2[1], se2[1], len(lo), len(hi)))

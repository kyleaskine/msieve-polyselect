# Per raw a_d: each seed's best breadth score (the window) against a fit on its effort-50 exp_E; mean residual by a_d (README.md here).
#   python3 ad_resid.py RUN_DIR
# Per raw a_d: do seeds score better in breadth's window than their effort-50 exp_E predicts?
import sys, json, math, collections
run = sys.argv[1]
y1_ad = {}
cur_y1 = None
with open(run + '/import/hits.poly') as f:
    for line in f:
        if line.startswith('Y1: '):
            cur_y1 = int(line[4:])
        elif line.startswith('c5: '):
            y1_ad[cur_y1] = int(line[4:])
seeds = json.load(open(run + '/seeds.json'))
rows = json.load(open(run + '/scores/breadth.json'))
best = {}
for r in rows:
    best[r['parent']] = max(best.get(r['parent'], 0.0), r['score'])
pts = []
for s in seeds:
    p = s['parent']
    if p not in best:
        continue
    if 'exp_E' not in s['poly']:
        continue
    ad = y1_ad.get(int(s['poly']['Y1']))
    pts.append((ad, s['poly']['exp_E'], math.log(best[p])))
# least squares log(score) = a + b exp_E
n = len(pts); mx = sum(p[1] for p in pts) / n; my = sum(p[2] for p in pts) / n
b = sum((p[1] - mx) * (p[2] - my) for p in pts) / sum((p[1] - mx) ** 2 for p in pts)
a = my - b * mx
res = collections.defaultdict(list)
for ad, e, ly in pts:
    res[ad].append(ly - (a + b * e))
sd = math.sqrt(sum(r * r for v in res.values() for r in v) / (n - 2))
base = min(k for k in res if k)
print('%s: %d seeds; log(breadth best) = %.3f %+.4f exp_E, residual sd %.2f%%' % (run, n, a, b, 100 * sd))
print('a_d/%d  seeds  mean residual (%%)  +-se' % base)
for ad in sorted(res, key=lambda x: (x is None, x)):
    v = res[ad]
    m = sum(v) / len(v)
    print('%6s %6d %+8.2f %8.2f' % (ad // base if ad else '?', len(v), 100 * m, 100 * sd / math.sqrt(len(v))))

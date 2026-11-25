# (README.md here, "Skew"; run from runs/: python3 skew2.py RUN_DIR ...)
# (1) Each job's winner and best finals against the breadth rows' skew lines (c5 alone, and c5 with
# post-ropt lognorm). (2) Is the window's lambda effect a skew effect? Seeds' breadth window beyond
# effort-50 exp_E against log2 lambda, log2 raw a_d and log2 sopt skew jointly. Read only.
import sys, os, json, math, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam import quant
from skew_ad import ols, lam as rlam
for run in sys.argv[1:]:
    rows = json.load(open(os.path.join(run, 'scores', 'breadth.json')))
    pts = []
    for r in rows:
        m = re.search(r'lognorm ([-\d.]+)', r.get('label', ''))
        if m:
            p = r['poly']
            pts.append((math.log(abs(int(p['c5']))), float(m.group(1)), math.log(float(p['skew'])), r['score'], r['parent']))
    b1, _, _ = ols([[p[0]] for p in pts], [p[2] for p in pts])
    b2, _, _ = ols([[p[0], p[1]] for p in pts], [p[2] for p in pts])
    medL = quant([p[1] for p in pts], [.5])[0]
    # each search's best breadth row, top 5 searches by score
    best = {}
    for p in pts:
        if p[4] not in best or p[3] > best[p[4]][3]:
            best[p[4]] = p
    top = sorted(best.values(), key=lambda p: -p[3])[:5]
    print('%s: breadth rows; median lognorm %.2f; c5-only line slope %+.3f' % (run, medL, b1[1]))
    for p in top:
        print('   score %.4g  c5 %.3g  skew %.3g  lognorm %.2f: skew / c5-only line x%.2f; / c5+lognorm line x%.2f' % (
            p[3], math.exp(p[0]), math.exp(p[2]), p[1], math.exp(p[2] - b1[0] - b1[1] * p[0]), math.exp(p[2] - b2[0] - b2[1] * p[0] - b2[2] * p[1])))
    seeds = json.load(open(os.path.join(run, 'seeds.json')))
    sb = {}
    for r in rows:
        sb[r['parent']] = max(sb.get(r['parent'], 0.0), r['score'])
    q = [(s['poly']['exp_E'], math.log2(rlam(s['poly'])), math.log2(abs(int(s['poly']['c5'])) // rlam(s['poly'])), math.log2(float(s['poly']['skew'])), math.log(sb[s['parent']]))
         for s in seeds if s['parent'] in sb and 'exp_E' in s['poly']]
    b, se, sd = ols([[x[0], x[1], x[2], x[3]] for x in q], [x[4] for x in q])
    print('   seeds: window beyond exp_E, per doubling: lambda %+.2f%% (se %.2f), raw a_d %+.2f%% (se %.2f), sopt skew %+.2f%% (se %.2f)' % (
        100 * b[2], 100 * se[2], 100 * b[3], 100 * se[3], 100 * b[4], 100 * se[4]))

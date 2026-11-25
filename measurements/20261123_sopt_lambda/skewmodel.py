# (README.md here, "Skew"; run from runs/: python3 skewmodel.py RUN_DIR ...)
# How skew follows from c5 and the norm. Balanced model: |c_i| s^(i-5/2) ~ K for all i gives
# s = (K/c5)^(2/5), i.e. log s = 0.4 lognorm - 0.4 log c5. Fit it on effort-50 sopt outputs and on
# ropt'd breadth rows (post-ropt lognorm from the row label); then, at a given c5, is the skew of
# the best rows smaller than the rest's? Read only.
import sys, os, json, math, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam import blocks, quant
from skew_ad import ols, lam as rlam
for run in sys.argv[1:]:
    pairs = list(blocks(os.path.join(run, 'pipeline', 'resopt_output.txt')))
    X = [[math.log(abs(int(o['c5']))), o['lognorm']] for r, o in pairs]
    y = [math.log(float(o['skew'])) for r, o in pairs]
    b, se, sd = ols(X, y)
    b1, se1, sd1 = ols([[x[0]] for x in X], y)
    print('%s' % run)
    print('  effort-50 sopt (1,000): log s = %+.3f log c5 %+.3f lognorm  (resid sd %.2f);  c5 alone: %+.3f (resid sd %.2f)' % (b[1], b[2], sd, b1[1], sd1))
    rows = json.load(open(os.path.join(run, 'scores', 'breadth.json')))
    pts = []
    for r in rows:
        m = re.search(r'lognorm ([-\d.]+)', r.get('label', ''))
        if not m:
            continue
        p = r['poly']
        pts.append((math.log(abs(int(p['c5']))), float(m.group(1)), math.log(float(p['skew'])), r['score']))
    X = [[p[0], p[1]] for p in pts]; y = [p[2] for p in pts]
    b, se, sd = ols(X, y)
    b1, se1, sd1 = ols([[p[0]] for p in pts], y)
    print('  breadth rows (%d, post-ropt): log s = %+.3f log c5 %+.3f lognorm  (resid sd %.2f);  c5 alone: %+.3f (resid sd %.2f)' % (len(pts), b[1], b[2], sd, b1[1], sd1))
    # skew residual given c5 alone, by window-score rank
    res = [(p[3], p[2] - (b1[0] + b1[1] * p[0]), p[1]) for p in pts]
    res.sort(reverse=True)
    n = len(res)
    for name, lo, hi in (('best 1%', 0, n // 100), ('best 10%', 0, n // 10), ('middle 50%', n // 4, 3 * n // 4), ('worst 25%', 3 * n // 4, n)):
        v = res[lo:hi]
        print('    %-10s skew vs the c5-only line: x%.2f (median), median lognorm %.2f' % (name, math.exp(quant([x[1] for x in v], [.5])[0]), quant([x[2] for x in v], [.5])[0]))

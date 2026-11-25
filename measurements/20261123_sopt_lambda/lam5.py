# Hits whose ideal quadratic rotation has no real value (the resultant quadratic's discriminant is
# negative): how many, and where they sit by e0 exp_E; on the unselected sample and the best 1,000.
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam import blocks, quant, q2_roots
for path in sys.argv[1:]:
    rows = []
    for raw, opt in blocks(path):
        f = [float(int(raw['c%d' % i])) for i in range(6)]
        has = bool(q2_roots(f[5], f[4], f[3], f[2], float(int(raw['Y1'])), float(int(raw['Y0']))))
        lam = abs(int(opt['c5']) // int(raw['c5']))
        rows.append((opt['exp_E'], has, lam))
    rows.sort()
    n = len(rows); k = n // 10
    print('%s: %d polys, %.1f%% with a real q2' % (path, n, 100.0 * sum(r[1] for r in rows) / n))
    if n >= 10000:
        print('  by e0 exp_E decile (best first): share with a real q2; |lambda| = 1 share among those without')
        print('   ' + '  '.join('%.0f%%/%.0f%%' % (100.0 * sum(r[1] for r in rows[d * k:(d + 1) * k]) / k,
              100.0 * sum(1 for r in rows[d * k:(d + 1) * k] if not r[1] and r[2] == 1) / max(1, sum(1 for r in rows[d * k:(d + 1) * k] if not r[1]))) for d in range(10)))
        top = rows[:n // 100]
        print('  best 1%%: %.0f%% with a real q2' % (100.0 * sum(r[1] for r in top) / len(top)))

# The real ideal rotation exists exactly when the raw c3 and c5 have opposite signs (a translation
# adds 10 c5 k^2 to c3, so it can zero c3 only then)? And e0 quality by that sign. Read only.
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam import blocks, quant, q2_roots
for path in sys.argv[1:]:
    rows = []
    for raw, opt in blocks(path):
        f = [float(int(raw['c%d' % i])) for i in range(6)]
        has = bool(q2_roots(f[5], f[4], f[3], f[2], float(int(raw['Y1'])), float(int(raw['Y0']))))
        opp = f[3] * f[5] < 0
        rows.append((opt['exp_E'], has, opp, abs(f[3])))
    n = len(rows)
    agree = sum(r[1] == r[2] for r in rows)
    print('%s: %d; real q2 <=> c3*c5 < 0 on %d (%.2f%%); opposite signs %.1f%%' % (path, n, agree, 100.0 * agree / n, 100.0 * sum(r[2] for r in rows) / n))
    rows.sort()
    if n >= 10000:
        for name, sel in (('opposite', True), ('same', False)):
            v = [r[0] for r in rows if r[2] == sel]
            print('  %-8s signs: n %5d, e0 exp_E median %.2f, 1%% best %.2f; share of the best 1%% of all: %.0f%%' % (
                name, len(v), quant(v, [.5])[0], quant(v, [.01])[0], 100.0 * sum(1 for r in rows[:n // 100] if r[2] == sel) / (n // 100)))
        same = sorted([r for r in rows if not r[2]], key=lambda r: r[3])
        k = len(same) // 4
        print('  same signs by |c3| quartile (smallest first): e0 exp_E median ' + ', '.join('%.2f' % quant([r[0] for r in same[i * k:(i + 1) * k]], [.5])[0] for i in range(4)))
        opp = sorted([r for r in rows if r[2]], key=lambda r: r[3])
        k = len(opp) // 4
        print('  opposite signs by |c3| quartile:          e0 exp_E median ' + ', '.join('%.2f' % quant([r[0] for r in opp[i * k:(i + 1) * k]], [.5])[0] for i in range(4)))

# On the unselected C214 sample at effort 0: by e0 exp_E decile, lambda and how closely num/lambda
# approximates the ideal quadratic rotation q2 (||lambda q2|| and lambda * ||lambda q2||). Read only.
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam import blocks, quant
from lam3 import q2_exact, dist
rows = []
for i, (raw, opt) in enumerate(blocks(sys.argv[1])):
    if i >= int(sys.argv[2]):
        break
    lam = abs(int(opt['c5']) // int(raw['c5']))
    roots = q2_exact(raw)
    if not roots:
        continue
    e = min(float(dist(lam * q)) for q in roots)
    rows.append((opt['exp_E'], lam, e))
rows.sort()
k = len(rows) // 10
print('%d polys; e0 exp_E decile (best first): median exp_E, median lambda, median ||lambda q2||, median lambda*||lambda q2||' % len(rows))
for d in range(10):
    v = rows[d * k:(d + 1) * k]
    print('  %2d  %6.2f  %7d  %.2e  %8.3g' % (d + 1, quant([r[0] for r in v], [.5])[0], quant([r[1] for r in v], [.5])[0],
          quant([r[2] for r in v], [.5])[0], quant([r[1] * r[2] for r in v], [.5])[0]))

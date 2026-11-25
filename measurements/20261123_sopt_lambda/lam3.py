# Is sopt's lambda the denominator of a good rational approximation num/lambda of the raw hit's
# ideal quadratic rotation q2 (the real x^2*g rotation that, with a translation, zeroes c3 and c2:
# the roots of find_translations_deg5's resultant)? ||x|| = distance to the nearest integer. Read only.
import sys, os, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam import blocks, quant, q2_roots
from fractions import Fraction
def dist(x):
    return abs(x - round(x))
def q2_exact(raw):
    # the q2 roots in high precision: refine the double roots with Fractions (Newton on the quadratic)
    a5, a4, a3, a2 = [Fraction(int(raw['c%d' % i])) for i in (5, 4, 3, 2)]
    g1, g0 = Fraction(int(raw['Y1'])), Fraction(int(raw['Y0']))
    c2 = (5 * a5 * g0 - a4 * g1) ** 2
    c1 = 8 * a4 ** 3 * g0 - 30 * a3 * a4 * a5 * g0 + 50 * a2 * a5 * a5 * g0 - 2 * a3 * a4 * a4 * g1 + 10 * a3 * a3 * a5 * g1 - 10 * a2 * a4 * a5 * g1
    c0 = -3 * a3 * a3 * a4 * a4 + 8 * a2 * a4 ** 3 + 10 * a3 ** 3 * a5 - 30 * a2 * a3 * a4 * a5 + 25 * a2 * a2 * a5 * a5
    out = []
    for r in q2_roots(*[float(x) for x in (a5, a4, a3, a2, g1, g0)]):
        x = Fraction(r)
        for _ in range(6):
            fx = c2 * x * x + c1 * x + c0
            d = 2 * c2 * x + c1
            if d == 0:
                break
            x = x - fx / d
            x = Fraction(x.numerator * 10 ** 30 // x.denominator, 10 ** 30)  # keep sizes bounded
        out.append(x)
    return out
def analyse(name, path, limit=None):
    rnd = random.Random(7)
    obs, ref, prod, n = [], [], [], 0
    for raw, opt in blocks(path):
        lam = abs(int(opt['c5']) // int(raw['c5']))
        roots = q2_exact(raw)
        if not roots:
            continue
        lr = rnd.randint(max(1, int(0.9 * lam)), int(1.1 * lam) + 1)
        e = min(float(dist(lam * q)) for q in roots)
        er = min(float(dist(lr * q)) for q in roots)
        obs.append(e); ref.append(er); prod.append(lam * e)
        n += 1
        if limit and n >= limit:
            break
    print('%s: %d polys' % (name, n))
    print('  ||lambda q2||   quantiles 10/50/90%%: %.2e %.2e %.2e' % tuple(quant(obs, [.1, .5, .9])))
    print('  ||lambda\' q2|| for a random lambda\' of the same size: %.2e %.2e %.2e' % tuple(quant(ref, [.1, .5, .9])))
    print('  lambda * ||lambda q2|| median %.3g (below 1 for continued-fraction convergents); share below 1: %.0f%%' % (
        quant(prod, [.5])[0], 100.0 * sum(p < 1 for p in prod) / len(prod)))
if __name__ == '__main__':
    args = sys.argv[1:]
    analyse('C214 e0 best 1,000, effort 50', args[0])
    analyse('C214 unselected sample, effort 0 (first 4,000)', args[1], 4000)

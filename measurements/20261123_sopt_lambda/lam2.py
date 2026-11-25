# Effort 0 against effort 50 on the same raw polynomials, effort 0 on an unselected sample, and
# whether sopt's lambda is smoother than chance. Read only.
import sys, os, math, random, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam import blocks, quant
def lpf(n):
    n = abs(n); p, best = 2, 1
    while p * p <= n:
        while n % p == 0:
            best = p; n //= p
        p += 1 if p == 2 else 2
    return max(best, n) if n > 1 else best
def summary(name, L):
    n = len(L)
    print('  %s: %d; |lambda| = 1 %.1f%%; quantiles 10/25/50/75/90/99%%: %s' % (
        name, n, 100.0 * sum(l == 1 for l in L) / n, quant(L, [.1, .25, .5, .75, .9, .99])))
def smooth(name, L, B=13):
    rnd = random.Random(1)
    obs = sum(lpf(l) <= B for l in L if l > 1)
    exp = sum(lpf(rnd.randint(max(2, int(0.9 * l)), int(1.1 * l) + 1)) <= B for l in L if l > 1)
    m = sum(1 for l in L if l > 1)
    print('  %s: of %d lambda > 1, %d are %d-smooth; random integers of the same sizes: %d' % (name, m, obs, B, exp))
args = sys.argv[1:]
top_e0, top_e50, sample_e0 = args
p0 = list(blocks(top_e0)); p50 = list(blocks(top_e50))
assert len(p0) == len(p50)
l0 = [abs(int(o['c5']) // int(r['c5'])) for r, o in p0]
l50 = [abs(int(o['c5']) // int(r['c5'])) for r, o in p50]
for (r0, _), (r50, _) in zip(p0, p50):
    assert r0['Y1'] == r50['Y1']
print('C214, the e0 best 1,000 (the resopt input):')
summary('effort 0 ', l0)
summary('effort 50', l50)
same = sum(a == b for a, b in zip(l0, l50))
print('  same lambda at both efforts: %d of %d; effort 50 larger: %d, smaller: %d' % (
    same, len(l0), sum(b > a for a, b in zip(l0, l50)), sum(b < a for a, b in zip(l0, l50))))
d50 = [o['exp_E'] for _, o in p50]; d0 = [o['exp_E'] for _, o in p0]
print('  exp_E median: effort 0 %.2f, effort 50 %.2f' % (quant(d0, [.5])[0], quant(d50, [.5])[0]))
smooth('effort 50', l50)
ps = list(blocks(sample_e0))
ls = [abs(int(o['c5']) // int(r['c5'])) for r, o in ps]
print('C214, every 100th hit (unselected), effort 0:')
summary('effort 0 ', ls)
smooth('effort 0 ', ls)
# does lambda relate to e0 quality? exp_E by lambda bin; and the share of lambda = 1 among the best
rows = sorted(zip([o['exp_E'] for _, o in ps], ls))
k = len(rows) // 10
print('  exp_E deciles (best first): |lambda| = 1 share and median |lambda|:')
print('   ' + '  '.join('%.0f%%/%d' % (100.0 * sum(l == 1 for _, l in rows[i * k:(i + 1) * k]) / k,
                                    quant([l for _, l in rows[i * k:(i + 1) * k]], [.5])[0]) for i in range(10)))
by = collections.defaultdict(list)
for (r, o), l in zip(ps, ls):
    by[abs(int(r['c5']))].append(l)
print('  by raw a_d (median |lambda|, share = 1): ' + ', '.join('%d: %d, %.0f%%' % (a // 360360, quant(v, [.5])[0], 100.0 * sum(x == 1 for x in v) / len(v)) for a, v in sorted(by.items())))

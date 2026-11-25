# Stage 1 geometry at the C208, the C214 and a C217 (README.md here): geometry.py's port of
# coeff_bounds and coefficient_ranges, the entries per special-q (primes in [p_min, p_max],
# which set the time per root) and collisions per root ~ (entries / p_max)^2.   python3 geom217.py
import sys, math
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '20261115_funnel'))
import geometry as g
def li(x):  # offset logarithmic integral, good enough for ratios
    s, t = 0.0, 2.0
    n = 4000
    h = (x - t) / n
    for i in range(n):
        a = t + i * h
        s += h / math.log(a + h / 2)
    return s
def row(l10, a):
    n = 10.0 ** l10
    norm, asked, q, pmin, pmax = g.ranges(n, a, g.default_norm(l10))
    ent = li(pmax) - li(pmin)
    return norm, asked / 2 ** 32, pmin, pmax, ent
ref = row(207.30, 360360)
print('log10N   a_d       norm    q-asked(x2^32)  p range            entries  entries/C208  hits/root rel')
for l10 in (207.30, 213.38, 216.0, 216.5, 217.0):
    for k in (1, 4, 12):
        a = 360360 * k
        norm, qa, pmin, pmax, ent = row(l10, a)
        hr = (ent / pmax) ** 2 / ((ref[4] / ref[3]) ** 2)
        print('%6.2f %9d  %.2e  %6.1f        %9d-%9d  %.3e  %5.2f   %5.2f' % (l10, a, norm, qa, pmin, pmax, ent, ent / ref[4], hr))

# The C208 test-sieve pair (../20261120_as3366_testsieve/): the window model's yield ratio
# last2/union at each of its q points (final scoring, scores/final.tsv) against the test
# sieve's per-window ratios, interpolated in q (README.md here).   python3 testsieve_shape.py (from runs/)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lowq import polys, key
def prof(run):
    best = {}
    for line in open(os.path.join(run, 'results', 'best.poly')):
        if ':' in line and not line.startswith('#'):
            k, v = line.split(':', 1)
            best[k.strip()] = v.strip()
    P = polys(os.path.join(run, 'scores', 'final.poly'))
    T = [l.split() for l in open(os.path.join(run, 'scores', 'final.tsv'))]
    t, p = max([(t, p) for p, t in zip(P, T) if key(p) == key(best)], key=lambda tp: float(tp[0][1]))
    return float(t[2]), [float(x) for x in t[4:11]], float(t[1])
su, yu, wu = prof('as3366_c208_union')
sl, yl, wl = prof('as3366_c208_last2')
qs = [80, 150, 220, 290, 360, 430, 500]
ts = [(60.0, 1.1433), (156.2, 1.0700), (252.5, 1.0299), (348.7, 1.0056), (445.0, 0.9824), (541.2, 0.9830)]
def interp(q):
    for (q0, r0), (q1, r1) in zip(ts, ts[1:]):
        if q0 <= q <= q1:
            return r0 + (r1 - r0) * (q - q0) / (q1 - q0)
print('union skew %.3g window %.6g; last2 skew %.3g window %.6g' % (su, wu, sl, wl))
print('q (M)        ' + ' '.join('%6d' % q for q in qs))
print('model l2/un  ' + ' '.join('%6.3f' % (a / b) for a, b in zip(yl, yu)))
print('sieve l2/un  ' + ' '.join('%6.3f' % interp(q) for q in qs))

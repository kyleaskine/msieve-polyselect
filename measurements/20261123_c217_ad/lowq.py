# The window model's yield per special-q at each q point (scores/breadth.tsv) for each seed's best
# breadth polynomial, by skew and by raw a_d (README.md here).   python3 lowq.py RUN_DIR [RUN_DIR ...]
import sys, json, math, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skew_ad import lam, med, ols
def polys(path):
    out, cur = [], {}
    for line in open(path):
        line = line.strip()
        if not line:
            if cur:
                out.append(cur); cur = {}
            continue
        k, v = line.split(':', 1)
        cur[k.strip()] = v.strip()
    if cur:
        out.append(cur)
    return out
def key(p):
    return tuple(str(p[k]) for k in ('Y0', 'Y1', 'c0', 'c1', 'c2', 'c3', 'c4', 'c5'))
for run in sys.argv[1:]:
    st = json.load(open(os.path.join(run, 'settings.json')))
    logI, J = st['lattice'].split(',')
    IJ = 2 ** int(logI) / int(J)
    q0, q1, nq = st['qband'].split(','); q0, q1, nq = float(q0), float(q1), int(nq)
    qs = [math.floor(q0 + (q1 - q0) * k / (nq - 1)) for k in range(nq)]
    P = polys(os.path.join(run, 'scores', 'breadth.poly'))
    T = [l.split() for l in open(os.path.join(run, 'scores', 'breadth.tsv'))]
    assert len(P) == len(T)
    ytab = {}
    for p, t in zip(P, T):
        ytab[(key(p), float(t[2]))] = [float(x) for x in t[4:4 + nq]]
    rows = json.load(open(os.path.join(run, 'scores', 'breadth.json')))
    best = {}
    for r in rows:
        if r['parent'] not in best or r['score'] > best[r['parent']]['score']:
            best[r['parent']] = r
    seeds = {s['parent']: s for s in json.load(open(os.path.join(run, 'seeds.json')))}
    pts = []
    for par, r in best.items():
        p = r['poly']
        k = (key(p), float(p['skew']))
        if k not in ytab:
            k = min((kk for kk in ytab if kk[0] == key(p)), key=lambda kk: abs(kk[1] - float(p['skew'])), default=None)
        if k is None:
            continue
        sp = seeds[par]['poly']
        a = abs(int(sp['c5'])) // lam(sp)
        y = ytab[k]
        pts.append(dict(a=a, skew=float(p['skew']), y=y, score=r['score']))
    print('%s: lattice %s (I/J %.0f), q points %s (M); %d seeds' % (run, st['lattice'], IJ, ' '.join('%.0f' % (q / 1e6) for q in qs), len(pts)))
    # model: log(y(qmin)/y(qmax)) against log2 skew, and against log2 raw a_d
    lr = [math.log(x['y'][0] / x['y'][-1]) for x in pts]
    b, se, sd = ols([[math.log2(x['skew'])] for x in pts], lr)
    print('  y(qmin)/y(qmax): median %.3f; %+.2f%% a doubling of skew (se %.2f%%)' % (math.exp(med(lr)), 100 * b[1], 100 * se[1]))
    b, se, sd = ols([[math.log2(x['a'])] for x in pts], lr)
    print('                   %+.2f%% a doubling of raw a_d (se %.2f%%)' % (100 * b[1], 100 * se[1]))
    # by raw a_d: median skew, median low/high ratio, and best yield at each q point
    by = collections.defaultdict(list)
    for x in pts:
        by[x['a']].append(x)
    top = [max(x['y'][i] for x in pts) for i in range(nq)]
    print('  raw a_d    n   med skew  y(qmin)/y(qmax)   best yield at each q, against the best of all seeds')
    for a in sorted(by):
        v = by[a]
        print('  %9d %3d  %9.3g   %6.3f           %s' % (a, len(v), med([x['skew'] for x in v]),
              math.exp(med([math.log(x['y'][0] / x['y'][-1]) for x in v])),
              ' '.join('%.3f' % (max(x['y'][i] for x in v) / top[i]) for i in range(nq))))
    # skew bins
    print('  skew bin          n   y(qmin)/y(qmax)  (all seeds)')
    edges = [0, 5e7, 1e8, 2e8, 4e8, 8e8, 1.6e9, 1e12]
    for lo, hi in zip(edges, edges[1:]):
        v = [x for x in pts if lo <= x['skew'] < hi]
        if v:
            print('  %8.2g-%-8.2g %3d   %6.3f' % (lo, hi, len(v), math.exp(med([math.log(x['y'][0] / x['y'][-1]) for x in v]))))
    print()

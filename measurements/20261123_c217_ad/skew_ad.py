# Seeds' skew against raw a_d, and whether the window (lattice-aware) score penalizes skew or
# raw a_d beyond effort-50 exp_E (README.md here).   python3 skew_ad.py RUN_DIR [RUN_DIR ...]
import sys, json, math, collections, os
def lam(p):
    N = int(p['n']); Y0 = int(p['Y0']); Y1 = int(p['Y1'])
    c = [int(p['c%d' % i]) for i in range(6)]
    r = abs(sum(c[i] * (-Y0) ** i * Y1 ** (5 - i) for i in range(6)))
    assert r % N == 0
    return r // N
def med(v):
    v = sorted(v); n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
def ols(X, y):
    # least squares with intercept; returns coefs and their se
    n = len(y); k = len(X[0]) + 1
    A = [[1.0] + list(x) for x in X]
    AtA = [[sum(A[r][i] * A[r][j] for r in range(n)) for j in range(k)] for i in range(k)]
    Aty = [sum(A[r][i] * y[r] for r in range(n)) for i in range(k)]
    # invert AtA (small) by Gauss-Jordan
    M = [row[:] + [1.0 if i == j else 0.0 for j in range(k)] for i, row in enumerate(AtA)]
    for i in range(k):
        p = max(range(i, k), key=lambda r: abs(M[r][i])); M[i], M[p] = M[p], M[i]
        d = M[i][i]; M[i] = [v / d for v in M[i]]
        for r in range(k):
            if r != i:
                f = M[r][i]; M[r] = [a - f * b for a, b in zip(M[r], M[i])]
    inv = [row[k:] for row in M]
    b = [sum(inv[i][j] * Aty[j] for j in range(k)) for i in range(k)]
    res = [y[r] - sum(b[i] * A[r][i] for i in range(k)) for r in range(n)]
    s2 = sum(e * e for e in res) / (n - k)
    se = [math.sqrt(s2 * inv[i][i]) for i in range(k)]
    return b, se, math.sqrt(s2)
if __name__ == '__main__':
    for run in sys.argv[1:]:
        st = json.load(open(os.path.join(run, 'settings.json')))
        logI, J = st['lattice'].split(',')
        IJ = 2 ** int(logI) / int(J)
        q0, q1 = [float(x) for x in st['qband'].split(',')[:2]]
        seeds = json.load(open(os.path.join(run, 'seeds.json')))
        rows = json.load(open(os.path.join(run, 'scores', 'breadth.json')))
        best = {}
        for r in rows:
            if r['parent'] not in best or r['score'] > best[r['parent']]['score']:
                best[r['parent']] = r
        pts = []
        for s in seeds:
            p = s['poly']
            if s['parent'] not in best or 'exp_E' not in p:
                continue
            l = lam(p); c5 = abs(int(p['c5'])); a = c5 // l
            b = best[s['parent']]
            pts.append(dict(a=a, lam=l, c5=c5, skew=float(p['skew']), expE=p['exp_E'], lognorm=p['lognorm'],
                            bskew=float(b['poly']['skew']), bc5=abs(int(b['poly']['c5'])), score=b['score']))
        base = min(x['a'] for x in pts)
        print('%s: %s, lattice %s (I/J %.0f), q %.0fM-%.0fM; realizable skew (I/J)q: %.2e at qmin, %.2e at qmax; %d seeds' % (
            run, st['params'], st['lattice'], IJ, q0 / 1e6, q1 / 1e6, IJ * q0, IJ * q1, len(pts)))
        print('  raw a_d   n  med lam  med c5    med sopt skew  med breadth skew  breadth skew > (I/J)qmin')
        by = collections.defaultdict(list)
        for x in pts:
            by[x['a']].append(x)
        for a in sorted(by):
            v = by[a]
            print('  %9d %3d %6.1f  %10.3g   %10.3g      %10.3g          %3.0f%%' % (
                a, len(v), med([x['lam'] for x in v]), med([x['c5'] for x in v]), med([x['skew'] for x in v]),
                med([x['bskew'] for x in v]), 100.0 * sum(x['bskew'] > IJ * q0 for x in v) / len(v)))
        y = [math.log(x['score']) for x in pts]
        b, se, sd = ols([[x['expE']] for x in pts], y)
        print('  log window = %.3f %+.4f exp_E: residual sd %.2f%%' % (b[0], b[1], 100 * sd))
        b, se, sd = ols([[x['expE'], math.log2(x['bskew'])] for x in pts], y)
        print('  + log2(breadth skew): %+.2f%% a doubling of skew (se %.2f%%), residual sd %.2f%%' % (100 * b[2], 100 * se[2], 100 * sd))
        b, se, sd = ols([[x['expE'], math.log2(x['a'])] for x in pts], y)
        print('  + log2(raw a_d):      %+.2f%% a doubling of a_d  (se %.2f%%)' % (100 * b[2], 100 * se[2]))
        b, se, sd = ols([[x['expE'], math.log2(x['c5'])] for x in pts], y)
        print('  + log2(sopt c5):      %+.2f%% a doubling of c5   (se %.2f%%)' % (100 * b[2], 100 * se[2]))
        b, se, sd = ols([[math.log2(x['a'])] for x in pts], [math.log2(x['skew']) for x in pts])
        print('  log2 sopt skew vs log2 raw a_d: slope %.3f (se %.3f)' % (b[1], se[1]))
        b, se, sd = ols([[math.log2(x['c5'])] for x in pts], [math.log2(x['skew']) for x in pts])
        print('  log2 sopt skew vs log2 sopt c5: slope %.3f (se %.3f)' % (b[1], se[1]))
        print()

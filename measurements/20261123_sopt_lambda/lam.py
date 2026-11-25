# sopt's multiplier lambda (c5_opt / c5_raw = Res(f_opt, g_opt) / N) on CADO-format sopt output
# (raw block + optimized block), against features of the raw polynomial. Read only.
import sys, math, re, collections
def blocks(path):
    """yield (raw, opt, stats) from s23_sopt/CADO sopt output"""
    raw, opt, cur, mode = {}, {}, None, None
    for line in open(path):
        line = line.rstrip('\n')
        if line.startswith('### Input raw polynomial'):
            if raw and opt:
                yield raw, opt
            raw, opt, mode = {}, {}, 'raw'
        elif line.startswith('### Size-optimized polynomial'):
            mode = 'opt'
        elif mode == 'raw' and line.startswith('# ') and ':' in line:
            k, v = line[2:].split(':', 1); raw[k.strip()] = v.strip()
        elif mode == 'opt' and ':' in line and not line.startswith('#'):
            k, v = line.split(':', 1); opt[k.strip()] = v.strip()
        elif mode == 'opt' and line.startswith('# side 1 lognorm'):
            m = re.search(r'lognorm ([-\d.]+), exp_E ([-\d.]+), alpha ([-\d.]+)', line)
            opt['lognorm'], opt['exp_E'], opt['alpha'] = map(float, m.groups())
    if raw and opt:
        yield raw, opt
def q2_roots(a5, a4, a3, a2, g1, g0):
    c2 = (5.0 * a5 * g0 - a4 * g1) ** 2
    c1 = (8.0 * a4 ** 3 * g0 - 30.0 * a3 * a4 * a5 * g0 + 50.0 * a2 * a5 * a5 * g0 - 2.0 * a3 * a4 * a4 * g1
          + 10.0 * a3 * a3 * a5 * g1 - 10.0 * a2 * a4 * a5 * g1)
    c0 = (-3.0 * a3 * a3 * a4 * a4 + 8.0 * a2 * a4 ** 3 + 10.0 * a3 ** 3 * a5 - 30.0 * a2 * a3 * a4 * a5
          + 25.0 * a2 * a2 * a5 * a5)
    disc = c1 * c1 - 4 * c2 * c0
    if disc < 0:
        return []
    r = math.sqrt(disc)
    return [(-c1 + r) / (2 * c2), (-c1 - r) / (2 * c2)]
def best_dens(q, bound=100):
    out, best = [], 2.0
    for den in range(1, bound + 1):
        e = abs(q - round(den * q) / den)
        if e < best:
            best = e; out.append(den)
    return out
def quant(v, ps):
    v = sorted(v)
    return [v[min(len(v) - 1, int(p * len(v)))] for p in ps]
if __name__ == '__main__':
    for path in sys.argv[1:]:
        rows = []
        for raw, opt in blocks(path):
            a = int(raw['c5']); c5 = int(opt['c5'])
            assert c5 % a == 0
            lam = c5 // a
            Y0, Y1 = int(raw['Y0']), int(raw['Y1'])
            k = (int(opt['Y0']) - Y0) // Y1
            f = [float(int(raw['c%d' % i])) for i in range(6)]
            roots = q2_roots(f[5], f[4], f[3], f[2], float(Y1), float(Y0))
            dens = set()
            for q in roots:
                dens.update(best_dens(q))
            s_lll = max(1, int((abs(Y0) / abs(a)) ** 0.2))
            rows.append(dict(a=abs(a), lam=abs(lam), k=k, roots=roots, dens=dens, s_lll=s_lll,
                             expE=opt.get('exp_E'), lognorm=opt.get('lognorm'), alpha=opt.get('alpha'),
                             skew=float(opt['skew']), Y1=Y1))
        n = len(rows)
        L = [r['lam'] for r in rows]
        print('%s: %d pairs' % (path, n))
        print('  |lambda| = 1: %.1f%%;  quantiles 10/25/50/75/90/99%%: %s;  max %d' % (
            100.0 * sum(l == 1 for l in L) / n, quant(L, [.1, .25, .5, .75, .9, .99]), max(L)))
        inden = sum(r['lam'] in r['dens'] for r in rows)
        print('  lambda is a best-approximation denominator (<= 100) of a q2 root: %d of %d (%.0f%%); lambda <= 100: %d' % (
            inden, n, 100.0 * inden / n, sum(l <= 100 for l in L)))
        # by bins of |lambda|: exp_E, lognorm, alpha, skew
        print('  |lambda| bin    n    med exp_E  med lognorm  med alpha  med skew')
        for lo, hi in [(1, 1), (2, 9), (10, 99), (100, 999), (1000, 10 ** 12)]:
            v = [r for r in rows if lo <= r['lam'] <= hi]
            if v:
                md = lambda key: quant([r[key] for r in v], [.5])[0]
                print('  %6d-%-7d %4d   %7.2f    %7.2f     %6.2f   %9.3g' % (lo, hi, len(v), md('expE'), md('lognorm'), md('alpha'), md('skew')))
        # by raw a_d
        by = collections.defaultdict(list)
        for r in rows:
            by[r['a']].append(r['lam'])
        print('  by raw a_d: ' + ', '.join('%d: n %d, med %d, =1 %.0f%%' % (a, len(v), quant(v, [.5])[0], 100.0 * sum(x == 1 for x in v) / len(v)) for a, v in sorted(by.items())))
        print()

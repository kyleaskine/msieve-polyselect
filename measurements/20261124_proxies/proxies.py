#!/usr/bin/env python3
"""How well each cheap number predicts the next stage (README.md here). Read only, CPU.

    python3 proxies.py raw RUN_DIR...          raw hit -> e0 rank (needs import/hits.poly)
    python3 proxies.py fixture FIXTURE_DIR...  the same on msieve-s's sopt fixtures
    python3 proxies.py seeds RUN_DIR...        effort-50 seed -> its family's best breadth window

Features of a raw hit (all computable before sopt): a_d; |c3| (pol_expand's quantity);
nu = c3 + c2 Y1/|Y0| (the c3 left after the real x^2 g rotation that zeroes c2, which is
stage 1's per-collision coeff to first order); its sign against c5 (opposite: sopt can
translate it away); P/|nu| (P = Y1); the raw polynomial's sup norm at its best skew; and
a lookup of (sign, decile of |nu|, decile of P/|nu|), cross-fitted over two halves of the
hits. For each: Spearman's rho against the e0 order, the AUC for the e0 best 1%, the share
of the e0 best 1,000 that a filter keeping the predicted-best half or quarter would keep,
and the percentile of the job's winner's hit (0 = predicted best).
"""
import json
import math
import os
import random
import sys


def ranks(v):
    """average ranks, 0-based"""
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = 0.5 * (i + j)
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float('nan')


def auc(score, positive):
    """P(score of a positive > score of a negative), ties half"""
    r = ranks(score)
    npos = sum(positive)
    nneg = len(score) - npos
    s = sum(ri for ri, p in zip(r, positive) if p)
    return (s - npos * (npos - 1) / 2) / (npos * nneg)


def supnorm_log(c):
    """log of min over s of max_i |c_i| s^(i - 5/2) (the raw polynomial's sup norm)"""
    pts = [(i - 2.5, math.log(abs(x))) for i, x in enumerate(c) if x != 0]
    best = float('inf')
    cands = set()
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            if pts[a][0] != pts[b][0]:
                cands.add((pts[b][1] - pts[a][1]) / (pts[a][0] - pts[b][0]))
    for t in cands:
        best = min(best, max(l + e * t for e, l in pts))
    return best


def features(c, y1, y0):
    """dict of the raw features, each oriented so that larger = predicted better"""
    m = -y0
    nu = c[3] + c[2] * y1 / m
    return {'a_d': -math.log(abs(c[5])), 'c3': -math.log(abs(c[3]) + 1), 'nu': -math.log(abs(nu)),
            'opp': 1.0 if nu * c[5] < 0 else 0.0, 'P/nu': math.log(abs(y1) / abs(nu)),
            'supnorm': -supnorm_log(c), '_lnu': math.log(abs(nu)), '_lpn': math.log(abs(y1) / abs(nu))}


def lookup(rows, others, nb):
    """mean goodness by (sign, nb-tile of |nu|, nb-tile of P/|nu|): cross-fitted over two
    halves of the scored rows, and fitted on all of them for the others"""
    def tiles(key):
        v = sorted(r[key] for r in rows)
        return [v[int(i * (len(v) - 1) / nb)] for i in range(1, nb)]
    cn, cp = tiles('_lnu'), tiles('_lpn')
    cell = lambda r: (r['opp'], sum(1 for c in cn if r['_lnu'] > c), sum(1 for c in cp if r['_lpn'] > c))

    def fit(sel):
        acc = {}
        for r in sel:
            a = acc.setdefault(cell(r), [0.0, 0])
            a[0] += r['_good']
            a[1] += 1
        allm = sum(a[0] for a in acc.values()) / sum(a[1] for a in acc.values())
        return lambda r: acc[cell(r)][0] / acc[cell(r)][1] if cell(r) in acc and acc[cell(r)][1] >= 20 else allm
    for half in (0, 1):
        f = fit([r for i, r in enumerate(rows) if i % 2 != half])
        for i, r in enumerate(rows):
            if i % 2 == half:
                r['lookup'] = f(r)
    f = fit(rows)
    for r in others:
        r['lookup'] = f(r)


FEATS = ['a_d', 'c3', 'nu', 'opp', 'P/nu', 'supnorm', 'lookup']


def report(name, ref, n_total, extra, top1k, winners, nb, top_frac=0.01):
    """ref: a uniform sample of the corpus, each row with '_rank', its 0-based e0 rank among
    the corpus's n_total hits. extra: rows outside ref (the best 1,000, the winners) that
    get the lookup fitted on ref. The positives of the AUC are the ref rows in the corpus's
    best top_frac."""
    for r in ref:
        r['_good'] = 1.0 - r['_rank'] / n_total
    lookup(ref, extra, nb)
    pos = [r['_rank'] < top_frac * n_total for r in ref]
    n = len(ref)
    print('%s: %d of %d hits in the uniform sample, %d of them in the corpus\'s best %g%%; winner hit(s) found: %d' % (
        name, n, n_total, sum(pos), 100 * top_frac, len(winners)))
    print('  feature    rho(e0)   AUC best %g%%   best 1,000 kept by the best half / quarter   winner pct' % (100 * top_frac))
    for f in FEATS:
        if f == 'supnorm' and 'supnorm' not in ref[0]:
            continue
        x = [r[f] for r in ref]
        rho = spearman(x, [r['_good'] for r in ref])
        a = auc(x, pos)
        srt = sorted(x, reverse=True)
        half, quarter = srt[n // 2], srt[n // 4]
        kept = lambda t: sum(1 for r in top1k if r[f] >= t) / len(top1k) if top1k else float('nan')
        wp = ' '.join('%5.1f%%' % (100 * sum(1 for v in x if v > w[f]) / n) for w in winners) if winners else '-'
        print('  %-9s %+7.3f    %6.3f        %5.1f%% / %5.1f%%                          %s' % (
            f, rho, a, 100 * kept(half), 100 * kept(quarter), wp))
    print()


def load_hits(run):
    ranks_ = [int(l) - 1 for l in open(os.path.join(run, 'import', 'e0_rank.txt'))]
    rank = {h: r for r, h in enumerate(ranks_)}
    rows, cur, idx, n = [], {}, 0, None
    for line in open(os.path.join(run, 'import', 'hits.poly')):
        if line.startswith('n: '):
            continue
        if not line.strip():
            continue
        k, v = line.split(': ')
        cur[k] = int(v)
        if len(cur) == 8:
            c = [cur['c%d' % i] for i in range(6)]
            r = features(c, cur['Y1'], cur['Y0'])
            r['_rank'] = rank.get(idx)
            r['_y1'] = cur['Y1']
            rows.append(r)
            idx += 1
            cur = {}
    return rows


def winner_y1(run):
    for line in open(os.path.join(run, 'results', 'best.poly')):
        if line.startswith('Y1: '):
            return int(line[4:])
    return None


def cmd_raw(runs):
    for run in runs:
        rows = [r for r in load_hits(run) if r['_rank'] is not None]
        n_total = len(rows)
        random.seed(5)
        ref = [r for r in rows if random.random() < 0.25]
        inref = set(id(r) for r in ref)
        top1k = [r for r in rows if r['_rank'] < 1000]
        ys = []
        for d in (run, run + '_union', run + '_last2'):
            if os.path.exists(os.path.join(d, 'results', 'best.poly')):
                y = winner_y1(d)
                if y not in ys:
                    ys.append(y)
        ws = [[r for r in rows if r['_y1'] == y][0] for y in ys if any(r['_y1'] == y for r in rows)]
        extra = [r for r in top1k + ws if id(r) not in inref]
        report('%s (uniform 1 in 4)' % os.path.basename(run.rstrip('/')), ref, n_total, extra, top1k, ws, 10)


def cmd_fixture(dirs):
    import gzip
    for d in dirs:
        rand, top = [], []
        wy = None
        wp = os.path.join(d, 'winners', 'raw.poly')
        if os.path.exists(wp):
            for line in open(wp):
                if line.startswith('Y1: '):
                    wy = int(line[4:])
        hdr = None
        winners = []
        for line in gzip.open(os.path.join(d, 'sopt_sample.tsv.gz'), 'rt'):
            f = line.rstrip('\n').split('\t')
            if hdr is None:
                hdr = {k: i for i, k in enumerate(f)}
                continue
            c = [int(f[hdr['raw_c%d' % i]]) for i in range(6)]
            r = features(c, int(f[hdr['Y1']]), int(f[hdr['raw_Y0']]))
            r['_rank'] = int(f[hdr['rank_e0']]) - 1
            (rand if f[hdr['set']] == 'random' else top).append(r)
            if wy is not None and int(f[hdr['Y1']]) == wy:
                winners.append(r)
        # the random rows sample the hits outside the top set uniformly; add the top set at
        # the same rate for a uniform sample of the whole corpus
        n_total = max(r['_rank'] for r in rand) + 1
        rate = len(rand) / (n_total - len(top))
        random.seed(6)
        ref = rand + [r for r in top if random.random() < rate]
        inref = set(id(r) for r in ref)
        top1k = [r for r in top if r['_rank'] < 1000]
        extra = [r for r in top + winners if id(r) not in inref]
        report('%s fixture (its 10,000 random hits and the top set at their rate; corpus size from the largest rank)'
               % os.path.basename(d.rstrip('/')), ref, n_total, extra, top1k, winners, 5)


def lam(p):
    N, Y0, Y1 = int(p['n']), int(p['Y0']), int(p['Y1'])
    c = [int(p['c%d' % i]) for i in range(6)]
    return abs(sum(c[i] * (-Y0) ** i * Y1 ** (5 - i) for i in range(6))) // N


def cmd_seeds(runs):
    print('Effort-50 seeds (each job\'s 300; content seeds left out) against their family\'s best breadth')
    print('window: Spearman rho (window against minus the proxy), and the rank among the seeds of the')
    print('job winner\'s seed (1 = the proxy\'s best); for the sign, the winner\'s raw sign.')
    keys = ['exp_E', 'lognorm', 'lognorm+alpha', 'exp_E+0.05 log2 lam', 'exp_E+0.1 log2 lam', 'exp_E+0.2 log2 lam', 'opp sign']
    print('%-18s %5s  ' % ('job', 'seeds') + ' '.join('%-17s' % k for k in keys))
    for run in runs:
        seeds = json.load(open(os.path.join(run, 'seeds.json')))
        best = {}
        for r in json.load(open(os.path.join(run, 'scores', 'breadth.json'))):
            best[r['parent']] = max(best.get(r['parent'], 0.0), float(r['score']))
        raw = {}
        cur = {}
        for line in open(os.path.join(run, 'pipeline', 'top_input.ms')):
            line = line.strip()
            if ': ' not in line or line[0] in '#ns':
                continue
            k, v = line.split(': ')
            cur[k] = int(v)
            if len(cur) == 8:
                nu = cur['c3'] + cur['c2'] * cur['Y1'] / -cur['Y0']
                raw[cur['Y1']] = nu * cur['c5'] < 0
                cur = {}
        wy = winner_y1(run)
        pts = []
        for s in seeds:
            p = s['poly']
            if 'exp_E' not in p or s['parent'] not in best and str(s['parent']) not in best:
                continue
            sc = best.get(s['parent'], best.get(str(s['parent'])))
            y1 = int(p['Y1'])
            e, ln, al = float(p['exp_E']), float(p['lognorm']), float(p['alpha'])
            pts.append({'w': math.log(sc), 'y1': y1, 'exp_E': -e, 'lognorm': -ln, 'lognorm+alpha': -(ln + al),
                        'exp_E+0.05 log2 lam': -(e + 0.05 * math.log2(max(1, lam(p)))),
                        'exp_E+0.1 log2 lam': -(e + 0.1 * math.log2(max(1, lam(p)))),
                        'exp_E+0.2 log2 lam': -(e + 0.2 * math.log2(max(1, lam(p)))),
                        'opp sign': 1.0 if raw.get(y1, False) else 0.0})
        cells = []
        for k in keys:
            rho = spearman([q[k] for q in pts], [q['w'] for q in pts])
            wr = [q for q in pts if q['y1'] == wy]
            if k == 'opp sign':
                cells.append('%+.2f (win %s)' % (rho, ('opp' if wr[0][k] else 'same') if wr else '-'))
                continue
            rk = (1 + sum(1 for q in pts if q[k] > wr[0][k])) if wr else None
            cells.append('%+.2f (win %s)' % (rho, rk if rk is not None else '-'))
        print('%-18s %5d  ' % (os.path.basename(run.rstrip('/')), len(pts)) + ' '.join('%-17s' % c for c in cells))


if __name__ == '__main__':
    {'raw': cmd_raw, 'fixture': cmd_fixture, 'seeds': cmd_seeds}[sys.argv[1]](sys.argv[2:])

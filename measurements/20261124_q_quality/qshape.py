#!/usr/bin/env python3
"""Each hit's raw shape against its special-q (README.md here).

    python3 qshape.py RUN_DIR [RUN_DIR...]

For each run: its deduplicated hits (geometry.hits_path) and the e0 ranking of its import
(import/e0_rank.txt). q is Y1's 200,000-smooth part, kept when the rest is at least
p_min^2 (both p large primes; sq_work.py's rule). For each hit, nu = c3 + c2 Y1/|Y0|: the
c3 left after the real rotation by x^2 g that zeroes c2, the c3 that sopt's translation
has to cancel (sopt can when nu c5 < 0, opposite signs). Prints, by half-decade of q:
the share of the job's e0 best 10,000 per hit (1 = the job's average), the median
log10 |nu| and P/|nu| (P = Y1), the share of opposite signs, and the best-10,000 share
per hit of the opposite- and same-sign hits apart; then, for the opposite-sign hits, the
same share by quintile of |nu| (over the job) and band of P/|nu|.
"""
import collections
import importlib.util
import math
import os
import sys

import gmpy2

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('geometry', os.path.join(HERE, '..', '20261115_funnel', 'geometry.py'))
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


def primorial(limit):
    s = bytearray([1]) * (limit + 1)
    s[0:2] = b'\x00\x00'
    for i in range(2, int(limit ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    p = gmpy2.mpz(1)
    for i in range(limit + 1):
        if s[i]:
            p *= i
    return p


PR = primorial(200000)


def hits(run):
    """(c5, q, Y1, nu, e0 rank or -1) for each hit whose q is exact"""
    ranks = {}
    with open(os.path.join(run, 'import', 'e0_rank.txt')) as f:
        for r, line in zip(range(10000), f):
            ranks[int(line) - 1] = r
    n, cur, idx, out, pmin, dropped = None, {}, 0, [], {}, 0
    for line in open(geometry.hits_path(run)):
        if line.startswith('n: '):
            if n is None:
                n = int(line[3:])
                dn = geometry.default_norm(math.log10(n))
            continue
        if not line.strip() or line.startswith('#') or line.startswith('skew'):
            continue
        k, v = line.split(': ')
        cur[k] = int(v)
        if len(cur) < 8:
            continue
        c5, y1, m = cur['c5'], cur['Y1'], -cur['Y0']
        if c5 not in pmin:
            pmin[c5] = geometry.ranges(n, c5, dn)[3]
        s, r = gmpy2.mpz(1), gmpy2.mpz(y1)
        g = gmpy2.gcd(r, PR)
        while g > 1:
            s *= g
            r //= g
            g = gmpy2.gcd(r, g)
        if r >= pmin[c5] ** 2:
            out.append((c5, int(s), float(y1), cur['c3'] + cur['c2'] * y1 / m, ranks.get(idx, -1)))
        else:
            dropped += 1
        idx += 1
        cur = {}
    return n, idx, dropped, out


def main():
    for run in sys.argv[1:]:
        n, total, dropped, rows = hits(run)
        name = os.path.basename(run.rstrip('/'))
        H = len(rows)
        top = [r for r in rows if r[4] >= 0]
        base = len(top) / H
        print('%s (C%d): %d hits, %d with q exact, %d of the best 10,000 among them' % (
            name, len(str(n)), total, H, len(top)))
        print('  q from    hits  best10k/hit | med log|nu|  med P/|nu|  opposite | opp best10k/hit  same best10k/hit')
        by = collections.defaultdict(list)
        for r in rows:
            by[math.floor(2 * math.log10(r[1])) / 2 if r[1] > 1 else 0.0].append(r)
        for b in sorted(by):
            v = by[b]
            if len(v) < 1000:
                continue
            t = sum(1 for r in v if r[4] >= 0) / len(v) / base
            opp = [r for r in v if r[3] * r[0] < 0]
            same = [r for r in v if r[3] * r[0] >= 0]
            lnu = sorted(math.log10(abs(r[3])) for r in v)
            pn = sorted(r[2] / abs(r[3]) for r in v)
            rate = lambda w: sum(1 for r in w if r[4] >= 0) / len(w) / base if w else float('nan')
            print('  1e%-4.1f %8d %8.3f    | %8.2f %11.3g %9.3f | %10.3f %16.3f' % (
                b, len(v), t, lnu[len(lnu) // 2], pn[len(pn) // 2], len(opp) / len(v), rate(opp), rate(same)))
        opp = [r for r in rows if r[3] * r[0] < 0]
        lnu = sorted(math.log10(abs(r[3])) for r in opp)
        cuts = [lnu[int(i * (len(lnu) - 1) / 5)] for i in range(1, 5)]
        pbands = [-99, -2, -1.5, -1, -0.5, 0, 0.5, 99]
        tab = collections.defaultdict(lambda: [0, 0])
        for r in opp:
            nb = sum(1 for c in cuts if math.log10(abs(r[3])) > c)
            x = math.log10(r[2] / abs(r[3]))
            pb = max(i for i in range(len(pbands) - 1) if x >= pbands[i])
            tab[(nb, pb)][0] += 1
            tab[(nb, pb)][1] += r[4] >= 0
        print('  opposite signs, best10k/hit by |nu| quintile (rows, 0 = smallest) and log10 P/|nu| (columns; cells under 300 hits blank)')
        print('            ' + ''.join('%9s' % ('<%g' % pbands[i + 1] if i == 0 else '>=%g' % pbands[i]) for i in range(len(pbands) - 1)))
        for nb in range(5):
            cells = []
            for pb in range(len(pbands) - 1):
                h, t = tab[(nb, pb)]
                cells.append('%9.3f' % (t / h / base) if h >= 300 else '%9s' % '')
            print('    q%d      ' % nb + ''.join(cells))
        print()


if __name__ == '__main__':
    main()

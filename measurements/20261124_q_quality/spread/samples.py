#!/usr/bin/env python3
"""The C208 samples for the spread test (../README.md), written to OUT_DIR as CADO-format
.poly files with a .tsv beside each (index in hits.poly, a_d, q, P/|nu|, |nu|, e0 rank or -1).

    python3 samples.py OUT_DIR     (from the repo root)

Hits of runs/as3366_c208/import/hits.poly whose q is exact (../qshape.py's rule); nu and P
as there. Sets, in hits.poly order:
  low   2,000 opposite-sign hits with P/|nu| < 0.03            (random, seed 1)
  high  2,000 opposite-sign hits with 0.3 <= P/|nu| < 1         (seed 1, after low)
  same    500 same-sign hits with 0.3 <= P/|nu| < 1             (seed 1, after high)
  blo   every opposite-sign hit with 24.64 <= log10 |nu| < 24.82 and P/|nu| < 0.02
  bhi   7,000 of those with 0.3 <= P/|nu| < 1                   (seed 3)
  thr   the hits at e0 ranks 976-1025 and 9976-10025, for the best-1,000 and best-10,000
        thresholds (thr.ranks: each one's 0-based rank, in file order)
"""
import math
import os
import random
import sys

import gmpy2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import qshape  # noqa: E402  (primorial, geometry)

RUN = 'runs/as3366_c208'


def main():
    out = sys.argv[1]
    ranks = [int(l) - 1 for l in open(os.path.join(RUN, 'import', 'e0_rank.txt'))]
    rank = {h: r for r, h in enumerate(ranks)}
    thr = {ranks[r]: r for r in list(range(975, 1025)) + list(range(9975, 10025))}
    n, cur, idx, rows, pmin = None, {}, 0, [], {}
    path = os.path.join(RUN, 'import', 'hits.poly')
    for line in open(path):
        if line.startswith('n: '):
            if n is None:
                n = int(line[3:])
                dn = qshape.geometry.default_norm(math.log10(n))
            continue
        if not line.strip():
            continue
        k, v = line.split(': ')
        cur[k] = int(v)
        if len(cur) < 8:
            continue
        c5, y1, m = cur['c5'], cur['Y1'], -cur['Y0']
        if c5 not in pmin:
            pmin[c5] = qshape.geometry.ranges(n, c5, dn)[3]
        s, r = gmpy2.mpz(1), gmpy2.mpz(y1)
        g = gmpy2.gcd(r, qshape.PR)
        while g > 1:
            s *= g
            r //= g
            g = gmpy2.gcd(r, g)
        if r >= pmin[c5] ** 2:
            nu = cur['c3'] + cur['c2'] * y1 / m
            rows.append((idx, c5, int(s), float(y1) / abs(nu), abs(nu), nu * c5 < 0))
        idx += 1
        cur = {}
    random.seed(1)
    low = [x[0] for x in rows if x[5] and x[3] < 0.03]
    high = [x[0] for x in rows if x[5] and 0.3 <= x[3] < 1.0]
    same = [x[0] for x in rows if not x[5] and 0.3 <= x[3] < 1.0]
    pick = {'low': random.sample(low, 2000), 'high': random.sample(high, 2000), 'same': random.sample(same, 500)}
    win = [x for x in rows if x[5] and 24.64 <= math.log10(x[4]) < 24.82]
    random.seed(3)
    pick['blo'] = [x[0] for x in win if x[3] < 0.02]
    pick['bhi'] = random.sample([x[0] for x in win if 0.3 <= x[3] < 1.0], 7000)
    want = {}
    for k, v in pick.items():
        for i in v:
            want.setdefault(i, []).append(k)
    for i in thr:
        want.setdefault(i, []).append('thr')
    byidx = {x[0]: x for x in rows}
    files = {k: open(os.path.join(out, k + '.poly'), 'w') for k in list(pick) + ['thr']}
    info = {k: open(os.path.join(out, k + '.tsv'), 'w') for k in pick}
    thr_ranks = []
    idx, block = 0, []
    for line in list(open(path)) + ['\n']:
        if line.strip():
            block.append(line)
            continue
        if block:
            for k in want.get(idx, []):
                files[k].write(''.join(block) + '\n')
                if k == 'thr':
                    thr_ranks.append(thr[idx])
                else:
                    x = byidx[idx]
                    info[k].write('%d\t%d\t%d\t%.4g\t%.4g\t%d\n' % (idx, x[1], x[2], x[3], x[4], rank.get(idx, -1)))
            idx += 1
            block = []
    with open(os.path.join(out, 'thr.ranks'), 'w') as f:
        f.write(''.join('%d\n' % r for r in thr_ranks))
    for k, v in pick.items():
        print('%s: %d hits' % (k, len(v)))


if __name__ == '__main__':
    main()

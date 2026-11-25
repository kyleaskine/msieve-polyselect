#!/usr/bin/env python3
"""The spread test's tables (../README.md) from run.sh's outputs in DIR.

    python3 summary.py DIR

Each output line is: index, sopt's objective, lambda (c5 out / c5 in), and the exp_E sopt
prints (combined skewness), which is e0. The best-1,000 and best-10,000 thresholds are
the median e0 of the hits at ranks 976-1025 and 9976-10025.
"""
import math
import os
import sys


def load(d, s, t):
    """[(a_d, |nu|, e0, |lambda|)], aligned with the sample's .tsv"""
    info = [l.split('\t') for l in open(os.path.join(d, s + '.tsv'))]
    out = [l.split() for l in open(os.path.join(d, '%s_%s.txt' % (s, t)))]
    return [(int(i[1]), float(i[4]), float(o[3]), abs(float(o[2]))) for i, o in zip(info, out)]


def thresholds(d):
    ranks = [int(l) for l in open(os.path.join(d, 'thr.ranks'))]
    e0 = [float(l.split()[3]) for l in open(os.path.join(d, 'thr_f1.txt'))]
    t1 = sorted(e for r, e in zip(ranks, e0) if r < 2000)
    t10 = sorted(e for r, e in zip(ranks, e0) if r >= 2000)
    return t1[len(t1) // 2], t10[len(t10) // 2]


def wquant(rows, wt, key, p):
    rows = sorted(rows, key=key)
    W, acc = sum(wt(r) for r in rows), 0.0
    for r in rows:
        acc += wt(r)
        if acc >= p * W:
            return key(r)
    return float('nan')


def main():
    d = sys.argv[1]
    T1, T10 = thresholds(d)
    print('e0 thresholds: best 1,000 %.3f, best 10,000 %.3f' % (T1, T10))
    print()
    print('Unmatched samples (2,000 opposite-sign hits each, 500 same-sign): replace = the')
    print('candidates of a hit with F times its Y1; add = those and the original ones.')
    print('sample  P/|nu|     run        mean e0  mean change  better  worse  <=best10k  median |lambda|')
    spans = {'low': '< 0.03', 'high': '0.3-1', 'same': '0.3-1'}
    for s, tags in (('low', ('f1', 'f3', 'f10', 'f30', 'f100', 'f300', 'add30')),
                    ('high', ('f1', 'f3', 'f10', 'f30', 'f100', 'add30')), ('same', ('f1', 'f30'))):
        base = load(d, s, 'f1')
        n = len(base)
        for t in tags:
            v = load(d, s, t)
            dd = [b[2] - a[2] for a, b in zip(base, v)]
            lam = sorted(x[3] for x in v)
            name = 'as now' if t == 'f1' else ('add x' + t[3:] if t.startswith('add') else 'replace x' + t[1:])
            print('%-6s  %-8s  %-11s  %7.3f   %+8.4f   %5d  %5d   %6.2f%%   %8.0f' % (
                s, spans[s], name, sum(x[2] for x in v) / n, sum(dd) / n, sum(1 for x in dd if x < -0.0005),
                sum(1 for x in dd if x > 0.0005), 100 * sum(1 for x in v if x[2] <= T10) / n, lam[n // 2]))
        print()
    lnu = sorted(math.log10(r[1]) for r in load(d, 'blo', 'f1'))
    cuts = [lnu[int(i * (len(lnu) - 1) / 6)] for i in range(1, 6)]

    def stratum(r):
        return (r[0], sum(1 for c in cuts if math.log10(r[1]) > c))
    print('Matched samples (opposite signs, log10 |nu| 24.64-24.82): low q = all 6,932 with')
    print('P/|nu| < 0.02, high q = 7,000 with P/|nu| 0.3-1, reweighted to the low-q sample\'s')
    print('(a_d, sixth of |nu|) strata.')
    print('q     candidates        mean e0   1st pct  <=best10k  <=60.0  <=60.3  median |lambda|')
    lo_strata = {}
    for r in load(d, 'blo', 'f1'):
        lo_strata[stratum(r)] = lo_strata.get(stratum(r), 0) + 1
    for s, tags in (('blo', ('f1', 'add100', 'multi')), ('bhi', ('f0.03', 'f0.3', 'f1', 'add100', 'multi'))):
        for t in tags:
            v = load(d, s, t)
            if s == 'blo':
                v = [r for r in v if stratum(r) in lo_strata]
                w = {k: 1.0 for k in lo_strata}
            else:
                counts = {}
                for r in v:
                    counts[stratum(r)] = counts.get(stratum(r), 0) + 1
                w = {k: lo_strata[k] / counts[k] for k in lo_strata if k in counts}

            def wt(r):
                return w.get(stratum(r), 0.0)
            W = sum(wt(r) for r in v)
            frac = lambda x: 100 * sum(wt(r) for r in v if r[2] <= x) / W
            name = {'f1': 'as now', 'add100': 'add x100', 'multi': 'Y1-free set'}.get(t, 'replace x' + t[1:])
            print('%-4s  %-15s  %8.3f  %7.3f   %6.2f%%  %6.2f%%  %6.2f%%  %8.0f' % (
                'low' if s == 'blo' else 'high', name, sum(wt(r) * r[2] for r in v) / W,
                wquant(v, wt, lambda r: r[2], 0.01), frac(T10), frac(60.0), frac(60.3),
                wquant(v, wt, lambda r: r[3], 0.5)))
        print()


if __name__ == '__main__':
    main()

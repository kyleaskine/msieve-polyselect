#!/usr/bin/env python3
"""Two sets of one coefficient's hits, compared by effort-0 exp_E (README.md here).

    python3 band_e0.py A.e0 B.e0 [LABEL_A LABEL_B]

Each file is polyselect sopt's output (effort 0): the exp_E of each size-optimized
polynomial, from its "# side 1 lognorm ..., exp_E ..." line. Lower exp_E is better.
Prints each set's size and quantiles, then, for the pooled best K (K = 100, 1000, 10000),
how many come from each set against its share of all hits (enrichment 1 = like all hits).
"""
import re
import sys


def exp_e(path):
    out, opt = [], False
    for line in open(path):
        if line.startswith('### Size-optimized polynomial'):
            opt = True
            continue
        if line.startswith('### Input raw polynomial'):
            opt = False
            continue
        if opt:
            m = re.search(r'exp_E ([0-9.]+)', line)
            if m:
                out.append(float(m.group(1)))
                opt = False
    return out


def main():
    a, b = exp_e(sys.argv[1]), exp_e(sys.argv[2])
    la, lb = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ('A', 'B')
    for name, v in ((la, a), (lb, b)):
        s = sorted(v)
        q = lambda f: s[int(f * len(s))]
        print('%-22s %7d hits; best %.2f; 0.1%% %.2f; 1%% %.2f; 10%% %.2f; median %.2f' % (
            name, len(s), s[0], q(0.001), q(0.01), q(0.1), q(0.5)))
    pool = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
    sa = len(a) / (len(a) + len(b))
    for k in (100, 1000, 10000):
        top = pool[:k]
        na = sum(1 for _, w in top if w == 0)
        print('pooled best %5d (exp_E <= %.2f): %s %d (enrichment %.2f), %s %d (enrichment %.2f)' % (
            k, top[-1][0], la, na, (na / k) / sa, lb, k - na, ((k - na) / k) / (1 - sa)))


if __name__ == '__main__':
    main()

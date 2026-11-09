#!/usr/bin/env python3
"""Check fixtures/numeric/c188_e0_sample.dump.tsv against the stats lines that s23_sopt
printed in the golden run (c188_e0_sample.txt). Each dumped double, rounded as CADO
prints it, must reproduce the text exactly:

  skew: %.3f      # side 1 lognorm %.2f, exp_E %.2f, alpha %.2f (proj %.2f), N real roots

This ties the hex dump to the golden text, so the M1 port can be held to the dump.
Tooling only.

  python3 -I tools/reference/verify_dumps.py fixtures/numeric
"""

import glob
import re
import sys

# CADO prints "1 real root" in the singular.
STATS = re.compile(r'^# side 1 lognorm (\S+), exp_E (\S+), alpha (\S+) \(proj (\S+)\), (\d+) real roots?$')


def printed(path):
    """(skew text, lognorm, exp_E, alpha, proj, rroots) per output polynomial, in order."""
    out, skew, mode = [], None, None
    for line in open(path):
        if line.startswith('### Size-optimized'):
            mode, skew = 'out', None
        elif line.startswith('### Input'):
            mode = 'in'
        elif mode == 'out' and line.startswith('skew:'):
            skew = line.split()[1]
        elif mode == 'out':
            m = STATS.match(line)
            if m:
                out.append((skew, *m.groups()))
                mode = None
    return out


def dumped(path):
    rows: list = []
    cols: list = []
    for line in open(path):
        if line.startswith('#index'):
            cols = line[1:].rstrip('\n').split('\t')
        elif not line.startswith('#'):
            rows.append(dict(zip(cols, line.rstrip('\n').split('\t'))))
    return rows


def check_final(d, run):
    """CADO MurphyE at K = 256000 and the declared skew, printed %.6e, must equal column 4
    of the run's scores/final.tsv (cado_murphy -useskew -Keval 256000)."""
    rows = dumped(f'{d}/{run}_final.dump.tsv')
    scores = [line.rstrip('\n').split('\t') for line in open(f'{d}/{run}_final.scores.tsv')]
    if len(rows) != len(scores):
        sys.exit(f'{run}: {len(rows)} dump rows but {len(scores)} score rows')
    bad = 0
    for i, (r, s) in enumerate(zip(rows, scores)):
        mine = '%.6e' % float.fromhex(r['murphy_K256000'])
        skew_ok = float.fromhex(r['skew']) == float(s[2])
        if mine != s[3] or not skew_ok:
            bad += 1
            if bad <= 10:
                print(f'{run} row {i}: scores MurphyE {s[3]} skew {s[2]}; dump {mine} skew {r["skew"]}')
    print(f'{run}_final: {len(rows)} rows, {bad} differ from scores/final.tsv MurphyE')
    return bad


def check_stats(name, text, rows):
    """Each dumped row, rounded as CADO prints it, must equal its printed stats line."""
    if len(text) != len(rows):
        sys.exit(f'{name}: {len(text)} printed stats lines but {len(rows)} dump rows')
    bad = 0
    for i, (t, r) in enumerate(zip(text, rows)):
        x = {k: float.fromhex(v) for k, v in r.items() if k not in ('index', 'nrroots')}
        mine = ('%.3f' % x['skew'], '%.2f' % x['lognorm'], '%.2f' % x['exp_E'],
                '%.2f' % x['alpha_f'], '%.2f' % x['alpha_proj_B'], r['nrroots'])
        if mine != t:
            bad += 1
            if bad <= 10:
                print(f'{name} row {i}: printed {t} dump {mine}')
    print(f'{name}: {len(rows)} rows, {bad} differ from the printed stats')
    return bad


def main():
    d = sys.argv[1]
    bad = check_stats('c188_e0_sample', printed(f'{d}/c188_e0_sample.txt'),
                      dumped(f'{d}/c188_e0_sample.dump.tsv'))
    # make_dumps.sh dumps the fallback pairs in sorted file order.
    fallback = sorted(glob.glob(f'{d}/../sopt_fallback/*.sopt_e0.txt'))
    bad += check_stats('sopt_fallback', [t for f in fallback for t in printed(f)],
                       dumped(f'{d}/sopt_fallback.dump.tsv'))
    bad += check_final(d, 'c188') + check_final(d, 'c194')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()

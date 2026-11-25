#!/usr/bin/env python3
"""The root-recovery replay's figures (README.md here) from run.sh's three outputs in DIR.

    python3 summary.py DIR

Each line: index, printed exp_E (e0), lambda, real q2 roots the double path found, the sign
of the resultant's exact discriminant, roots added. base = CADO's path, add = the missed
exact roots added (PS_ROOTS=1), exact = the exact roots only (PS_ROOTS=2).
"""
import os
import sys

d = sys.argv[1]
load = lambda t: [l.split() for l in open(os.path.join(d, t + '.txt'))]
base, add, exact = load('base'), load('add'), load('exact')
n = len(base)
miss = [i for i, x in enumerate(base) if int(x[4]) > 0 and int(x[3]) < 2]
spur = [i for i, x in enumerate(base) if int(x[4]) < 0 and int(x[3]) > 0]
print('%d hits: %d with real roots (exact discriminant > 0) that the double path missed (%d of them found none);'
      % (n, len(miss), sum(1 for i in miss if int(base[i][3]) == 0)))
print('  %d with roots in double where the exact discriminant is negative; %d with it exactly 0' % (
    len(spur), sum(1 for x in base if int(x[4]) == 0)))


def change(rows, idx, label):
    dd = [float(rows[i][1]) - float(base[i][1]) for i in idx]
    other = sum(1 for i in range(n) if i not in set(idx) and rows[i][1] != base[i][1])
    print('%s: on the %d hits mean %+.3f nats, better by > 0.005 on %d, worse on %d; other hits changed: %d' % (
        label, len(idx), sum(dd) / len(dd), sum(1 for x in dd if x < -0.005), sum(1 for x in dd if x > 0.005), other))
    return dd


dd = change(add, miss, 'missed roots added')
q = sorted(-x for x in dd)
print('  gain quantiles: 10%% %.3f, median %.3f, 90%% %.3f, max %.3f' % (q[len(q) // 10], q[len(q) // 2], q[9 * len(q) // 10], q[-1]))
e0 = sorted(float(x[1]) for x in base)
pct = lambda v: 100.0 * sum(1 for x in e0 if x < v) / n
b = sorted(pct(float(base[i][1])) for i in miss)
a = sorted(pct(float(add[i][1])) for i in miss)
print('  their e0 percentile in the sample (0 = best): median %.1f before, %.1f after' % (b[len(b) // 2], a[len(a) // 2]))
for t in (1, 5, 10, 25):
    thr = e0[int(t / 100 * n)]
    print('  in the sample\'s best %2d%%: %3d before, %3d after' % (
        t, sum(1 for i in miss if float(base[i][1]) <= thr), sum(1 for i in miss if float(add[i][1]) <= thr)))
change(exact, spur, 'exact roots only (spurious ones dropped)')
change(exact, miss, 'exact roots only, on the missed-root hits')

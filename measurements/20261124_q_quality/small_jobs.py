#!/usr/bin/env python3
"""P/|nu| (README.md here) of each job's e0 best 1,000 (its pipeline/top_input.ms), for jobs
whose hit corpus isn't kept.   python3 small_jobs.py RUN_DIR...   (from runs/)"""
import os
import sys

for run in sys.argv[1:]:
    cur, v = {}, []
    for line in open(os.path.join(run, 'pipeline', 'top_input.ms')):
        line = line.strip()
        if ': ' not in line or line[0] in '#ns':
            continue
        k, x = line.split(': ')
        cur[k] = int(x)
        if len(cur) == 8:
            nu = cur['c3'] + cur['c2'] * cur['Y1'] / -cur['Y0']
            v.append((cur['Y1'] / abs(nu), nu * cur['c5'] < 0))
            cur = {}
    pn = sorted(x[0] for x in v)
    print('%-12s median P/|nu| %8.3g   10th pct %8.3g   90th pct %8.3g   opposite signs %.2f' % (
        os.path.basename(run.rstrip('/')), pn[len(pn) // 2], pn[len(pn) // 10], pn[9 * len(pn) // 10],
        sum(1 for x in v if x[1]) / len(v)))

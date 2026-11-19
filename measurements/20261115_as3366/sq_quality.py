#!/usr/bin/env python3
"""Are hits from larger special-q better? (README.md here)

    python3 sq_quality.py RUN_DIR [RUN_DIR ...]

A hit's Y1 is p1 p2 q, with p1 and p2 in the coefficient's p range (a factor 2.4 wide,
from ../20261115_funnel/geometry.py's port of coefficient_ranges at msieve's default
norm). So q ~ Y1 / p^2, with p the range's geometric middle, to within a factor of
about 2.4 either way. For each run directory this bins the hits by that estimate, one
decade of q a bin, and prints per bin: the hits, the share of the job's e0 best 1,000
and best 10,000 found there against the share of all hits (enrichment 1 = like all
hits), and the bins of the 300 seeds and of the winner. The work per bin isn't known
(hits per q-root may vary), so this compares quality per hit, not per GPU hour.
"""
import importlib.util
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('geometry', os.path.join(HERE, '..', '20261115_funnel', 'geometry.py'))
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


def main():
    geometry.self_check()
    for run in sys.argv[1:]:
        name = os.path.basename(run.rstrip('/'))
        n, y1, c5 = None, [], []
        with open(geometry.hits_path(run)) as f:
            for line in f:
                if n is None and line.startswith('n: '):
                    n = int(line[3:])
                elif line.startswith('Y1: '):
                    y1.append(int(line[4:]))
                elif line.startswith('c5: '):
                    c5.append(int(line[4:]))
        if n is None or len(y1) != len(c5):
            raise SystemExit('%s: unreadable hits' % name)
        dn = geometry.default_norm(math.log10(n))
        pmid = {}
        for a in set(c5):
            _, _, qmax, pmin, pmax = geometry.ranges(n, a, dn)
            pmid[a] = (math.sqrt(pmin * pmax), qmax)
        qd = [math.log10(max(1.0, y / pmid[a][0] ** 2)) for y, a in zip(y1, c5)]
        with open(os.path.join(run, 'import', 'e0_rank.txt')) as f:
            ranks = [int(l) - 1 for _, l in zip(range(10000), f)]
        top1k, top10k = set(ranks[:1000]), set(ranks)
        # the seeds' and the winner's raw hits, by Y1 (sopt and ropt keep Y1)
        by_y1 = {}
        for i, y in enumerate(y1):
            by_y1.setdefault(y, i)
        seeds = [by_y1.get(int(s['poly']['Y1'])) for s in json.load(open(os.path.join(run, 'seeds.json')))
                 if s['content'] == 1]
        best = {}
        for line in open(os.path.join(run, 'results', 'best.poly')):
            if ':' in line:
                k, v = line.split(':', 1)
                best[k.strip()] = v.strip()
        win = by_y1.get(int(best['Y1']))
        bins = {}
        for i, d in enumerate(qd):
            b = bins.setdefault(int(d), [0, 0, 0, 0])
            b[0] += 1
            b[1] += i in top1k
            b[2] += i in top10k
        for i in seeds:
            if i is not None:
                bins[int(qd[i])][3] += 1
        total = len(qd)
        print('%s: %d hits; q max %.3g (clamped)' % (name, total, max(q for _, q in pmid.values())))
        print('  q decade     hits  share   top1k enrich  top10k enrich  seeds')
        for k in sorted(bins):
            h, t1, t10, s = bins[k]
            share = h / total
            print('  1e%-2d..1e%-2d %8d %5.1f%% %6d %5.2f %7d %6.2f %6d%s' % (
                k, k + 1, h, 100 * share, t1, (t1 / 1000) / share, t10, (t10 / 10000) / share, s,
                '   <- winner' if win is not None and int(qd[win]) == k else ''))
        if win is not None:
            print('  winner: q ~ %.3g (input %d, e0 rank %d)' % (10 ** qd[win], win + 1,
                  ranks.index(win) + 1 if win in top10k else -1))


if __name__ == '__main__':
    main()

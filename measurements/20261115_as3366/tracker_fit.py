#!/usr/bin/env python3
"""A "good enough" MurphyE for a composite, from the aliquot tracker's records (README.md
here).

    python3 tracker_fit.py [LOG10_N ...]

tracker_summary.json is GET https://aliquot.kyleaskine.com/api/polynomial-records
(2026-11-15): the best MurphyE per composite size, on the tracker's scale (its bundled
skewopt: msieve's MurphyE at the best skew). One record per size is noisy, so this
fits log10(best E) against digits, once over 150-216 digits and once over the 31
sizes nearest (+-15 digits), and evaluates both at x = log10 N + 0.5 (a d-digit
composite has log10 N in [d-1, d)). With no arguments it prints the line at the six
jobs of measurements/20261115_backups/, AS3366's C208 and the C214.

That places every record mid-decade, but a record's leading digits vary: most of them are
world records, which are often on numbers starting with 1 (the user, 2026-11-17).
tracker_best_prefix.json is GET /api/polynomial-records?digits=N&limit=1 for each size
150-216 (2026-11-17): each size's best, with its composite's first 8 digits. The second
fit uses them: log10(best E) against the record's own log10 N, degree 5 only, evaluated
at the job's log10 N.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = [('C156', 155.335), ('C166', 165.703), ('C170', 169.003), ('C188', 187.074), ('C207', 206.103),
        ('C210', 209.528), ('AS3366 C208', 207.299), ('C214', 213.3795)]


def points():
    d = json.load(open(os.path.join(HERE, 'tracker_summary.json')))
    d = d.get('data', d)
    return [(s['compositeDigits'], math.log10(s['bestMurphyE'])) for s in d['sizes'] if s['bestMurphyE']]


def points_prefix():
    """(log10 N, log10 E) of each size's best degree-5 record, None if not fetched"""
    path = os.path.join(HERE, 'tracker_best_prefix.json')
    if not os.path.exists(path):
        return None
    best = json.load(open(path))['best']
    return [(int(k) - 1 + math.log10(int(v['compositePrefix']) / 1e7), math.log10(v['murphyE']))
            for k, v in best.items() if v['degree'] == 5]


def fit(pts, lo, hi):
    p = [(x, y) for x, y in pts if lo <= x <= hi]
    n = len(p)
    mx = sum(x for x, _ in p) / n
    my = sum(y for _, y in p) / n
    b = sum((x - mx) * (y - my) for x, y in p) / sum((x - mx) ** 2 for x, _ in p)
    a = my - b * mx
    sd = math.sqrt(sum((y - a - b * x) ** 2 for x, y in p) / (n - 2))
    return a, b, sd, n


def main():
    pts = points()
    jobs = [('log10 N %s' % v, float(v)) for v in sys.argv[1:]] or JOBS
    a, b, sd, n = fit(pts, 150, 216)
    print('150-216 digits: %d sizes, log10 E = %.4f %+.5f d (%.1f%% a digit), residual sd x%.3f' % (
        n, a, b, 100 * (10 ** b - 1), 10 ** sd))
    for name, L in jobs:
        x = L + 0.5
        la, lb, lsd, ln = fit(pts, round(x) - 15, round(x) + 15)
        print('%-16s x %.2f: line %.3e (150-216), %.3e (local, %d sizes, sd x%.2f)' % (
            name, x, 10 ** (a + b * x), 10 ** (la + lb * x), ln, 10 ** lsd))
    pp = points_prefix()
    if pp is None:
        return
    a, b, sd, n = fit(pp, 149, 216)
    print('by the records\' own log10 N (degree 5): %d records, log10 E = %.4f %+.5f log10 N, residual sd x%.3f' % (
        n, a, b, 10 ** sd))
    for name, L in jobs:
        la, lb, lsd, ln = fit(pp, L - 15, L + 15)
        print('%-16s log10 N %.2f: line %.3e (150-216), %.3e (local, %d records, sd x%.2f)' % (
            name, L, 10 ** (a + b * L), 10 ** (la + lb * L), ln, 10 ** lsd))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Where a polynomial sits among every polynomial the aliquot tracker holds (README.md
here), not only each size's best (tracker_fit.py).

    python3 tracker_all.py [LOG10_N E ...]

tracker_all_polys.json is GET /api/polynomial-records?digits=N&limit=100&page=P for every
size 145-216 and every page (2026-11-28): the stored polynomial of each composite that has
one, with its composite's first 8 digits, on the tracker's scale (its skewopt). Degree 5
only. It fits log10 E against each polynomial's own log10 N, over all sizes and over the
polynomials within +-10 digits of the job, and prints each job's ratio to the fit, its z
(residual over the residual sd) and its percentile among the residuals. Polynomials whose
MurphyE equals a job's (to 1e-6) are left out of the fits: the job's own submission. That
is done for this week's jobs (JOBS, STANDALONE_PLAN.md, 2026-11-25 to 11-29) as well as
for any given on the command line, so a job placed by hand is fitted against the same set
as tracker_all.txt. With no arguments it places JOBS.
"""
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = [('AS3270 C157', 156.1542, 3.18789538e-12), ('AS1464 C158', 157.5674, 2.46138670e-12),
        ('AS1512 C173', 172.7367, 3.17238276e-13), ('AS3408 C177', 176.9814, 1.56023108e-13),
        ('AS2712 C188', 187.5292, 3.33328511e-14), ('C192 (stdkmd)', 191.8714, 1.96508092e-14),
        ('C204', 203.0381, 3.55740385e-15), ('AS2664 C178', 177.535, 1.57959677e-13),
        ('AS1464 C180', 179.4268, 1.16889020e-13), ('AS2232 C183', 182.6068, 7.01595865e-14),
        ('AS1134 C193', 192.7788, 1.66246205e-14), ('AS3270 C189', 188.3927, 3.17948771e-14),
        ('AS3373380 C151', 150.349, 6.37053141e-12),
        ('AS9336 C167', 166.5868, 7.53082716e-13),
        ('AS1632 C182', 181.1734, 8.43692964e-14),
        ('AS2484 C185', 184.7707, 5.44004773e-14),
        ('AS3432 C194', 193.8195, 1.43656834e-14),
        ('AS1734 C172', 171.4044, 3.82840561e-13),
        ('AS2982 C196', 195.742, 1.09462911e-14),
        ('AS276 C177', 176.0702, 1.79042023e-13),
        ('AS19560 C198', 197.0111, 8.87450791e-15),
        ('AS564 C205', 204.2247, 3.26027746e-15),
        ('AS4788 C217', 216.7684, 4.47305790e-16),
        ('AS966 C205', 204.6463, 3.11918037e-15),
        ('C167 (laptop)', 166.2031, 7.71644001e-13),
        ('C181 (laptop)', 180.4704, 9.46441566e-14),
        ('AS18528 C203 (laptop)', 202.1427, 3.95580604e-15),
        ('AS933436 C198', 197.0110, 8.14005105e-15)]


def fit(pts):
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    a = my - b * mx
    r = [y - (a + b * x) for x, y in pts]
    return a, b, r, statistics.pstdev(r)


def main():
    a = sys.argv[1:]
    if len(a) % 2:
        sys.exit('usage: tracker_all.py [LOG10_N E ...] (pairs: got %d values)' % len(a))
    jobs = [('job %d' % (i // 2 + 1), float(a[i]), float(a[i + 1])) for i in range(0, len(a), 2)] or JOBS
    own = [e for _, _, e in JOBS + jobs]
    polys = json.load(open(os.path.join(HERE, 'tracker_all_polys.json')))['polynomials']
    pts = []
    for p in polys:
        if p['degree'] != 5 or not p['murphyE'] or not p['compositePrefix']:
            continue
        if any(abs(p['murphyE'] / e - 1) < 1e-6 for e in own):
            continue
        pre = p['compositePrefix']
        pts.append((p['compositeDigits'] - len(pre) + math.log10(int(pre)), math.log10(p['murphyE'])))
    ga, gb, gr, gsd = fit(pts)
    print('all sizes: %d polynomials, log10 E = %.4f %+.5f log10 N, residual sd x%.3f' % (len(pts), ga, gb, 10 ** gsd))
    print('%-14s %9s %6s %7s %8s %8s' % ('job', 'vs line', 'z', 'pctile', 'local n', 'local z'))
    for name, x, e in jobs:
        res = math.log10(e) - (ga + gb * x)
        pct = sum(1 for q in gr if q < res) / len(gr)
        loc = [p for p in pts if abs(p[0] - x) <= 10]
        la, lb, _, lsd = fit(loc)
        print('%-14s %9.3f %6.2f %6.0f%% %8d %8.2f' % (name, 10 ** res, res / gsd, 100 * pct, len(loc),
                                                    (math.log10(e) - (la + lb * x)) / lsd))


if __name__ == '__main__':
    main()

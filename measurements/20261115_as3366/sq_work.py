#!/usr/bin/env python3
"""Hits and good hits per unit of special-q work, by band of q (README.md here).

    build/qroots N_FILE A_D... > qroots.tsv     (qroots.cpp here)
    python3 sq_work.py RUN_DIR qroots.tsv

A hit's Y1 is p1 p2 q. The special-q's primes are at most 200,000 (the factory's
fb_only list), and the p are products of primes in [100, 5000] or single large primes
in [p_min, p_max]. So when both p are large primes, the 200,000-smooth part of Y1 is q
exactly and the rest is at least p_min^2. Those hits are kept (the rest can't be split
for certain and are counted apart). Per half-decade of q this prints the share of the
coefficient's special-q roots (the work), of the kept hits, and of the kept hits in
the job's e0 best 1,000 and 10,000, and the last three over the first: hits and good
hits per unit of work, 1 = the coefficient's average.
"""
import importlib.util
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('geometry', os.path.join(HERE, '..', '20261115_funnel', 'geometry.py'))
if spec is None or spec.loader is None:
    raise SystemExit('geometry.py not found')
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


def primorial(limit):
    sieve = bytearray([1]) * (limit + 1)
    sieve[0:2] = b'\x00\x00'
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
    prod = 1
    for i in range(limit + 1):
        if sieve[i]:
            prod *= i
    return prod


def main():
    run, qfile = sys.argv[1], sys.argv[2]
    work = {}   # half-decade -> special-q roots, over all the job's a_d
    ads = set()
    for line in open(qfile):
        a, h, _, _, cnt = line.split('\t')
        ads.add(int(a))
        work[float(h)] = work.get(float(h), 0) + int(cnt)
    P = primorial(200000)
    n, y1, c5 = None, [], []
    with open(geometry.hits_path(run)) as f:
        for line in f:
            if n is None and line.startswith('n: '):
                n = int(line[3:])
            elif line.startswith('Y1: '):
                y1.append(int(line[4:]))
            elif line.startswith('c5: '):
                c5.append(int(line[4:]))
    if n is None:
        raise SystemExit('no n')
    dn = geometry.default_norm(math.log10(n))
    pmin = {a: geometry.ranges(n, a, dn)[3] for a in set(c5)}
    missing = set(c5) - ads
    if missing:
        raise SystemExit('qroots.tsv lacks a_d %s' % sorted(missing))
    with open(os.path.join(run, 'import', 'e0_rank.txt')) as f:
        ranks = [int(l) - 1 for _, l in zip(range(10000), f)]
    top1k, top10k = set(ranks[:1000]), set(ranks)
    hb = {}
    unsplit = [0, 0, 0]
    for i, (y, a) in enumerate(zip(y1, c5)):
        s, r = 1, y
        g = math.gcd(r, P)
        while g > 1:
            s *= g
            r //= g
            g = math.gcd(r, g)
        if r < pmin[a] ** 2:
            unsplit[0] += 1
            unsplit[1] += i in top1k
            unsplit[2] += i in top10k
            continue
        h = math.floor(2 * math.log10(s)) / 2 if s > 1 else 0.0
        b = hb.setdefault(h, [0, 0, 0])
        b[0] += 1
        b[1] += i in top1k
        b[2] += i in top10k
    W = sum(work.values())
    H = sum(b[0] for b in hb.values())
    T1 = sum(b[1] for b in hb.values())
    T10 = sum(b[2] for b in hb.values())
    print('%s: %d hits, %d with both p large primes (q exact); %d unsplit (%d of the best 1,000, %d of the best 10,000)'
          % (os.path.basename(run.rstrip('/')), len(y1), H, unsplit[0], unsplit[1], unsplit[2]))
    print('  q from     work    hits  top1k top10k | hits/work top1k/work top10k/work  top10k/hit')
    for h in sorted(set(work) | set(hb)):
        w = work.get(h, 0) / W
        b = hb.get(h, [0, 0, 0])
        if w == 0 and b[0] == 0:
            continue
        f = lambda x: '%6.2f' % x if w > 0 else '     -'
        print('  1e%-4.1f %6.2f%% %6.2f%% %6d %6d | %s     %s      %s      %s' % (
            h, 100 * w, 100 * b[0] / H, b[1], b[2], f((b[0] / H) / w) if w else '     -',
            f((b[1] / T1) / w) if w else '     -', f((b[2] / T10) / w) if w else '     -',
            '%6.2f' % ((b[2] / T10) / (b[0] / H)) if b[0] else '     -'))


if __name__ == '__main__':
    main()

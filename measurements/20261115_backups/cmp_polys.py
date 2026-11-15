#!/usr/bin/env python3
"""Compare two polynomial files record by record, ignoring the order of each record's
lines (README.md here).

    python3 cmp_polys.py MINE THEIRS

Each file is a sequence of records separated by blank lines, each line "key: value"
(polyselect import's hits.poly writes n, Y0, Y1, c0..c5; msieve-s's
msieve.dat.deduped.ms writes n, c5..c0, Y1, Y0). Records are compared as {key: value} in
file order. Prints the counts and the first few differences; exits 0 only if every
record agrees.
"""
import sys


def records(path):
    rec = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                if rec:
                    yield rec
                rec = {}
                continue
            if line.startswith('#'):
                continue
            k, v = line.split(':', 1)
            rec[k.strip()] = v.strip()
    if rec:
        yield rec


def main():
    a, b = records(sys.argv[1]), records(sys.argv[2])
    n = diff = shown = 0
    while True:
        x, y = next(a, None), next(b, None)
        if x is None or y is None:
            rest_a = (0 if x is None else 1) + sum(1 for _ in a)
            rest_b = (0 if y is None else 1) + sum(1 for _ in b)
            break
        n += 1
        if x != y:
            diff += 1
            if shown < 5:
                shown += 1
                ks = sorted(set(x) | set(y))
                print('record %d differs: %s' % (n - 1, ', '.join(
                    '%s %s/%s' % (k, x.get(k), y.get(k)) for k in ks if x.get(k) != y.get(k))))
    print('records compared %d; differing %d; left over: mine %d, theirs %d' % (n, diff, rest_a, rest_b))
    sys.exit(0 if diff == 0 and rest_a == 0 and rest_b == 0 else 1)


if __name__ == '__main__':
    main()

"""How early in its own coefficient was each winning hit available?"""
import csv
from itertools import combinations
from math import gcd, prod
from pathlib import Path
import re
import subprocess
import sys

from prefixes import RUNS, hits_path, read_json, records
from audit import audit, check, parse, quality
from recover import recover

HERE = Path(__file__).resolve().parent
TOOL = RUNS.parent / 'build/early-stop/position'


def possible_q(p, low, high, qmax):
    # The two other factors are each a large prime or a product of primes in
    # [100,5000]. Overinclude possibilities and decline to time ambiguous hits.
    primes = [int(x) for x in subprocess.check_output(['factor', str(p)], text=True).split()[1:]]
    assert prod(primes) == p and low > 200000
    choices = {x for x in primes if low <= x <= high}
    smooth = [x for x in primes if 100 <= x <= 5000]
    for i in range(2, len(smooth)+1):
        choices.update(x for fs in combinations(smooth, i) if low <= (x := prod(fs)) <= high)
    for a, b in combinations(sorted(choices), 2):
        q, rem = divmod(p, a*b)
        if rem == 0 and 1 < q <= qmax and gcd(q, a*b) == 1:
            largest = max(v for v in primes if q % v == 0)
            if largest <= 200000:
                yield q, largest


def position(name, hit=None):
    run = RUNS / name
    spec = read_json(run/'stage1/settings.json')
    s = read_json(run/'results/summary.json')
    if hit is None:
        hit = recover(s['winner']['poly'])
    n, a = s['n'], hit['c5']
    assert spec['n'] == n and spec['audit']['qmin'] == 1
    log = (run/'logs/stage1.log').read_text()
    top, lo, hi = map(int, re.search(rf'coeff {a} norm \S+ specialq 1 - (\d+) other (\d+) - (\d+)', log).groups())
    total = int(re.search(rf'^coeff {a}: .*? q roots of (\d+)', log, re.M)[1])
    possible = set(possible_q(hit['Y1'], lo, hi, top))
    if len(possible) != 1:
        print(name, 'ambiguous', sorted(possible), file=sys.stderr)
        return
    q, largest = possible.pop()
    args = f"{n} {a} {spec['audit']['qmax']} {q} {largest}"
    first, last, *check = map(int, subprocess.check_output([TOOL], input=args, text=True).split())
    assert check == [total, top, lo, hi] and 0 < first <= last <= total
    return [name, len(str(n)), a, q, largest, first, last, total, round(100*last/total, 4)]


def preview(name):
    run = RUNS / name
    result = read_json(run/'results/summary.json')
    winner = recover(result['winner']['poly'])
    limit = quality(winner)
    hits = []
    count = 0
    prev = b''
    for record in records(hits_path(run), read_json(run/'stage1/summary.json'), False):
        if record == prev:
            continue
        assert record > prev
        prev = record
        count += 1
        raw = parse(record.decode())
        if quality(raw) <= limit:
            check(raw)
            hits.append(raw)
    assert winner in hits and count == result['input_polynomials']
    print(audit(run, False)[1])
    print('Y1, Q, percent of roots, winner')
    for raw in sorted(hits, key=quality):
        print(raw['Y1'], quality(raw), position(name, raw)[-1], raw == winner)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions for validation')
    if sys.argv[1:] == ['--preview']:
        preview('as933436-360360')
        sys.exit()
    with (HERE/'last_block.tsv').open() as f:
        names = [r['run'] for r in csv.DictReader(f, delimiter='\t')]
    out = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
    out.writerow('run digits ad q largest_prime first_root last_root total_roots pct'.split())
    for name in names + ['as933436-360360']:
        row = position(name)
        if row:
            out.writerow(row)

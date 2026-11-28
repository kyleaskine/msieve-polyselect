"""Compare CPU audit scores and verify C214 rotations against the expanded resultant."""
import argparse
from decimal import Decimal, localcontext
from itertools import zip_longest
from math import floor, isclose
from pathlib import Path
from statistics import mean
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path)
parser.add_argument('--historical-tolerance', action='store_true')
parser.add_argument('cases', nargs='*')
args = parser.parse_intermixed_args()
root = args.directory
cases = args.cases or ('c214-e0',)
for case in cases:
    with (root / f'{case}.stock.tsv').open() as stock, (root / f'{case}.recovery.tsv').open() as changed:
        old, new = [], []
        n = 0
        disagreements = [0, 0]
        for original, recovery in zip_longest(stock, changed):
            a, b = original.split(), recovery.split()
            assert int(a[0]) == int(b[0]) == n
            old.append(float(a[1]))
            new.append(float(b[1]))
            disagreements[0] += int(a[3]) == 0
            disagreements[1] += int(b[3]) == 0
            assert float(a[1]) == float(a[2]) and float(b[1]) == float(b[2])
            n += 1
        assert n
        diff = [b-a for a, b in zip(old, new)]
        better, worse = sum(d < 0 for d in diff), sum(d > 0 for d in diff)
        better_5, worse_5 = sum(d < -0.005 for d in diff), sum(d > 0.005 for d in diff)
        print(f'{case}: {n} inputs, output disagreements stock/recovery {disagreements}; '
              f'full-precision exp_E: {better} improved, {worse} worsened, '
              f'{better_5}/{worse_5} by >0.005; {min(diff):+.9f} to {max(diff):+.9f} nats; mean {mean(diff):+.9f}')
        if case == 'c214-e0':
            cutoff = sorted(old)[int(n*0.01)-1]
            print(f'  sample stock best 1% cutoff {cutoff:.17g}: '
                  f'{sum(a<=cutoff<b for a,b in zip(old,new))} lost, '
                  f'{sum(b<=cutoff<a for a,b in zip(old,new))} gained')

if 'c214-e0' not in cases:
    sys.exit()

def records(file):
    p = {}
    for line in file:
        if not line.strip():
            if p:
                yield p
                p = {}
        else:
            k, v = line.split(':')
            p[k] = int(v)
    assert not p

def rationals(roots):
    values = set()
    for root in roots:
        best = 2.0
        found = 0
        for den in range(1, 101):
            value = floor(den * root + 0.5) / den
            error = abs(root - value)
            if error < best:
                values.add(value)
                best = error
                found += 1
                if found == 16:
                    break
    return values

with localcontext() as ctx, (root / 'c214-e0.poly').open() as hits, (root / 'c214-e0.recovery.tsv').open() as audit:
    ctx.prec = 100
    count, real_misses, spurious, zero_d, recovered = 0, 0, 0, 0, 0
    max_error = 0.0
    for p, line in zip_longest(records(hits), audit):
        idx, score, _, _, nstock, *observed = line.split()
        assert int(idx) == count
        count += 1
        observed = [float(r) for r in observed]
        nstock = int(nstock)
        a5, a4, a3, a2, g1, g0 = (p[k] for k in ('c5', 'c4', 'c3', 'c2', 'Y1', 'Y0'))
        a = (5*a5*g0-a4*g1)**2
        b = 8*a4**3*g0 - 30*a3*a4*a5*g0 + 50*a2*a5*a5*g0 - 2*a3*a4*a4*g1 + 10*a3*a3*a5*g1 - 10*a2*a4*a5*g1
        c = -3*a3*a3*a4*a4+8*a2*a4**3+10*a3**3*a5-30*a2*a3*a4*a5+25*a2*a2*a5*a5
        d = b*b-4*a*c
        spurious += d<0 and nstock>0
        zero_d += d==0
        assert a
        expected = observed[:nstock]
        if d >= 0:
            for s in (-1, 1) if d else (0,):
                x = (-b + s*Decimal(d).sqrt()) / (2*a)
                if abs(x) > 10**10:
                    continue
                if not args.historical_tolerance or not any(
                        abs(y-float(x)) <= 1e-6*max(1, abs(float(x))) for y in expected):
                    expected.append(float(x))
        assert len(observed) == len(expected), (idx, observed, expected)
        for got, want in zip(observed[nstock:], expected[nstock:]):
            assert isclose(got, want, rel_tol=1e-14, abs_tol=1e-14), (idx, got, want)
            max_error = max(max_error, abs(got - want) / max(1, abs(want)))
        real_misses += bool(rationals(observed) - rationals(observed[:nstock]))
        recovered += len(observed)-nstock
    print(f'C214 exact-root reference: {count} inputs; {real_misses} parents, {recovered} appended rotations; '
          f'{spurious} stock false positives retained; {zero_d} zero discriminants; max normalized error {max_error:.3g}')
    assert count == 20750 and real_misses == 141 and spurious == 157

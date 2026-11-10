#!/usr/bin/env python3
"""Write fixtures/policy/float_repr.tsv: doubles (as float.hex) and Python's repr of
each, the reference for legacy-v1's py_float_repr. Edge values, the switch points
between fixed and exponential notation, 20,000 random bit patterns and every skew in
the golden final rows. Tooling only.

  python3 -I tools/policy_goldens.py > fixtures/policy/float_repr.tsv
"""
import os
import random
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
values = [0.0, -0.0, 1.0, -1.0, 0.1, 0.2, 0.3, 1 / 3, 2 / 3, 5e-324, 2.2250738585072014e-308,
          1.7976931348623157e308, 9007199254740992.0, 9007199254740993.0, 123456789012345680.0,
          67108864.0, 60957610.914926253, 1e22, 1e23, 0.5, 2.5, 1.5e-7]
for e in range(-330, 310):
    for m in (1.0, 9.999999999999998, 5.0, 1.0000000000000002):
        try:
            values.append(float(f'{m}e{e}'))
        except OverflowError:
            pass
for k in range(-6, 19):
    values += [10.0 ** k, -(10.0 ** k), 10.0 ** k * 1.2345, 10.0 ** k - 1, 10.0 ** k + 0.5]
rng = random.Random(20261109)
while len(values) < 22000:
    x = struct.unpack('<d', struct.pack('<Q', rng.getrandbits(64)))[0]
    if x == x and abs(x) != float('inf'):
        values.append(x)
for run in ('c188', 'c194'):
    for line in open(f'{ROOT}/fixtures/numeric/{run}_final.poly'):
        if line.startswith('skew:'):
            values.append(float(line.split()[1]))
seen = set()
out = sys.stdout
out.write('# float.hex(x)\trepr(x), Python %s\n' % sys.version.split()[0])
for x in values:
    key = struct.pack('<d', x)
    if key in seen:
        continue
    seen.add(key)
    out.write(f'{x.hex()}\t{x!r}\n')

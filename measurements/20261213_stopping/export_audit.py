"""Audit the two nearly equal-sized C198 exports on the identical score scales."""
import csv
import math
from pathlib import Path
import re
import subprocess
import sys

from prefixes import RUNS, read_json
from audit import quality, check
from recover import recover, denominator


def key(poly):
    sign = 1 if poly['c5'] > 0 else -1
    return (poly['n'], poly['Y0'], poly['Y1'], *(sign*poly[f'c{i}'] for i in range(6)))


def scores(name):
    folder = RUNS / name / 'results'
    s = read_json(folder / 'summary.json')
    best = s['winner']
    assert s['settings']['qband'] == '80000000,450000000,7'
    assert s['settings']['params'] == 'job:32,33,15.5,80000000'
    assert s['settings']['lattice'] == '16,16384'
    path = folder / 'finalists.poly'
    blocks = path.read_text().strip().split('\n\n')
    tool = RUNS.parent / 'build/early-stop/skewopt'
    output = subprocess.check_output([tool], input=path.read_text(), text=True).splitlines()
    assert len(output) == len(blocks) == len(s['finalists'])
    families = {}
    tracker = {}
    for row, block, line in zip(s['finalists'], blocks, output):
        poly = row['poly']
        exp = {k:int(v) for k,v in re.findall(r'^(n|c[0-5]|Y[01]): (-?\d+)$', block, re.M)}
        assert key(exp) == key(poly)
        e = float(line.split()[1])
        tracker[key(poly)] = e
        raw = recover(poly)
        fam = families.setdefault(row['parent'], dict(raw=raw, rows=[]))
        assert raw == fam['raw']
        fam['rows'].append((row, e))
    reference = float(re.search(r' alpha \S+ e (\S+) rroots', (folder/'best.poly').read_text())[1])
    assert tracker[key(best['poly'])] == reference
    print(name, 'log10 N', math.log10(s['n']), 'inputs', s['input_polynomials'],
          'rows', len(output), 'pairs', len(tracker), 'families', len(families),
          'best tracker E', max(tracker.values()), 'winner E', reference, file=sys.stderr)
    for parent, fam in families.items():
        raw = fam['raw']
        check(raw)
        rows = fam['rows']
        top = max(rows, key=lambda x:x[0]['score'])[0]
        p = top['poly']
        yield dict(run=name, parent=parent, configurations=len(rows), ad=raw['c5'],
                   multiplier=abs(p['c5']//raw['c5']), denominator=denominator(raw),
                   Q=f'{quality(raw):.7g}', skew=f"{p['skew']:.6g}", window=top['score'],
                   job_murphy=max(r['murphy'] for r,e in rows), tracker_max=max(e for r,e in rows))


if __name__ == '__main__':
    data = [row for name in ('as933436','as19560') for row in scores(name)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), delimiter='\t', lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)

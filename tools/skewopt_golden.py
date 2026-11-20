#!/usr/bin/env python3
"""Write fixtures/numeric/skewopt.tsv: the aliquot tracker's skewopt (msieve SVN 839's
Murphy E at its best skew, the tracker's grading scale) on every polynomial of the
fixture files below, for tests/test_numeric.cpp's check of src/score/msieve_poly.cpp.

  python3 tools/skewopt_golden.py [SKEWOPT]

SKEWOPT defaults to ~/code/aliquot-tracker/vendor/skewopt/bin/skewopt, the tracker's
own build (g++ -O2, static). The tsv keeps skewopt's printed text: "Best Skew: %.5f"
and "MurphyE: %.8e".
"""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ['fixtures/numeric/c188_final.poly', 'fixtures/numeric/c194_final.poly',
         'fixtures/numeric/skewopt_extra.poly']
OUT = ROOT / 'fixtures/numeric/skewopt.tsv'


def blocks(path):
    block = {}
    for line in (ROOT / path).read_text().splitlines() + ['']:
        line = line.strip()
        if line.startswith('#'):
            continue
        if not line:
            if block:
                yield block
            block = {}
            continue
        key, _, value = line.partition(':')
        block[key.strip()] = value.strip()


def main():
    binary = Path(sys.argv[1] if len(sys.argv) > 1 else
                  Path.home() / 'code/aliquot-tracker/vendor/skewopt/bin/skewopt')
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    rows = []
    for path in FILES:
        for i, p in enumerate(blocks(path)):
            args = [p['Y0'], p['Y1']] + [p.get(f'c{k}', '0') for k in range(9)]
            out = subprocess.run([str(binary)] + args, capture_output=True, text=True, check=True).stdout
            got = dict(line.split(': ', 1) for line in out.splitlines() if ': ' in line)
            rows.append(f"{path}\t{i}\t{got['Best Skew']}\t{got['MurphyE']}")
    OUT.write_text(f'# tools/skewopt_golden.py, skewopt sha256 {digest}\n'
                   'file\tblock\tbest_skew\tmurphy_e\n' + '\n'.join(rows) + '\n')
    print(f'{OUT.relative_to(ROOT)}: {len(rows)} polynomials')


if __name__ == '__main__':
    main()

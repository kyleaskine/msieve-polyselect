"""Recheck C198 production scores and get the modeled yield per special q."""
import csv
import subprocess
import sys
from prefixes import RUNS, read_json


def score(name):
    folder = RUNS / name / 'results'
    s = read_json(folder / 'summary.json')
    assert s['settings']['qband']=='80000000,450000000,7'
    assert s['settings']['params']=='job:32,33,15.5,80000000'
    opts = ('-t 1 -K 16000 -Keval 256000 -Bf 8589934592 -Bg 4294967296 -area 85899345920000000 '
            '-lattice 16,16384 -qband 80000000,450000000,7 -nlat 256 -npts 4096 -latseed 2 -useskew')
    cmd = [RUNS.parent/'build/polyselect','score',*opts.split(),folder/'finalists.poly']
    lines = subprocess.check_output(cmd,text=True).splitlines()
    assert len(lines) == len(s['finalists'])
    for i, (r, line) in enumerate(zip(s['finalists'], lines)):
        index, model, skew, murphy, *ys = line.split()
        assert int(index)==i and len(ys)==7
        assert (float(model),float(murphy),float(skew)) == (r['score'],r['murphy'],r['poly']['skew'])
        yield [name, r['parent'], i, r['score'], *map(float,ys)]


if __name__=='__main__':
    writer=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
    writer.writerow(['run','parent','index','window'] + [f'q{round(80e6+370e6*i/6)}' for i in range(7)])
    for name in ('as933436','as19560'):
        data=list(score(name))
        group={}
        for r in data:
            group.setdefault(r[1],r)
        writer.writerows(group.values())
        print(name, 'verified',len(data),'rows. Leading parents by q:',
              [max(data,key=lambda r:r[i])[1] for i in range(4,11)], file=sys.stderr)

"""Audit the AS660 finalists and extract the best configuration of each leading family."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'20261213_stopping'))
from positions import recover, possible_q

source = Path(sys.argv[1] if len(sys.argv)>1 else 'results')
work = Path('build/as660')
out = Path('runs/as660_compare')
s = json.loads((source/'summary.json').read_text())
spec = json.loads((source/'settings.json').read_text())
assert s['n']==spec['n'] and spec['audit']['qmin']==1 and spec['audit']['qmax']==2**33
assert (s['settings']['params'], s['settings']['lattice'], s['settings']['qband']) == (
    'job:33,34,16,80000000', '16,32768', '80000000,500000000,7')
opts = ('-t 2 -K 16000 -Keval 256000 -Bf 17179869184 -Bg 8589934592 '
        '-area 171798691840000000 -lattice 16,32768 -nlat 256 -npts 4096 -latseed 2 -useskew')


def score(path, band):
    cmd = ['build/polyselect', 'score', *opts.split(), '-qband', band, path]
    return [line.split() for line in subprocess.check_output(cmd, text=True).splitlines()]


final = source/'finalists.poly'
blocks = final.read_text().strip().split('\n\n')
rows = score(final, s['settings']['qband'])
track = subprocess.check_output([work/'skewopt'], input=final.read_text(), text=True).splitlines()
assert len(rows)==len(track)==len(blocks)==len(s['finalists'])
best = {}
for i, (r, fields) in enumerate(zip(s['finalists'], rows)):
    idx, model, skew, murphy, *profile = fields
    assert int(idx)==i and len(profile)==7
    assert (float(model),float(skew),float(murphy))==(r['score'],r['poly']['skew'],r['murphy'])
    if r['parent'] not in best or r['score']>s['finalists'][best[r['parent']]]['score']:
        best[r['parent']] = i
indices = sorted(best.values(), key=lambda i:-float(rows[i][1]))
assert [s['finalists'][i]['search'] for i in indices[:2]]==['s0007','s0010']
assert max(float(t.split()[1]) for t in track)==float(track[indices[1]].split()[1])
print('configurations',len(rows))
print('parent index lattice MurphyE trackerE q80 q150 q220 q290 q360 q430 q500')
for i in indices:
    print(s['finalists'][i]['parent'],i,rows[i][1],rows[i][3],track[i].split()[1],*rows[i][4:])

print('parent ad special_q largest_prime first_root last_root total_roots pct')
for i in indices:
    r = s['finalists'][i]
    h = recover(r['poly'])
    # These four Y1 each have exactly two primes above the factor base limit.
    p = list(map(int, subprocess.check_output(['factor',str(h['Y1'])],text=True).split()[1:]))
    assert p[-3]<=200000<p[-2]
    q, largest = h['Y1']//(p[-1]*p[-2]),p[-3]
    args = f"{s['n']} {h['c5']} {2**33} {q} {largest}"
    first,last,total,top,lo,hi = map(int,subprocess.check_output([work/'position'],input=args,text=True).split())
    assert set(possible_q(h['Y1'],lo,hi,top))=={(q,largest)}
    print(r['parent'],h['c5'],q,largest,first,last,total,round(100*last/total,4))

out.mkdir(parents=True, exist_ok=True)
for i in indices[:2]:
    path = out/(s['finalists'][i]['search']+'.poly')
    body = blocks[i]+'\n'
    if path.exists():
        assert body==path.read_text()
    else:
        path.write_text(body)
pair = work/'pair.poly'
pair.write_text('\n\n'.join(blocks[i] for i in indices[:2])+'\n')
print('band s0007 s0010 change_pct')
for band in ('80000000,500000000,61','80000000,920000000,121','150000000,920000000,111'):
    a,b = (float(r[1]) for r in score(pair,band))
    print(band,a,b,round(100*(b/a-1),4))

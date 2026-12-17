"""Verify the exported families and measure their raw Q ranks. Run from repository root."""
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, 'measurements/20261212_rotation_proxy')
from audit import check, quality, parse, read_json
from recover import recover

folder = Path(sys.argv[1] if len(sys.argv)>1 else 'results')
s = read_json(folder/'summary.json')
assert s['n'] == read_json(folder/'settings.json')['n']
parents = {}
for row in [s['winner']] + s['finalists']:
    h = recover(row['poly'])
    assert parents.setdefault(row['parent'], h) == h
for h in parents.values():
    check(h)
targets = {k: quality(h) for k,h in parents.items()}
ranks = dict.fromkeys(parents, 1)
seen = set()
digest = hashlib.sha256()
counts = {}
prev = b''
with (folder/'hits.ms').open('rb') as f:
    tail = b''
    while chunk := f.read(2**21):
        digest.update(chunk)
        *blocks, tail = (tail+chunk).split(b'\n\n')
        for b in blocks:
            ad = int(b.split(b'\n',2)[1][4:])
            c = counts.setdefault(ad,[0,0,0,0])
            c[0] += 1
            if prev == b:
                continue
            if c[0] > 1:
                assert b > prev
            prev = b
            h = parse(b.decode())
            assert h['n']==s['n'] and h['c5']==ad
            q = quality(h)
            c[1] += 1
            c[2] += q <= .001
            c[3] += q <= .005
            for k,v in targets.items():
                ranks[k] += q < v
                if q == v and h == parents[k]:
                    seen.add(k)
assert not tail and seen == parents.keys()
assert sum(c[1] for c in counts.values()) == s['input_polynomials']
print('sha256',digest.hexdigest())
print('ad records unique pass_001 pass_005')
for a,c in counts.items():
    print(a,*c)
print('parent ad Q rank')
for k,v in targets.items():
    print(k,parents[k]['c5'],v,ranks[k])

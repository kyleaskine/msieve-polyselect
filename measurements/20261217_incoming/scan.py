"""Walk complete jobs unpacked by name. Write one small report per job."""
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'20261213_stopping'))
from positions import possible_q, recover
from prefixes import records, read_json
from audit import parse, quality, families, poly_key, resopt_opt_keys, check


def scan(run):
    s = read_json(run/'results/summary.json')
    meta = read_json(run/'stage1/summary.json')
    assert s['n']==meta['n'] and read_json(run/'status.json')['stage']=='complete'
    for f in (run/'checkpoints').glob('*.json'):
        for path, digest in read_json(f).get('outputs',{}).items():
            if (run/path).is_file():
                assert hashlib.sha256((run/path).read_bytes()).hexdigest()==digest, path
    best = s['winner']
    winner = recover(best['poly'])
    check(winner)
    w = quality(winner)
    ad = winner['c5']
    raw = [parse(b) for b in (run/'pipeline/top_input.ms').read_text().strip().split('\n\n')]
    idx = {k:i for i,k in enumerate(resopt_opt_keys(run/'pipeline/resopt_output.txt'))}
    seeds = {x['parent']:x['poly'] for x in read_json(run/'seeds.json') if x['content']==1}
    depth = families(read_json(run/'scores/depth.json'))
    breadth = families(read_json(run/'scores/breadth.json'))
    assert len(raw)==len(idx)==s['settings']['extract']
    parents = {p:raw[idx[poly_key(h)]] for p,h in seeds.items()}
    assert parents[best['parent']]==winner
    assert all(recover(seeds[p])==h for p,h in parents.items())
    stream = (run/'logs/stream.log').read_text()
    log = (run/'logs/stage1.log').read_text()
    units = re.findall(r'unit \d+ a_d (\d+): (\d+) records, (\d+) new',stream)
    times = {int(a):float(b) for a,b in re.findall(r'^coeff (\d+): \d+ polys in (\S+) s',log,re.M)}
    assert len(times)==len(units)==meta['units_published']
    hits = iter(records(run/'stage1/hits.ms',meta,False))
    left = {tuple(sorted(h.items())) for h in raw}
    assert len(left)==len(raw)
    rank = 1
    blocks = []
    for a,total,unique in units:
        a = int(a)
        prev = b''
        n = tight = loose = 0
        for _ in range(int(total)):
            b = next(hits)
            if b==prev:
                continue
            assert b>prev
            prev=b
            h=parse(b.decode())
            assert h['c5']==a and h['n']==s['n']
            score=quality(h)
            rank += score<w
            tight += score<=.001
            loose += score<=.005
            n+=1
            left.discard(tuple(sorted(h.items())))
        assert n==int(unique)
        blocks.append(dict(ad=a,seconds=times[a],unique=n,tight=tight,loose=loose))
    assert next(hits,None) is None and not left
    assert sum(b['unique'] for b in blocks)==s['input_polynomials']
    unit = list(times).index(ad)+1
    def counts(pool):
        vals = [quality(h) for h in pool]
        return [len(vals),sum(q<=.001 for q in vals),sum(q<=.005 for q in vals)]
    top,lo,hi=map(int,re.search(rf'coeff {ad} norm \S+ specialq 1 - (\d+) other (\d+) - (\d+)',log).groups())
    number=int(re.search(rf'^coeff {ad}: .*? q roots of (\d+)',log,re.M)[1])
    spec=read_json(run/'stage1/settings.json')['audit']
    position=None
    if lo>200000:
        candidates=set(possible_q(winner['Y1'],lo,hi,top))
    elif lo==101066 and winner['Y1']==191906366041240477:
        # C137 has p_min below the smooth bound. 353^2 and 101561 are the
        # only two eligible coprime progressions within this p range.
        assert winner['Y1']==353**2*101561*11*41*33623
        candidates={(11*41*33623,33623)}
    else:
        candidates=set()
    if len(candidates)==1 and spec['qmin']==1 and 'qmax' in spec:
        q,p=candidates.pop()
        line=f"{s['n']} {ad} {spec['qmax']} {q} {p}"
        first,last,*bounds=map(int,subprocess.check_output(['build/dec17/position'],input=line,text=True).split())
        assert bounds==[number,top,lo,hi]
        position=dict(q=q,first=first,last=last,roots=number,pct=round(100*last/number,3))
    parent=best['parent']
    adjusted=sorted(seeds,key=lambda k:(seeds[k]['exp_E']+.1*math.log2(abs(seeds[k]['c5']//parents[k]['c5'])),k))
    return dict(job=run.name,score=best['score'],tracker=float(re.search(r' e (\S+) rroots',(run/'results/best.poly').read_text())[1]),
        logN=math.log10(s['n']),unique=s['input_polynomials'],ad=ad,unit=unit,units=len(times),seconds=round(sum(times.values()),2),
        qscore=w,qrank=rank,e0=raw.index(winner)+1,seed=parent,breadth=1+sum(x>breadth[parent] for x in breadth.values()),
        e0_counts=counts(raw),seed_counts=counts(parents.values()),depth_counts=counts(parents[p] for p in depth),
        adjusted=adjusted.index(parent)+1,top50=sum(p<=50 for p in depth),adjusted50=len(set(adjusted[:50])&depth.keys()),
        position=position,sha256=meta['hits_sha256'],blocks=blocks)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    for item in sys.argv[1:]:
        data=scan(Path(item))
        (HERE/(data['job']+'.json')).write_text(json.dumps(data,indent=2)+'\n')
        print({k:v for k,v in data.items() if k not in ('blocks','sha256')},flush=True)

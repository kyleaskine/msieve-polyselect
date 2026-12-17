"""Compare the final coefficient with the earlier saved finalists, one run per N."""
import csv
import json
import re
import sys

from prefixes import RUNS, read_json
from recover import recover


def scan():
    seen = set()
    for path in sorted(RUNS.glob('*/stage1/summary.json')):
        d = path.parents[1]
        if not (d/'results/summary.json').exists() or not (d/'logs/stage1.log').exists():
            continue
        s = read_json(d/'results/summary.json')
        meta = read_json(path)
        st = s['settings']
        if (st['extract'], st['seeds'], st['depth_seeds']) != (1000,300,16):
            continue
        blocks = [(int(a), int(n), float(t)) for a, n, t in re.findall(
            r'^coeff (\d+): (\d+) polys in (\S+) s', (d/'logs/stage1.log').read_text(), re.M)]
        if len(blocks) < 2 or s['n'] in seen:
            continue
        assert s['n']==meta['n'] and sum(n for a,n,t in blocks)==meta['polynomials']
        order = [a for a,n,t in blocks]
        assert len(set(order)) == len(order) == meta['units_published']
        seen.add(s['n'])
        best = s['winner']
        win_id = recover(best['poly'])['c5']
        last, count, seconds = blocks[-1]
        scores = {}
        for r in [best]+s['finalists']:
            key = recover(r['poly'])['c5']
            assert key in order
            scores[key] = max(scores.get(key,0),r['score'])
        before = max((v for k,v in scores.items() if k != last), default=None)
        target = read_json(d/'stage1/settings.json')['num_polys']
        yield dict(run=d.name,digits=len(str(s['n'])),units=len(order),winning_unit=order.index(win_id)+1,
                   raw_before=meta['polynomials']-count, target=target,last_raw=count,
                   last_share=round(count/meta['polynomials'],5),last_hours=round(seconds/3600,4),
                   total_hours=round(sum(t for a,n,t in blocks)/3600,4),won=int(win_id==last),
                   before_saved=before,final=best['score'],
                   gain_pct=round(100*(best['score']/before-1),5) if before else None)


if __name__=='__main__':
    data = sorted(scan(), key=lambda r:r['digits'])
    writer=csv.DictWriter(sys.stdout,fieldnames=list(data[0]),delimiter='\t',lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
    print('last coefficient supplied winner', sum(r['won'] for r in data),'of',len(data),
          'versus', sum(r['last_share'] for r in data),'under uniform winner per raw hit',file=sys.stderr)

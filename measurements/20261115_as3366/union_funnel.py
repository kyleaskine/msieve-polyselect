#!/usr/bin/env python3
"""Where the hits above 2^32 went in the funnel on both corpora (README.md here).

    python3 union_funnel.py runs/as3366_c208_q2/stage1/hits.log runs/as3366_c208_union

A polynomial is "new" when its Y1 is one of stage 1's hits above 2^32 (sopt and ropt
keep Y1). Prints, at each step of the run's funnel, how many are new: the best 1000 by
effort 0 (pipeline/top_input.ms), the seeds (seeds.json, by search), breadth's families
ranked by their best breadth score, the deepened families, and the final rows by
family, with each family's a_d and best score at each phase. The a_d is the stage 1
hit's (from import/hits.poly, by Y1); c5 is the seed's, after effort-50 sopt, which can
change it (Res(f, g) = k N).
"""
import ast
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unit_hits  # noqa: E402


def y1s(text):
    return [int(l[4:]) for l in text.split('\n') if l.startswith('Y1: ')]


def main():
    log, run = sys.argv[1], sys.argv[2]
    new = set()
    for t, payload in unit_hits.frames(log):
        if t == 'H':
            new.update(y1s(payload.decode()))
    top = y1s(open(os.path.join(run, 'pipeline', 'top_input.ms')).read())
    print('best %d by effort 0: %d new (%.1f%%); the corpus is %.1f%% new by input count'
          % (len(top), sum(y in new for y in top), 100 * sum(y in new for y in top) / len(top),
             100 * len(new) / 2116267))
    seeds = json.load(open(os.path.join(run, 'seeds.json')))
    want = {int(s['poly']['Y1']) for s in seeds}
    raw_ad, c5 = {}, None
    for line in open(os.path.join(run, 'import', 'hits.poly')):
        if line.startswith('c5: '):
            c5 = int(line[4:])
        elif line.startswith('Y1: ') and int(line[4:]) in want:
            raw_ad.setdefault(int(line[4:]), c5)
    fam = {}
    for s in seeds:
        p = s['poly']
        fam[s['search']] = (int(p['Y1']) in new, raw_ad[int(p['Y1'])], int(p['c5']))
    print('seeds: %d searches, %d new' % (len(fam), sum(v[0] for v in fam.values())))
    best = {}
    for phase in ('breadth', 'depth', 'final'):
        for r in json.load(open(os.path.join(run, 'scores', phase + '.json'))):
            k = r['search']
            sc = float(r['score'])
            b = best.setdefault(k, {})
            b[phase] = max(b.get(phase, 0.0), sc)
            if phase == 'final':
                p = r['poly']
                y = int((p if isinstance(p, dict) else ast.literal_eval(p))['Y1'])
                if (y in new) != fam[k][0]:
                    raise SystemExit('%s: a final row whose Y1 differs from its seed' % k)
    order = sorted(best, key=lambda k: -best[k].get('breadth', 0.0))
    print('families by best breadth (first 25, and every new one in the first 100):')
    print('  rank search   band     a_d          c5      breadth        depth        final')
    for i, k in enumerate(order):
        isnew, ad, sc5 = fam[k]
        if i < 25 or (isnew and i < 100):
            b = best[k]
            print('  %4d %-8s %-3s %8d %11d %12.6e %12s %12s' % (
                i + 1, k, 'new' if isnew else 'old', ad, sc5, b.get('breadth', 0.0),
                '%.6e' % b['depth'] if 'depth' in b else '-', '%.6e' % b['final'] if 'final' in b else '-'))
    deep = [k for k in order if 'depth' in best[k]]
    print('deepened: %d families, %d new' % (len(deep), sum(fam[k][0] for k in deep)))
    fin = sorted((k for k in best if 'final' in best[k]), key=lambda k: -best[k]['final'])
    print('final, by family:')
    for k in fin:
        print('  %-8s %-3s a_d %8d c5 %11d breadth %.6e final %.6e (%+.1f%%)' % (
            k, 'new' if fam[k][0] else 'old', fam[k][1], fam[k][2], best[k]['breadth'], best[k]['final'],
            100 * (best[k]['final'] / best[k]['breadth'] - 1)))


if __name__ == '__main__':
    main()

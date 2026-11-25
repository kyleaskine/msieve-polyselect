# By the raw hit's sign of c3*c5: lambda in the e0 best 1,000, and the seeds' breadth window beyond
# their effort-50 exp_E, with and without log2(lambda) (README.md here).   python3 lam_sign.py RUN_DIR ...
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam import blocks, quant
from skew_ad import lam as rlam, ols
for run in sys.argv[1:]:
    pairs = list(blocks(os.path.join(run, 'pipeline', 'resopt_output.txt')))
    sign = {int(r['Y1']): int(r['c3']) * int(r['c5']) < 0 for r, o in pairs}
    L = {int(r['Y1']): abs(int(o['c5']) // int(r['c5'])) for r, o in pairs}
    out = []
    for name, sel in (('opposite', True), ('same', False)):
        v = [L[y] for y in L if sign[y] == sel]
        out.append('%s %d, median lambda %d, =1 %.1f%%' % (name, len(v), quant(v, [.5])[0], 100.0 * sum(x == 1 for x in v) / len(v)))
    print('%-18s best 1,000: %s' % (run, '; '.join(out)))
    seeds = json.load(open(os.path.join(run, 'seeds.json')))
    best = {}
    for r in json.load(open(os.path.join(run, 'scores', 'breadth.json'))):
        best[r['parent']] = max(best.get(r['parent'], 0.0), r['score'])
    pts = [(s['poly']['exp_E'], 1.0 if sign[int(s['poly']['Y1'])] else 0.0, math.log2(rlam(s['poly'])), math.log(best[s['parent']]))
           for s in seeds if s['parent'] in best and 'exp_E' in s['poly'] and int(s['poly']['Y1']) in sign]
    b, se, sd = ols([[p[0], p[1]] for p in pts], [p[3] for p in pts])
    b2, se2, _ = ols([[p[0], p[1], p[2]] for p in pts], [p[3] for p in pts])
    print('   %d seeds, %d same-sign; window beyond e50 exp_E for opposite signs: %+.2f%% (se %.2f%%); with log2 lambda: sign %+.2f%% (se %.2f%%), lambda %+.2f%% a doubling (se %.2f%%)' % (
        len(pts), sum(1 for p in pts if p[1] == 0), 100 * b[2], 100 * se[2], 100 * b2[2], 100 * se2[2], 100 * b2[3], 100 * se2[3]))

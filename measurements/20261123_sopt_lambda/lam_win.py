# Each job's winner's lambda against the lambdas of its e0 best 1,000 (the effort-50 resopt) and
# of its 300 seeds (README.md here).   python3 lam_win.py RUN_DIR [RUN_DIR ...]   (from runs/)
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam import blocks, quant
from skew_ad import lam as res_lam
def read_poly(path):
    p = {}
    for line in open(path):
        if ':' in line and not line.startswith('#'):
            k, v = line.split(':', 1)
            p[k.strip()] = v.strip()
    return p
for run in sys.argv[1:]:
    best = read_poly(os.path.join(run, 'results', 'best.poly'))
    w = res_lam(best)
    L = [abs(int(o['c5']) // int(r['c5'])) for r, o in blocks(os.path.join(run, 'pipeline', 'resopt_output.txt'))]
    Ls = [res_lam(s['poly']) for s in json.load(open(os.path.join(run, 'seeds.json')))]
    below = sum(l < w for l in L) + 0.5 * sum(l == w for l in L)
    belows = sum(l < w for l in Ls) + 0.5 * sum(l == w for l in Ls)
    print('%-22s winner lambda %3d; best 1,000: median %4d, winner at percentile %4.1f; 300 seeds: median %4d, percentile %4.1f' % (
        run, w, quant(L, [.5])[0], 100.0 * below / len(L), quant(Ls, [.5])[0], 100.0 * belows / len(Ls)))

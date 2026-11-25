# Each run directory's winner: its raw stage 1 a_d (final c5 / lambda, lambda = Res(f, g) / N),
# and the seeds' raw a_d (README.md here).   python3 raw_ad.py RUN_DIR [RUN_DIR ...]
import sys, json, collections, os
def lam(p):
    N = int(p['n']); Y0 = int(p['Y0']); Y1 = int(p['Y1'])
    c = [int(p['c%d' % i]) for i in range(6)]
    r = sum(c[i] * (-Y0) ** i * Y1 ** (5 - i) for i in range(6))
    r = abs(r)
    assert r % N == 0, 'Res not a multiple of N'
    return r // N
def read_poly(path):
    p = {}
    for line in open(path):
        if ':' in line and not line.startswith('#'):
            k, v = line.split(':', 1)
            p[k.strip()] = v.strip()
    return p
for run in sys.argv[1:]:
    best = read_poly(os.path.join(run, 'results/best.poly'))
    l = lam(best)
    c5 = int(best['c5'])
    seeds = json.load(open(os.path.join(run, 'seeds.json')))
    ads = []
    for s in seeds:
        p = s['poly']
        ads.append(int(p['c5']) // lam(p))
    base = min(abs(a) for a in ads)
    cnt = collections.Counter(abs(a) for a in ads)
    print('%s: winner c5 %d = %d x raw a_d %d; %d seeds over %d raw a_d; smallest %d' % (run, c5, l, c5 // l, len(ads), len(cnt), base))
    print('   seeds by raw a_d: ' + ', '.join('%d:%d' % (a, cnt[a]) for a in sorted(cnt)))

"""Compare two measured throughput curves at a common feasible start and raw target."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '20261120_as3366_testsieve'))
from target import curve, cumulative, at, solve_end

TARGETS = (1100, 1350, 1500)
C198_TARGETS = (500, 650, 800, 900)


def yield_gain(data, lo, hi):
    """Interpolate yields on the scoring band. Propagate window errors as in target.py."""
    cfg = data['settings']
    assert cfg['band'][0] <= lo < hi <= cfg['band'][1]
    grid = [lo + (hi-lo)*i/20000 for i in range(20001)]
    # Integrating one basis function per window gives common weights for the pair.
    weights = []
    for q in cfg['q0s']:
        basis = [dict(q0=x, y=float(x == q)) for x in cfg['q0s']]
        weights.append(cumulative(grid, curve(basis, cfg['width'], 'y'))[-1])
    totals, variance = [], 0.0
    for name in cfg['polys']:
        rows = {r['q0']: r for r in data['rows'] if r['poly'] == name}
        pairs = [(w, rows[q]) for w, q in zip(weights, cfg['q0s'])]
        totals.append(sum(w*r['rel_per_pair'] for w, r in pairs))
        variance += sum((w*r['se_rel_per_pair'])**2 for w, r in pairs) / totals[-1]**2
    ratio = totals[1]/totals[0]
    return [100*(ratio*math.exp(z*math.sqrt(variance))-1) for z in (0, -1.96, 1.96)]


def equal_timing(data):
    """Remove measured timing differences while retaining the observed yield curves."""
    times = {}
    for row in data['rows']:
        times.setdefault(row['q0'], []).append(row['ms_per_pair'])
    assert all(len(t) == 2 for t in times.values())
    return dict(data, rows=[dict(row, ms_per_pair=sum(times[row['q0']])/2) for row in data['rows']])


def table(data, max_ratio=6.5, targets=TARGETS):
    cfg = data['settings']
    lo, hi = cfg['band']
    grid = [lo+(hi-lo)*i/20000 for i in range(20001)]
    names = list(cfg['polys'])
    assert len(names)==2 and not data['busy_windows']
    curves = []
    for name in names:
        rows = [r for r in data['rows'] if r['poly']==name]
        assert sorted(r['q0'] for r in rows)==sorted(cfg['q0s']) and all(r['verified'] for r in rows)
        t = curve(rows, cfg['width'], 'ms_per_pair')
        curves.append((cumulative(grid,curve(rows,cfg['width'],'rel_per_pair')),
                       cumulative(grid,lambda q:t(q)/1000)))

    def feasible(q, target):
        return all(at(grid, count, min(q*max_ratio, hi))-at(grid,count,q)>=target
                   for count, times in curves)

    for m in targets:
        goal = m*1000000
        # Scan first, then bisect at the first crossing, allowing non-monotone rates.
        lower = lo
        for upper in grid:
            if feasible(upper,goal):
                break
            lower = upper
        else:
            yield m, None, None
            continue
        for _ in range(40):
            mid = (lower+upper)/2
            if feasible(mid,goal):
                upper = mid
            else:
                lower = mid
        costs = []
        for count, times in curves:
            end = solve_end(grid,count,upper,goal)
            assert end is not None and end <= upper*max_ratio+0.01
            costs.append((end, (at(grid,times,end)-at(grid,times,upper))/86400))
        yield m, upper, costs


def write(run, targets=None):
    data=json.loads((run/'results.json').read_text())
    a,b=data['settings']['polys']
    if targets is None:
        targets = C198_TARGETS if (a,b)==('original','fresh') else TARGETS
    lines = ['# Time to a common raw relation target', '',
             'These scenarios use the first common start where both candidates can reach the target '
             'within the sampled band and qmax/qmin ≤ 6.5. Positive hours saved favor the second candidate. '
             'Each timing is a single sample per window. The sign of a small difference may change on repetition.', '',
             f'| Target | Start q | End q ({a}) | End q ({b}) | Days ({a}) | Days ({b}) | GPU hours saved |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for m,start,values in table(data, targets=targets):
        if values is None:
            lines.append(f'| {m}M | Outside measured band | | | | | |')
        else:
            (end1,d1),(end2,d2)=values
            lines.append(f'| {m}M | {start/1e6:.3f}M | {end1/1e6:.3f}M | {end2/1e6:.3f}M '
                         f'| {d1:.4f} | {d2:.4f} | {24*(d1-d2):+.2f} |')
    if (a,b)==('five','six'):
        lines.extend(['', 'C206 coefficient six took 6.46 hours on the original RTX 5080. '
                      'The sieve projections are for the RTX 5070. Convert these costs to the same units '
                      'and include any extra optimization or testing before deciding whether to continue.'])
    elif (a,b)==('original','fresh'):
        gain, low, high = yield_gain(data, 80e6, 450e6)
        lines.extend(['', f'Over q = 80M to 450M the new polynomial changes raw yield by {gain:+.2f}% '
                      f'(95% interval {low:+.2f}% to {high:+.2f}%, clustered by special-q prime). '
                      'This interval excludes timing uncertainty. Both the search (6.76 hours) and '
                      'test sieve ran on the RTX 5070. Production filtering and duplicates could change these estimates.'])
        lines.extend(['', 'With both candidates charged the mean time per root in each window, '
                      'the projected savings from yield alone are as follows.', '',
                      '| Target | GPU hours saved |', '|---|---:|'])
        for m, _, values in table(equal_timing(data), targets=targets):
            if values is not None:
                lines.append(f'| {m}M | {24*(values[0][1]-values[1][1]):+.2f} |')
    text='\n'.join(lines)+'\n'
    (run/'comparison.md').write_text(text)
    print(text,flush=True)


if __name__=='__main__':
    write(Path(sys.argv[1]))

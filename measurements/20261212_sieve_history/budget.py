"""Project saved paired test sieves to one raw relation target or price a search."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '20261120_as3366_testsieve'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '20261115_as3366'))
from target import at, cumulative, curve, solve_end
from tracker_fit import fit, points_prefix


def tracker_context(poly):
    """Only compare an annotated degree-five polynomial with the same score scale."""
    text = poly.read_text()
    e = re.search(r'^# norm .*? e (\S+) rroots .*skewopt', text, re.M)
    if not e or not re.search('^c5:', text, re.M) or re.search(r'^c[6-9]:', text, re.M):
        return 'no degree-five skewopt annotation'
    x = math.log10(int(re.search(r'^n:\s*(\d+)', text, re.M).group(1)))
    records = points_prefix()
    local = [(u, v) for u, v in records if x-15 <= u <= x+15]
    if len(local) < 3:
        return 'insufficient local records'
    a, b, sd, n = fit(local, x-15, x+15)
    extrapolated = not min(t[0] for t in local) <= x <= max(t[0] for t in local)
    line = 10**(a+b*x)
    return (f'skewopt {float(e[1]):.5g}, fitted record {line:.5g}, '
            f'ratio {float(e[1])/line:.3f}, residual factor {10**sd:.3f} ({n} records)'
            + (' EXTRAPOLATED' if extrapolated else ''))


def project(data, target, qmin=None):
    settings = data['settings']
    lo, hi = settings['band']
    start = lo if qmin is None else qmin
    if not lo <= start < hi:
        raise ValueError('qmin outside measured band')
    if data['busy_windows']:
        raise ValueError('check GPU contention before using these timings')
    width = settings['width']
    names = list(settings['polys'])
    # Trapezoids on 20,000 subintervals plus all the interpolation knots.
    grid = sorted({start+(hi-start)*i/20000 for i in range(20001)}
                  | {q+width/2 for q in settings['q0s'] if start < q+width/2 < hi})
    for name in names:
        rows = [r for r in data['rows'] if r['poly'] == name]
        if (sorted(r['q0'] for r in rows) != sorted(settings['q0s']) or
                not all(r['verified'] and r['width'] == width and r['ms_per_pair'] > 0 for r in rows)):
            raise ValueError(f'missing or invalid windows for {name}')
        # pair_testsieve stores the per-pair yield and complete per-pair timing.
        counts = cumulative(grid, curve(rows, width, 'rel_per_pair'))
        qend = solve_end(grid, counts, start, target)
        if qend is None:
            yield name, None, None
            continue
        ms = curve(rows, width, 'ms_per_pair')
        times = cumulative(grid, lambda q: ms(q)/1000)
        yield name, qend, at(grid, times, qend)/86400


def thresholds(days, hours, probability):
    if not (math.isfinite(days) and days > 0 and math.isfinite(hours) and hours >= 0
            and 0 < probability <= 1):
        raise ValueError('need positive days, nonnegative hours and 0 < probability <= 1')
    fraction = hours/(24*days)
    return fraction*100, fraction*100/probability


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--days', type=float, help='projected sieve days on one device')
    g.add_argument('--paired', type=Path, help='paired run or archive containing results.json')
    p.add_argument('--poly', type=Path, help='annotated best.poly for context with --days')
    p.add_argument('--target', type=int, help='absolute raw relation count, required for --paired')
    p.add_argument('--qmin', type=int, help='absolute start q, defaults to the sampled band start')
    p.add_argument('--hours', type=float, default=24, help='incremental cost, in equivalent sieve GPU hours')
    p.add_argument('--probability', type=float, default=1, help='assumed chance of a usable improvement')
    args = p.parse_args()
    if args.paired:
        if args.poly:
            p.error('--paired reads the archived source polynomials directly')
        if not args.target or args.target <= 0:
            p.error('supply a positive absolute --target')
        data = json.loads((args.paired/'results.json').read_text())
        projections = project(data, args.target, args.qmin)
    else:
        if args.target is not None or args.qmin is not None:
            p.error('--target and --qmin are for --paired')
        projections = [('current', None, args.days)]
    print('candidate\tq_end\tGPU_days\tbreak_even_pct\tneeded_if_win_pct\ttracker_context')
    for name, end, days in projections:
        if days is None:
            print(f'{name}\ttarget outside band')
            continue
        avg, win = thresholds(days, args.hours, args.probability)
        poly = args.poly
        if args.paired:
            poly = next((d/'sources'/f'{name}.poly' for d in (args.paired, args.paired/'pass1')
                         if (d/'sources'/f'{name}.poly').is_file()), None)
        print(name, round(end) if end else '-', f'{days:.4f}', f'{avg:.3f}', f'{win:.3f}',
              tracker_context(poly) if poly else '-', sep='\t')


if __name__ == '__main__':
    main()

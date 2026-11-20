#!/usr/bin/env python3
"""Where each polynomial of a pair_testsieve.py run reaches a relation target with
qmax/qmin at most K, and the GPU time it takes.

  python3 target.py RUN TARGET K        e.g. RUN 1350000000 6.5

From RUN/rows.json: the yield y(q) (relations per (q, rho) pair) and the time t(q) (ms per
pair) are linear between the window midpoints and flat past the outer ones, as
pair_testsieve.py's band projection is, and pairs come at 1/ln q per unit q (one root
per prime on average). R(a, b) and T(a, b) integrate y and t over [a, b).

For each polynomial:
- the tightest band: the smallest qmin with R(qmin, K qmin) >= TARGET;
- over a grid of starts from the band's bottom, the start whose run to TARGET takes the
  least GPU time with qend / qmin <= K (the tightest band, when rel/s falls with q).
Relations are raw: duplicates between the special-q of a full run are not removed. A row
marked "extrapolated" uses q outside the sieved windows.
"""
import bisect
import json
import math
import sys
from pathlib import Path


def curve(rows, width, key):
    pts = sorted((r['q0'] + width / 2, r[key]) for r in rows)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]

    def f(q):
        if q <= xs[0]:
            return ys[0]
        if q >= xs[-1]:
            return ys[-1]
        i = bisect.bisect_right(xs, q)
        a, b = xs[i - 1], xs[i]
        return ys[i - 1] + (ys[i] - ys[i - 1]) * (q - a) / (b - a)
    return f


def cumulative(grid, f):
    """C[i] = integral of f(q) / ln q from grid[0] to grid[i] (trapezoid)."""
    c, prev = [0.0], f(grid[0]) / math.log(grid[0])
    for a, b in zip(grid, grid[1:]):
        cur = f(b) / math.log(b)
        c.append(c[-1] + (prev + cur) / 2 * (b - a))
        prev = cur
    return c


def at(grid, c, q):
    i = min(max(bisect.bisect_right(grid, q), 1), len(grid) - 1)
    a, b = grid[i - 1], grid[i]
    return c[i - 1] + (c[i] - c[i - 1]) * (q - a) / (b - a)


def solve_end(grid, c, start, target):
    """The q where the integral from start reaches target, or None past the grid."""
    want = at(grid, c, start) + target
    i = bisect.bisect_left(c, want)
    if i >= len(c):
        return None
    a, b = grid[i - 1], grid[i]
    return a + (b - a) * (want - c[i - 1]) / (c[i] - c[i - 1])


def main():
    run, target, k = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    settings = json.loads((run / 'manifest.json').read_text())['settings']
    rows = json.loads((run / 'rows.json').read_text())
    width = settings['width']
    lo = min(settings['q0s'])
    hi = max(settings['q0s']) + width
    n = 40000
    top = hi * k * 4
    grid = [lo * (top / lo) ** (i / n) for i in range(n + 1)]
    print(f'target {target:.4g} raw relations, qmax/qmin <= {k}; sieved q {lo:.4g} .. {hi:.4g}, '
          f"{len(settings['q0s'])} windows of {width}")
    print(f"settings: lim {settings['rlim']},{settings['alim']} lpb {settings['lpbr']},{settings['lpba']} "
          f"mfb {settings['mfbr']},{settings['mfba']} logI {settings['logI']} J {settings['J']} "
          f"side {'a' if settings['sq_side'] else 'r'}")
    out = {}
    for name in settings['polys']:
        mine = [r for r in rows if r['poly'] == name]
        y, t = curve(mine, width, 'rel_per_pair'), curve(mine, width, 'ms_per_pair')
        cr = cumulative(grid, y)
        ct = cumulative(grid, lambda q: t(q) / 1000)
        # tightest band: R(q, kq) - target rises with q while y falls slower than 1/q
        a, b = lo, top / k
        if at(grid, cr, b * k) - at(grid, cr, b) < target:
            print(f'{name}: no band with qmax/qmin <= {k} reaches the target below {top:.3g}')
            continue
        for _ in range(100):
            mid = (a + b) / 2
            if at(grid, cr, mid * k) - at(grid, cr, mid) >= target:
                b = mid
            else:
                a = mid
        q1 = b
        q2 = solve_end(grid, cr, q1, target)
        if q2 is None:
            print(f'{name}: the target is past {top:.3g}')
            continue
        days = (at(grid, ct, q2) - at(grid, ct, q1)) / 86400
        best = None
        for i in range(400):
            s = lo * (q1 * 1.5 / lo) ** (i / 399)
            e = solve_end(grid, cr, s, target)
            if e is None or e / s > k * (1 + 1e-9):
                continue
            d = (at(grid, ct, e) - at(grid, ct, s)) / 86400
            if best is None or d < best[2]:
                best = (s, e, d)
        out[name] = dict(qmin=q1, qmax=q2, days=days, best=best)
        flag = ' (extrapolated)' if q1 < lo or q2 > hi else ''
        print(f'{name}: tightest band {q1 / 1e6:.1f}M .. {q2 / 1e6:.1f}M (ratio {q2 / q1:.2f}), '
              f'{days:.2f} GPU days, {target / (days * 86400):.0f} rel/s{flag}')
        if best:
            s, e, d = best
            flag = ' (extrapolated)' if s < lo or e > hi else ''
            print(f'{"":{len(name)}}  least time      {s / 1e6:.1f}M .. {e / 1e6:.1f}M (ratio {e / s:.2f}), '
                  f'{d:.2f} GPU days{flag}')
        for q in (q1, (q1 * q2) ** 0.5, q2):
            print(f'{"":{len(name)}}  at {q / 1e6:7.1f}M: {y(q):6.2f} rel/pair, {t(q):6.1f} ms/pair')
    names = list(out)
    if len(names) < 2:
        return
    ref = names[0]
    for name in names[1:]:
        a, b = out[name], out[ref]
        least = (f', {a["best"][2] / b["best"][2]:.4f} (least-time starts)'
                 if a['best'] and b['best'] else '')
        print(f'{name}/{ref}: GPU days to the target {a["days"] / b["days"]:.4f} (tightest bands){least}')
        # the same start for both: the larger of the two tightest qmins, so both stay in ratio
        s = max(a['qmin'], b['qmin'])
        line = []
        for nm in (ref, name):
            mine = [r for r in rows if r['poly'] == nm]
            y, t = curve(mine, width, 'rel_per_pair'), curve(mine, width, 'ms_per_pair')
            cr = cumulative(grid, y)
            ct = cumulative(grid, lambda q: t(q) / 1000)
            e = solve_end(grid, cr, s, target)
            if e is None:
                break
            line.append((nm, e, (at(grid, ct, e) - at(grid, ct, s)) / 86400))
        if len(line) < 2:
            print(f'from a common qmin {s / 1e6:.1f}M: the target is past {top:.3g}')
            continue
        print(f'from a common qmin {s / 1e6:.1f}M: '
              + '; '.join(f'{nm} reaches it at {e / 1e6:.1f}M (ratio {e / s:.2f}) in {d:.2f} GPU days'
                          for nm, e, d in line))
        # yield ratios with 95% intervals: R is linear in the window yields, so each
        # window's weight is R of a unit yield there, and its variance is se^2 w^2
        for a_, b_, what in ((b['qmin'], b['qmax'], f"{ref}'s tightest band"),
                             (80e6, 500e6, 'the ropt job band'), (lo, hi, 'the sieved range')):
            tot = {}
            for nm in (ref, name):
                mine = sorted((r for r in rows if r['poly'] == nm), key=lambda r: r['q0'])
                c = cumulative(grid, curve(mine, width, 'rel_per_pair'))
                value, var = at(grid, c, b_) - at(grid, c, a_), 0.0
                for i, r in enumerate(mine):
                    unit = [dict(q0=x['q0'], rel_per_pair=float(j == i)) for j, x in enumerate(mine)]
                    cu = cumulative(grid, curve(unit, width, 'rel_per_pair'))
                    var += ((at(grid, cu, b_) - at(grid, cu, a_)) * r['se_rel_per_pair']) ** 2
                tot[nm] = (value, var)
            q = tot[name][0] / tot[ref][0]
            se = q * math.sqrt(tot[name][1] / tot[name][0] ** 2 + tot[ref][1] / tot[ref][0] ** 2)
            print(f'{name}/{ref} yield over {a_ / 1e6:.1f}M .. {b_ / 1e6:.1f}M ({what}): '
                  f'{q:.4f} [{q - 1.959964 * se:.4f}, {q + 1.959964 * se:.4f}]')


if __name__ == '__main__':
    main()

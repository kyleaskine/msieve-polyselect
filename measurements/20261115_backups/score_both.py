#!/usr/bin/env python3
"""Score a backup's CPU pipeline results and polyselect's finalists the same way
(README.md here).

    python3 score_both.py NAME BACKUP_DIR RUN_DIR PARAMS LATTICE QBAND [--threads T]

CPU side: every distinct polynomial in CADO ropt's output (cado_ropt_orig.txt), the best
5000 of msieve -npr's (msieve_ropt_orig.p, by msieve's e), and the C210's deep outputs
when present, are scored as polyselect ropt's final skew proposals (screen) are: MurphyE
under the job's Bf, Bg and area and the lattice window estimate over the q band, at the
best skew on the scorer's grid. The 32 best by the window estimate then go through
polyselect ropt's final validation (validate_finalists): each at that skew (declared)
and at its two skew proposals, the best MurphyE skew without the lattice under the
default bounds (standard) and under the job's (job), every distinct skew scored with
16000 angles, 256000 evaluation angles, 256 lattices of 4096 points, seed 2.
polyselect's side: every row of RUN_DIR's
results/finalists.poly (about 350: the best breadth and depth rows and every murphy row,
each with its skew proposals, so one polynomial often appears several times) through the
same final validation, at their own skew. Writes NAME_scores.tsv (both sides, best first,
with a poly column naming each distinct polynomial, skew aside, and a hit column naming
its stage 1 hit, (c5, Y1), which rotation and translation keep) here and prints the two
bests and who found the 10 best distinct polynomials and the 10 best hits.
"""
import argparse
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
BIN = os.path.join(ROOT, 'build', 'polyselect')
SCREEN = ['-K', '4000', '-Keval', '16000', '-nlat', '32', '-npts', '2048', '-latseed', '0']
PROPOSAL = ['-K', '4000', '-Keval', '16000']
FINAL = ['-K', '16000', '-Keval', '256000', '-nlat', '256', '-npts', '4096', '-latseed', '2', '-useskew']


def bounds(params):
    """src/driver/pyformats.cpp's score_bounds"""
    lpbr, lpba, logi, qmin = (float(x) for x in params.split(':', 1)[1].split(','))
    return ['-Bf', repr(2.0 ** lpba), '-Bg', repr(2.0 ** lpbr), '-area', repr(2.0 ** (2 * logi - 1) * qmin)]


def read_records(path):
    """CADO-format records separated by blank lines: (comment lines, {key: value}, key order)"""
    recs, com, kv, order = [], [], {}, []
    with open(path) as f:
        for line in f.read().split('\n') + ['']:
            if not line.strip():
                if kv:
                    recs.append((com, kv, order))
                com, kv, order = [], {}, []
            elif line.startswith('#'):
                com.append(line)
            else:
                k, v = line.split(':', 1)
                kv[k.strip()] = v.strip()
                order.append(k.strip())
    return recs


def write_records(recs, path):
    with open(path, 'w') as f:
        for com, kv, order in recs:
            for c in com:
                f.write(c + '\n')
            for k in order:
                f.write('%s: %s\n' % (k, kv[k]))
            f.write('\n')


def score(recs, args, extra, threads, job_bounds=True, lattice=True):
    with tempfile.NamedTemporaryFile('w', suffix='.poly', delete=False, dir=HERE) as t:
        path = t.name
    try:
        write_records(recs, path)
        cmd = [BIN, 'score', '-t', str(threads)] + extra + (bounds(args.params) if job_bounds else []) + \
              (['-lattice', args.lattice, '-qband', args.qband] if lattice else []) + [path]
        out = subprocess.run(['nice', '-n', '19'] + cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, check=True).stdout
    finally:
        os.unlink(path)
    rows = [l.split('\t') for l in out.split('\n') if l.strip()]
    if len(rows) != len(recs):
        raise SystemExit('scorer returned %d rows for %d polynomials' % (len(rows), len(recs)))
    # index, window estimate, skew, MurphyE (pipeline_cmd.cpp: values[0], fields[2], values[2])
    return [(float(r[1]), r[2], float(r[3])) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    for k in ('name', 'backup', 'run_dir', 'params', 'lattice', 'qband'):
        ap.add_argument(k)
    ap.add_argument('--threads', type=int, default=6)
    args = ap.parse_args()
    n = None
    with open(os.path.join(args.backup, 'msieve.dat.ms')) as f:
        for line in f:
            if line.startswith('n: '):
                n = line[3:].strip()
                break
    pr = os.path.join(args.backup, 'pipeline_results')
    sources = [(os.path.join(pr, 'cado_ropt_orig.txt'), 0), (os.path.join(pr, 'msieve_ropt_orig.p'), 5000),
               (os.path.join(pr, 'cado_deep_ropt_effort10', 'cado_deep_ropt_orig.txt'), 0),
               (os.path.join(pr, 'msieve_deep_ropt_top32', 'msieve_deep_ropt_orig.p'), 0)]
    cpu, seen = [], set()
    for path, top in sources:
        if not os.path.exists(path):
            continue
        cmd = [sys.executable, os.path.join(HERE, 'cpu_polys.py'), n, path] + (['--top', str(top)] if top else [])
        text = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True).stdout
        with tempfile.NamedTemporaryFile('w', suffix='.poly', delete=False, dir=HERE) as t:
            t.write(text)
        for r in read_records(t.name):
            key = tuple(r[1][k] for k in ('c0', 'c1', 'c2', 'c3', 'c4', 'c5', 'Y0', 'Y1'))
            if key not in seen:
                seen.add(key)
                cpu.append(r)
        os.unlink(t.name)
    screen = score(cpu, args, SCREEN, args.threads)
    best = sorted(range(len(cpu)), key=lambda i: (-screen[i][0], i))[:32]
    chosen = [cpu[i] for i in best]
    proposals = [('standard', score(chosen, args, PROPOSAL, args.threads, job_bounds=False, lattice=False)),
                 ('job', score(chosen, args, PROPOSAL, args.threads, lattice=False))]
    finals, origin = [], []   # origin: (index into cpu, configuration)
    for k, i in enumerate(best):
        com, kv, order = cpu[i]
        skews = [('declared', screen[i][1])] + [(name, sc[k][1]) for name, sc in proposals]
        done = set()
        for conf, sk in skews:
            if sk in done:
                continue
            done.add(sk)
            kv2 = dict(kv)
            kv2['skew'] = sk
            finals.append((com, kv2, order))
            origin.append((i, conf))
    cpu_final = score(finals, args, FINAL, args.threads)
    ours = read_records(os.path.join(args.run_dir, 'results', 'finalists.poly'))
    ours_final = score(ours, args, FINAL, args.threads)

    def key(kv):
        return tuple(kv[k] for k in ('c0', 'c1', 'c2', 'c3', 'c4', 'c5', 'Y0', 'Y1'))

    ids, sides = {}, {}   # polynomial -> its number (first seen, best first) and its sides
    hids, hsides = {}, {}  # the same for stage 1 hits
    rows = []
    for (com, kv, _), (w, sk, m), (i, conf) in zip(finals, cpu_final, origin):
        src = com[0][len('# src '):] if com and com[0].startswith('# src ') else '?'
        rows.append((w, m, sk, 'cpu', '%s %s' % (src, conf), screen[i][0], key(kv), (kv['c5'], kv['Y1'])))
    for k, ((com, kv, _), (w, sk, m)) in enumerate(zip(ours, ours_final)):
        rows.append((w, m, sk, 'polyselect', 'finalists.poly %d' % k, float('nan'), key(kv), (kv['c5'], kv['Y1'])))
    rows.sort(key=lambda r: -r[0])
    for r in rows:
        ids.setdefault(r[6], 'p%d' % (len(ids) + 1))
        sides.setdefault(r[6], set()).add(r[3])
        hids.setdefault(r[7], 'h%d' % (len(hids) + 1))
        hsides.setdefault(r[7], set()).add(r[3])
    out = os.path.join(HERE, '%s_scores.tsv' % args.name)
    with open(out, 'w') as f:
        f.write('rank\tside\tsource\tpoly\thit\twindow\tmurphyE\tskew\tscreen_window\n')
        for k, r in enumerate(rows):
            f.write('%d\t%s\t%s\t%s\t%s\t%.6e\t%.6e\t%s\t%s\n' % (
                k + 1, r[3], r[4], ids[r[6]], hids[r[7]], r[0], r[1], r[2],
                '' if math.isnan(r[5]) else '%.6e' % r[5]))
    bc = max(r for r in rows if r[3] == 'cpu')
    bp = max(r for r in rows if r[3] == 'polyselect')
    def who(order, sd):
        """of the 10 best (by their best row): found by both, polyselect only, CPU only"""
        top = list(order)[:10]
        return (sum(1 for p in top if len(sd[p]) == 2), sum(1 for p in top if sd[p] == {'polyselect'}),
                sum(1 for p in top if sd[p] == {'cpu'}))

    n_ours = len({r[6] for r in rows if r[3] == 'polyselect'})
    h_ours = len({r[7] for r in rows if r[3] == 'polyselect'})
    print('%s: %d CPU candidates screened, 32 validated (%d rows); polyselect %d rows, %d polynomials, %d hits; '
          'polyselect best window %.6e (MurphyE %.4e), CPU best %.6e (MurphyE %.4e, %s): %+.3f%%; '
          'the 10 best polynomials: %d both, %d polyselect only, %d CPU only; the 10 best hits: '
          '%d both, %d polyselect only, %d CPU only' % (
              (args.name, len(cpu), len(finals), len(ours), n_ours, h_ours, bp[0], bp[1], bc[0], bc[1], bc[4],
               100 * (bp[0] / bc[0] - 1)) + who(ids, sides) + who(hids, hsides)))


if __name__ == '__main__':
    main()

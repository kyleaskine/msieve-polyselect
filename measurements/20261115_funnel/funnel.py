#!/usr/bin/env python3
"""Where each real job's winner came from in the stage 2/3 funnel (README.md here).

    python3 funnel.py RUN_DIR [RUN_DIR ...]

Reads a finished `polyselect ropt` run directory (the six in runs/backups, from
measurements/20261115_backups/) and prints, per job:
  a_d       distinct leading coefficients among the deduplicated hits
  e0 rank   the winner's raw polynomial's rank by effort-0 exp_E (1 = best), through
            its seed: seeds are the best 300 of pipeline/resopt_output.txt by effort-50
            exp_E, and that file keeps pipeline/top_input.ms's order, the best 1000 by
            effort 0
  seed      the winner's seed rank (1..300, by effort-50 exp_E)
  b-rank    the winner's family's rank among families by best breadth score
  depth     the winner's family: best final score over best breadth score - 1
  full      the share of breadth (depth) searches whose size model kept the whole
            budget (3.00) under the cell cap
  deep>=1%  how many of the deepened families' best depth score beat their best
            breadth score by 1% or more, and the largest gain
  16/17     the best breadth score of the first family not deepened against the last
            one deepened (the 17th and 16th by default; --depth-seeds sets the count).
            The deepened families are depth.json's, not this script's ordering
  >500      seeds whose raw polynomial was effort-0 rank 501..1000
Then, per job, the breadth leader against the winner: the winner's score over the best
breadth score, and the breadth leader's family's best final score over the winner's
(what picking by breadth alone would have given).
"""
import glob
import json
import os
import re
import sys

KEYS = ('c0', 'c1', 'c2', 'c3', 'c4', 'c5', 'Y0', 'Y1')


def hits_path(run):
    """the run's deduplicated hits, or, once that copy is deleted (runs/backups keeps no
    import/hits.poly), the backup's msieve.dat.deduped.ms beside the import's input,
    which measurements/20261115_backups/ found identical record by record"""
    p = os.path.join(run, 'import', 'hits.poly')
    if os.path.exists(p):
        return p
    src = json.load(open(os.path.join(run, 'import', 'source.json')))['source']
    return os.path.join(os.path.dirname(src), 'msieve.dat.deduped.ms')


def resopt_opt_keys(path):
    """the optimized polynomial of each pair, in file order, as a coefficient tuple"""
    out, cur, on = [], {}, False
    with open(path) as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('### Size-optimized polynomial'):
                cur, on = {}, True
                continue
            if line.startswith('### Input raw polynomial'):
                on = False
                continue
            if on:
                m = re.match(r'^([A-Za-z]\w*): (\S+)$', line)
                if m:
                    cur[m.group(1)] = m.group(2)
                    if all(k in cur for k in KEYS) and 'skew' in cur:
                        out.append(tuple(cur[k] for k in KEYS))
                        on = False
    return out


def poly_key(p):
    return tuple(str(p[k]) for k in KEYS)


def full_budget(logs):
    lines = [l for f in logs for l in open(f) if l.startswith('# size model')]
    return sum(1 for l in lines if 'within 3.00' in l), len(lines)


def families(rows):
    """parent -> best score"""
    best = {}
    for r in rows:
        best[r['parent']] = max(best.get(r['parent'], 0.0), r['score'])
    return best


def main():
    leaders = []
    print('job   a_d  e0rank seed b-rank  depth  full(breadth) full(depth) deep>=1%      16/17    >500')
    for run in sys.argv[1:]:
        name = os.path.basename(run.rstrip('/'))
        ad = set()
        with open(hits_path(run)) as f:
            for line in f:
                if line.startswith('c5: '):
                    ad.add(line[4:].strip())
        order = resopt_opt_keys(os.path.join(run, 'pipeline', 'resopt_output.txt'))
        index = {k: i for i, k in reversed(list(enumerate(order)))}
        seeds = json.load(open(os.path.join(run, 'seeds.json')))
        e0_of = {}   # seed rank -> effort-0 rank of its raw polynomial
        for s in seeds:
            if s['content'] == 1:
                e0_of[s['parent']] = index[poly_key(s['poly'])] + 1
        breadth = json.load(open(os.path.join(run, 'scores', 'breadth.json')))
        depth = json.load(open(os.path.join(run, 'scores', 'depth.json')))
        final = json.load(open(os.path.join(run, 'scores', 'final.json')))
        bf, df = families(breadth), families(depth)
        border = sorted(bf, key=lambda p: -bf[p])
        win = final[0]
        wp = win['parent']
        gains = sorted(((df[p] / bf[p] - 1), p) for p in df)
        fb = full_budget(glob.glob(os.path.join(run, 'logs', 'breadth', '*.log')))
        fd = full_budget(glob.glob(os.path.join(run, 'logs', 'depth', '*.log')))
        # the deepened families are depth.json's, whatever order the pipeline broke ties
        # in: the last of them in breadth order against the first family not deepened
        last = max((border.index(p) for p in df if p in bf), default=None)
        nxt = next((p for p in border if p not in df), None)
        gap = bf[nxt] / bf[border[last]] - 1 if last is not None and nxt is not None else float('nan')
        over = sum(1 for r in e0_of.values() if r > 500)
        print('%-5s %3d  %6d %4d %6d %+6.1f%%  %3d/%3d %3.0f%%  %2d/%2d %3.0f%%  %2d, %+5.1f%%  %+6.2f%%  %3d' % (
            name, len(ad), e0_of[wp], wp, border.index(wp) + 1, 100 * (win['score'] / bf[wp] - 1),
            fb[0], fb[1], 100.0 * fb[0] / fb[1], fd[0], fd[1], 100.0 * fd[0] / fd[1],
            sum(1 for g, _ in gains if g >= 0.01), 100 * gains[-1][0], 100 * gap, over))
        lead = border[0]
        lead_final = max(r['score'] for r in final if r['parent'] == lead)
        leaders.append('%-5s winner family %d, %+.1f%% over the best breadth score (family %d); '
                       'family %d\'s best final %+.2f%% against the winner' % (
                           name, wp, 100 * (win['score'] / bf[lead] - 1), lead, lead,
                           100 * (lead_final / win['score'] - 1)))
    print()
    for l in leaders:
        print(l)


if __name__ == '__main__':
    main()

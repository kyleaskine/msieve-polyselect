#!/usr/bin/env python3
"""Phase wall times of the M4 runs, from their checkpoint records, against the reference.

  python3 phases.py

Each *_checkpoints.tsv lists a run's checkpoint records (path, mtime, the step's own
"seconds"). Import steps report their own seconds. A ropt phase's wall time runs from the
record of the step before it to its last record, so it includes the phase's waiting and
commits. The reference figures come from fixtures/large/<run>/checkpoints (each step's
seconds) and, for breadth, depth and murphy (two batch processes at once), from the
phase walls in measurements/20261111_ropt_gpu/README.md.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEPS = ['raw', 'sopt_e0', 'index_e0', 'resopt', 'breadth', 'score_breadth', 'depth', 'score_depth',
         'murphy', 'final']
PHASE_WALL = {'c188': dict(breadth=668, depth=902, murphy=104),
              'c194': dict(breadth=666, depth=1002, murphy=99)}


def ours(tsv):
    mtime, secs = {}, {}
    for line in (HERE / tsv).read_text().splitlines():
        path, t, s = line.split('\t')
        name = path[len('checkpoints/'):-len('.json')]
        mtime[name], secs[name] = int(t), float(s)

    def last(prefix):
        return max(t for n, t in mtime.items() if n.startswith(prefix + '/'))

    r = {k: secs[k] for k in ('raw', 'sopt_e0', 'index_e0')}
    r['resopt'] = mtime['resopt'] - mtime['select_inputs']
    r['breadth'] = last('breadth') - mtime['seeds']
    r['score_breadth'] = mtime['score_breadth'] - last('breadth')
    r['depth'] = last('depth') - mtime['score_breadth']
    r['score_depth'] = mtime['score_depth'] - last('depth')
    r['murphy'] = last('murphy') - mtime['score_depth']
    r['final'] = mtime['score_final'] - last('murphy')
    r['import'] = r['raw'] + r['sopt_e0'] + r['index_e0']
    r['ropt'] = mtime['export'] - mtime['pipeline_settings']
    return r


def reference(run):
    c = ROOT / 'fixtures/large' / run / 'checkpoints'

    def s(name):
        return json.loads((c / (name + '.json')).read_text())['seconds']

    r = {k: s(k) for k in ('raw', 'sopt_e0', 'index_e0', 'resopt', 'score_breadth', 'score_depth')}
    r.update(PHASE_WALL[run])
    r['final'] = s('score_final') + s('score_final_job_proposals') + s('score_final_standard_proposals')
    wall = json.loads((ROOT / 'fixtures/large' / run / 'pipeline_wall.json').read_text())
    r['total'] = wall['finished'] - wall['started']
    return r


def main():
    cols = [('c188 ref', reference('c188')), ('c188 dev', ours('c188_dev_checkpoints.tsv')),
            ('c188 gate', ours('c188_checkpoints.tsv')), ('c188 review', ours('c188_review_checkpoints.tsv')),
            ('c194 ref', reference('c194')), ('c194 gate', ours('c194_checkpoints.tsv')),
            ('c194 review', ours('c194_review_checkpoints.tsv'))]
    for _, r in cols:
        r.setdefault('total', r.get('import', 0) + r.get('ropt', 0))
    print('| step | ' + ' | '.join(name for name, _ in cols) + ' |')
    print('|---|' + '---:|' * len(cols))
    for step in STEPS + ['total']:
        print(f'| {step} | ' + ' | '.join(f'{r[step]:.0f}' for _, r in cols) + ' |')


if __name__ == '__main__':
    main()

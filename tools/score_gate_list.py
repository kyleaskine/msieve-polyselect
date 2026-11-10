#!/usr/bin/env python3
"""Write fixtures/gates/scores.tsv: for each golden run's score step, the arguments
cado_murphy ran with (from the step's checkpoint signature, without the binary and the
input path). tests/gate_scores.sh replays them with polyselect score. Tooling only.

  python3 -I tools/score_gate_list.py > fixtures/gates/scores.tsv
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print('# run\tstep\targuments (cado_murphy, from checkpoints/score_<step>.json)')
for run in ('c188', 'c194'):
    for path in sorted(glob.glob(f'{ROOT}/fixtures/large/{run}/checkpoints/score_*.json')):
        argv = json.load(open(path))['signature']['parameters']['argv']
        step = os.path.basename(path)[len('score_'):-len('.json')]
        assert os.path.basename(argv[-1]) == f'{step}.poly', path
        print(f'{run}\t{step}\t' + ' '.join(argv[1:-1]))

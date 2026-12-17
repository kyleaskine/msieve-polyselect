"""Matched CUDA test sieve of the five- and six-coefficient C206 winners."""
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPLAYS = ROOT / 'runs/rotation_replay'
RUN = ROOT / 'runs/c206_prefix_sieve'
sys.path.insert(0, str(HERE.parent / '20261212_sieve_history'))
from record import paired
import cost
sys.path.insert(0, str(Path.home() / 'msieve-s/stage23_bench/tools'))
import pair_testsieve as tool


def settings(first5, first6):
    return tool.settings_from(SimpleNamespace(
        poly=[f'five={first5}', f'six={first6}'], lim='200000000,300000000',
        lpb='33,34', mfb='64,96', logI=16, J=32768, side='a',
        band='80000000,920000000', points=13, width=10000, params=None,
        siever=Path.home() / 'code/cuda-sieve/bench', gpu_idle=10, gpu_wait=1800))


# The outer supervisor monitors LA and STOP. Also apply the full host gate
# immediately before each external command, including each new q window.
native_command = tool.command


def gated(run, tag, argv, resume, outputs=()):
    wrapper = ['sh', '-c', 'sh "$1" || exit 75; test ! -e "$2" || exit 75; shift 2; exec "$@"',
               'gate', ROOT/'tests/gpu_free.sh', REPLAYS/'STOP']
    for attempt in range(3):
        try:
            return native_command(run, tag, wrapper+list(argv), resume, outputs)
        except RuntimeError:
            record = run / (tag+'.command.json')
            if not record.exists() or json.loads(record.read_text())['returncode'] != 75:
                raise
            # The most recent utilization sample can still include the prior
            # window. Rerun the entire gate before returning to minute polling.
            if attempt == 2 or (REPLAYS/'STOP').exists():
                raise SystemExit(75)
            time.sleep(2)


def summarize(run):
    result = json.loads((run/'results.json').read_text())
    assert not result['busy_windows'] and all(row['verified'] for row in result['rows'])
    assert len(result['rows']) == 2*result['settings']['points']
    paired(run)
    cost.write(run)
    # The C208 production target is a scenario here. Preserve all windows for
    # re-projection to a different production target without additional GPU work.
    target = HERE.parent / '20261120_as3366_testsieve/target.py'
    for millions in (1100, 1350, 1500):
        projection = subprocess.check_output([sys.executable, '-B', target, run,
                                              str(millions*1000000), '6.5'], text=True)
        (run / f'target-{millions}M.txt').write_text(projection)
        print(projection, flush=True)


def main():
    a, b = (REPLAYS / f'c206-first{i}/results/best.poly' for i in (5, 6))
    assert b.read_bytes() == (ROOT/'runs/c206_export/results/best.poly').read_bytes()
    cfg = settings(a, b)
    if not (RUN/'manifest.json').exists():
        tool.prepare(RUN, cfg)
    frozen = tool.check_frozen(RUN)
    if frozen != cfg or list(frozen['polys']) != ['five', 'six']:
        raise ValueError('C206 sieve settings changed')
    for name, path in cfg['polys'].items():
        assert Path(path).read_bytes() == (RUN / f'sources/{name}.poly').read_bytes()
    tool.command = gated
    if not (RUN/'results.json').exists():
        tool.sieve(RUN, frozen, resume=True)
    summarize(RUN)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions for validation')
    main()

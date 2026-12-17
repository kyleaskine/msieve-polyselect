"""Compare AS933436's original winner to the 360360 search on the same q windows."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from prefixes import RUNS
from queue_replays import guarded, main
from sieve import cost, gated, paired, tool

RUN = RUNS / 'as933436_sieve'


def compare():
    original = RUNS / 'as933436/results/best.poly'
    fresh = RUNS / 'as933436-360360/results/best.poly'
    cfg = tool.settings_from(SimpleNamespace(
        poly=[f'original={original}', f'fresh={fresh}'], lim='200000000,300000000',
        lpb='32,33', mfb='62,95', logI=16, J=16384, side='a',
        band='80000000,635000000', points=10, width=5000, params=None,
        siever=Path.home() / 'code/cuda-sieve/bench', gpu_idle=10, gpu_wait=1800))
    if not (RUN/'manifest.json').exists():
        tool.prepare(RUN, cfg)
    frozen = tool.check_frozen(RUN)
    assert frozen == cfg and list(frozen['polys']) == ['original', 'fresh']
    for name, path in cfg['polys'].items():
        assert Path(path).read_bytes() == (RUN/f'sources/{name}.poly').read_bytes()
    tool.command = gated
    if not (RUN/'results.json').exists():
        tool.sieve(RUN, frozen, resume=True)
    data = json.loads((RUN/'results.json').read_text())
    assert data['settings'] == frozen and not data['busy_windows']
    assert len(data['rows']) == 2 * cfg['points'] and all(r['verified'] for r in data['rows'])
    paired(RUN)
    cost.write(RUN)


def finish(sha):
    guarded('C198 matched test sieve', [sys.executable, '-B', str(Path(__file__).resolve()), 'compare'], sha)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions for validation')
    if sys.argv[1:] == ['compare']:
        compare()
    else:
        main({}, finish)

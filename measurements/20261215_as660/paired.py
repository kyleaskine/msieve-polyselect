"""Matched AS660 test of exported s0007 and s0010."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '20261213_stopping'))
from prefixes import RUNS
from queue_replays import guarded, main
from sieve import cost, gated, paired, tool

RUN = RUNS / 'as660_sieve'


def compare():
    original = RUNS / 'as660_compare/s0007.poly'
    fresh = RUNS / 'as660_compare/s0010.poly'
    cfg = tool.settings_from(SimpleNamespace(
        poly=[f's0007={original}', f's0010={fresh}'], lim='200000000,300000000',
        lpb='33,34', mfb='64,96', logI=16, J=32768, side='a',
        band='80000000,920000000', points=7, width=2500, params=None,
        siever=Path.home() / 'code/cuda-sieve/bench', gpu_idle=10, gpu_wait=1800))
    if not (RUN/'manifest.json').exists():
        tool.prepare(RUN, cfg)
    frozen = tool.check_frozen(RUN)
    assert frozen == cfg and list(frozen['polys']) == ['s0007', 's0010']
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
    guarded('C209 matched test sieve', [sys.executable, '-B', str(Path(__file__).resolve()), 'compare'], sha)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions for validation')
    if sys.argv[1:] == ['compare']:
        compare()
    else:
        main({}, finish)

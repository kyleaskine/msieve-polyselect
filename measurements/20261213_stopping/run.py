"""Run the stopping experiments in the existing single-GPU queue."""
from pathlib import Path
import sys

from prefixes import PLAN, OUT
from queue_replays import guarded, main, log
from audit import read_json


def finish(sha):
    comparison = read_json(OUT / 'c206-first5.comparison.json')
    if comparison['same_poly_and_skew']:
        log('C206 polynomials identical, no sieve needed')
        return
    guarded('C206 matched test sieve', [sys.executable, str(Path(__file__).with_name('sieve.py').resolve())], sha)


if __name__ == '__main__':
    main(PLAN, finish)

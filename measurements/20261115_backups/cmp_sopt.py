#!/usr/bin/env python3
"""Compare two sopt outputs pair by pair (README.md here).

    python3 cmp_sopt.py [--skip-raw-stats] MINE THEIRS

Each file is a sequence of sopt pairs in CADO's format: "### Input raw polynomial (i) ###"
and its commented lines, then "### Size-optimized polynomial (i) ###" and its lines.
CADO's own output, made in chunks, has a header per chunk and numbers each chunk from 0;
polyselect's numbers the whole input. So only the pairs' lines count, without their
numbers: everything else (headers, blank lines, trailing statistics) is ignored. Prints
the pair counts, how many pairs differ, and the first few differences.
--skip-raw-stats drops the input block's "# # side 1 ..." line, the raw polynomial's
statistics: CADO's sopt prints it, polyselect import (like s23_sopt in msieve-s's
driver) leaves it out.
"""
import re
import sys

HEAD = re.compile(r'^### (Input raw|Size-optimized) polynomial \(\d+\) ###$')


def pairs(path, skip_raw_stats):
    """yield (input block, optimized block) as tuples of lines"""
    cur = None   # 'in' or 'opt'
    blk_in, blk_opt = [], []
    with open(path, 'r', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')
            m = HEAD.match(line)
            if m:
                if m.group(1) == 'Input raw':
                    if cur == 'opt':
                        yield tuple(blk_in), tuple(blk_opt)
                    blk_in, blk_opt, cur = [], [], 'in'
                else:
                    cur = 'opt'
                continue
            if not line:
                if cur == 'opt':
                    yield tuple(blk_in), tuple(blk_opt)
                    blk_in, blk_opt, cur = [], [], None
                continue
            if cur == 'in':
                if not (skip_raw_stats and line.startswith('# # ')):
                    blk_in.append(line)
            elif cur == 'opt':
                # the optimized block ends at its last polynomial line or comment; a
                # chunk's trailing statistics start with '#' too, but follow a blank line
                blk_opt.append(line)
    if cur == 'opt':
        yield tuple(blk_in), tuple(blk_opt)


def main():
    args = sys.argv[1:]
    skip = '--skip-raw-stats' in args
    args = [x for x in args if x != '--skip-raw-stats']
    mine, theirs = args
    a, b = pairs(mine, skip), pairs(theirs, skip)
    n = diff_in = diff_opt = 0
    shown = 0
    first_in = None
    while True:
        x = next(a, None)
        y = next(b, None)
        if x is None or y is None:
            rest_a = (0 if x is None else 1) + sum(1 for _ in a)
            rest_b = (0 if y is None else 1) + sum(1 for _ in b)
            break
        n += 1
        if x[0] != y[0]:
            diff_in += 1
            if first_in is None:
                first_in = n - 1
                for la, lb in zip(x[0] + ('',), y[0] + ('',)):
                    if la != lb:
                        print('input %d differs:\n  mine:   %s\n  theirs: %s' % (n - 1, la[:160], lb[:160]))
                        break
        if x[1] != y[1]:
            diff_opt += 1
            if shown < 5:
                shown += 1
                print('pair %d differs:' % (n - 1))
                for la, lb in zip(x[1], y[1]):
                    if la != lb:
                        print('  mine:   %s\n  theirs: %s' % (la[:160], lb[:160]))
                        break
    print('pairs compared %d; inputs differing %d; optimized differing %d; '
          'left over: mine %d, theirs %d' % (n, diff_in, diff_opt, rest_a, rest_b))
    sys.exit(0 if diff_in == 0 and diff_opt == 0 and rest_a == 0 and rest_b == 0 else 1)


if __name__ == '__main__':
    main()

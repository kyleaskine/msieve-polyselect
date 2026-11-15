#!/usr/bin/env python3
"""The CPU pipeline's root-optimized polynomials, as CADO-format records (README.md here).

    python3 cpu_polys.py N FILE [--top K] > out.poly

FILE is one of full_optimization_pipeline.sh's outputs in a backup's pipeline_results:
CADO polyselect_ropt's (blocks after "### root-optimized polynomial i ###", with n:) or
msieve -npr's .p (each record after a "# norm ... e E ..." comment, without n:). Writes
each polynomial as n, skew, c0..c5, Y0, Y1, then a blank line, with a "# src" comment
naming the file, the record's index and its own score (CADO's MurphyE or msieve's e),
best first, each polynomial once (the first of its copies; the skew isn't compared).
--top K keeps the K best by that score (msieve's 139k records are far too many to
rescore).
"""
import argparse
import re

KEYS = ('n', 'skew', 'c0', 'c1', 'c2', 'c3', 'c4', 'c5', 'Y0', 'Y1')


def cado_records(path):
    rec, score, on = {}, None, False
    with open(path) as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('### root-optimized polynomial'):
                rec, score, on = {}, None, True
                continue
            if not on:
                continue
            m = re.match(r'^([A-Za-z]\w*): (\S+)$', line)
            if m:
                rec[m.group(1)] = m.group(2)
                continue
            m = re.search(r'MurphyE\([^)]*\)=(\S+)', line)
            if m:
                score = float(m.group(1))
                yield rec, score
                on = False


def msieve_records(path, n):
    rec, score = None, None
    with open(path) as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('# norm'):
                if rec:
                    yield rec, score
                m = re.search(r' e (\S+)', line)
                if not m:
                    raise SystemExit('%s: no e in %r' % (path, line))
                score = float(m.group(1))
                rec = {'n': n}
                continue
            m = re.match(r'^([A-Za-z]\w*): (\S+)$', line)
            if m and rec is not None:
                rec[m.group(1)] = m.group(2)
    if rec:
        yield rec, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('n')
    ap.add_argument('file')
    ap.add_argument('--top', type=int, default=0)
    a = ap.parse_args()
    if a.file.endswith('.p'):
        recs = list(msieve_records(a.file, a.n))
    else:
        recs = list(cado_records(a.file))
    order = sorted(range(len(recs)), key=lambda i: (-recs[i][1], i))
    seen, kept = set(), []
    for i in order:
        key = tuple(recs[i][0].get(k) for k in KEYS if k not in ('n', 'skew'))
        if key in seen:
            continue
        seen.add(key)
        kept.append(i)
        if a.top and len(kept) == a.top:
            break
    for i in kept:
        rec, score = recs[i]
        if rec.get('n', a.n) != a.n:
            raise SystemExit('%s: record %d is for another n' % (a.file, i))
        rec['n'] = a.n
        missing = [k for k in KEYS if k not in rec]
        if missing:
            raise SystemExit('%s: record %d lacks %s' % (a.file, i, missing))
        print('# src %s %d %.6g' % (a.file.rsplit('/', 1)[-1], i, score))
        for k in KEYS:
            print('%s: %s' % (k, rec[k]))
        print()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Every committed unit of a stage 1 run's hits.log, as stage 1's own hits.ms (README.md here).

    python3 union_ms.py HITS_LOG N [A_D ...] >> out.ms

An interrupted `polyselect stage1` exits without exporting stage1/hits.ms, so this
writes what its export would: for each unit with both its H frame (the records) and
its D frame (the commit), in unit order, each record as "n: N", the record, and an
empty line. A unit with an H frame but no matching D frame was never committed, and is
left out. With A_D arguments, only those coefficients' units are written, and each must
have been committed (exit 1 otherwise). The frames are unit_hits.py's, with each frame's
CRC checked. Prints one line per unit to stderr.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unit_hits  # noqa: E402


def main():
    path, n, want = sys.argv[1], sys.argv[2], set(sys.argv[3:])
    heads, done = {}, set()
    for t, payload in unit_hits.frames(path):
        head, rest = payload.split(b'\n', 1) if t == 'H' else (payload, b'')
        f = head.decode().split()
        key = (int(f[1]), f[2], int(f[3]))
        if t == 'H':
            heads[key] = rest
        elif t == 'D':
            done.add(key)
    if want:
        missing = want - {ad for (_, ad, _) in done}
        if missing:
            raise SystemExit('a_d %s: no committed unit' % ' '.join(sorted(missing, key=int)))
        heads = {k: v for k, v in heads.items() if k[1] in want}
    out = sys.stdout
    total = 0
    for key in sorted(heads):
        idx, ad, count = key
        if key not in done:
            print('unit %d (a_d %s): not committed, left out' % (idx, ad), file=sys.stderr)
            continue
        recs = [r.strip('\n') for r in heads[key].decode().split('\n\n') if r.strip()]
        if len(recs) != count:
            raise SystemExit('unit %d (a_d %s): %d records, its frame says %d' % (idx, ad, len(recs), count))
        for r in recs:
            out.write('n: %s\n%s\n\n' % (n, r))
        total += count
        print('unit %d (a_d %s): %d hits' % (idx, ad, count), file=sys.stderr)
    print('%d hits from %d units' % (total, len([k for k in heads if k in done])), file=sys.stderr)


if __name__ == '__main__':
    main()

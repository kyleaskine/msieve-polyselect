#!/usr/bin/env python3
"""Canonical form of a stage 1 hit set (the M5 gate's reference implementation).

  python3 -I tools/stage1_canonical.py HITS.ms [OUT]

msieve -np1 -nps writes one record per hit: n:, c5: .. c0:, Y1:, Y0: lines, then a
blank line. The canonical form is: split on blank lines, strip each record's
surrounding newlines, drop empty records, sort the records bytewise, and write each
followed by one newline. Duplicates are kept (stage 1 emits them), so this is a
multiset. Its md5 is the fingerprint POLYSELECT_OPTIMIZATION_NOTES.md (msieve-s) used
in May 2026. Prints the record count, distinct count, md5 and sha256; writes the
canonical text to OUT if given (gzip-compressed if OUT ends in .gz).

The port's hits.log comparison must produce the same bytes.
"""

import gzip
import hashlib
import sys


def canonical(data: bytes) -> bytes:
    records = sorted(r.strip(b'\n') for r in data.split(b'\n\n') if r.strip(b'\n'))
    return b''.join(r + b'\n' for r in records)


def describe(text: bytes) -> dict:
    records = _records(text)
    return {'records': len(records), 'unique_records': len(set(records)),
            'md5': hashlib.md5(text).hexdigest(), 'sha256': hashlib.sha256(text).hexdigest()}


def _records(text: bytes):
    """The records of a canonical text (each starts with an n: line)."""
    out, cur = [], []
    for line in text.split(b'\n')[:-1]:
        if line.startswith(b'n: ') and cur:
            out.append(b'\n'.join(cur))
            cur = []
        cur.append(line)
    if cur:
        out.append(b'\n'.join(cur))
    return out


def read(path: str) -> bytes:
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rb') as f:
        return f.read()


def main():
    text = canonical(read(sys.argv[1]))
    if len(sys.argv) > 2:
        out = sys.argv[2]
        if out.endswith('.gz'):
            with gzip.GzipFile(out, 'wb', compresslevel=9, mtime=0) as f:
                f.write(text)
        else:
            with open(out, 'wb') as f:
                f.write(text)
    d = describe(text)
    print(f"records {d['records']} unique {d['unique_records']} md5 {d['md5']} sha256 {d['sha256']}")


if __name__ == '__main__':
    main()

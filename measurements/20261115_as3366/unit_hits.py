#!/usr/bin/env python3
"""A finished stage 1 unit's polynomials from a run's stage1/hits.log (README.md here).

    python3 unit_hits.py HITS_LOG A_D > out.poly

Reads driver/framelog.h's frames ("S1LG", type, payload length LE32, payload, CRC-32 of
type, length and payload) and prints the payload of the H frame for leading coefficient
A_D, without its first line: the unit's records, each followed by an empty line, the
format polyselect sopt reads. Read only; checks each frame's CRC.
"""
import struct
import sys
import zlib


def frames(path):
    data = open(path, 'rb').read()
    i = 0
    while i + 9 <= len(data):
        if data[i:i + 4] != b'S1LG':
            raise SystemExit('bad magic at %d' % i)
        t = data[i + 4:i + 5]
        (n,) = struct.unpack('<I', data[i + 5:i + 9])
        payload = data[i + 9:i + 9 + n]
        (crc,) = struct.unpack('<I', data[i + 9 + n:i + 13 + n])
        if zlib.crc32(t + data[i + 5:i + 9] + payload) & 0xffffffff != crc:
            raise SystemExit('bad CRC at %d' % i)
        yield t.decode(), payload
        i += 13 + n


def main():
    path, ad = sys.argv[1], sys.argv[2]
    for t, payload in frames(path):
        if t != 'H':
            continue
        head, rest = payload.split(b'\n', 1)
        f = head.split()
        if f[2].decode() == ad:
            sys.stdout.buffer.write(rest)
            return
    raise SystemExit('no H frame for a_d %s' % ad)


if __name__ == '__main__':
    main()

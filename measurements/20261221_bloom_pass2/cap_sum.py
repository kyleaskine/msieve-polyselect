#!/usr/bin/env python3
"""Filter-phase device ms against entries a slice, for a cap_sweep.sh trace directory.

Separate from nsys_sum.py, which keys arms by name; here the arm is the cap, and the
record size is needed to turn a cap into the P and the slice size it produced.

  python3 -I cap_sum.py build/nsys_cap 3160247
"""
from collections import defaultdict
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys

KERNEL = "replay_bloom_select"


def is_filter(name):
    if name.startswith("k_trans"):
        return False
    return not name.startswith(
        ("emit_collisions", "replay_emit_grouped", "replay_verify_buckets"))


def trace_ms(rep):
    db = rep.with_suffix(".sqlite")
    if not db.exists():
        subprocess.run(["nsys", "export", "--type", "sqlite", "-o", str(db), str(rep)],
                       check=True, capture_output=True)
    with sqlite3.connect(db) as con:
        names = dict(con.execute("select id, value from StringIds"))
        coop = filt = 0
        for start, end, name in con.execute(
                "select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
            short = names[name]
            if not is_filter(short):
                continue
            filt += end - start
            if KERNEL in short:
                coop += end - start
        for start, end in con.execute(
                "select start, end from CUPTI_ACTIVITY_KIND_MEMSET"):
            # select_full clears with cudaMemsetAsync, once a record; the Bloom clears inside
            # its own kernel. Counting kernels only charged one arm for its clears.
            filt += end - start
    return filt / 1e6, coop / 1e6


def slice_bits(record_entries, cap):
    """bloom_slice_bits, in Python: double P until a slice fits."""
    bits = 0
    while (record_entries >> bits) > cap and bits < 8:
        bits += 1
    return bits


def main(directory, record_entries):
    by_cap = defaultdict(list)
    for rep in sorted(Path(directory).glob("*.nsys-rep")):
        cap, _, _ = rep.stem.rpartition("-")
        by_cap[int(cap.removeprefix("cap"))].append(trace_ms(rep))
    print(f"{'cap':>9} {'P':>3} {'slice':>9} {'filter_med':>11} {'coop_med':>9} "
          f"{'tail':>6} {'vs P=1':>7} {'reps':>5}")
    rows = []
    for cap in sorted(by_cap, reverse=True):
        bits = slice_bits(record_entries, cap)
        f = statistics.median(x[0] for x in by_cap[cap])
        c = statistics.median(x[1] for x in by_cap[cap])
        rows.append((cap, 1 << bits, record_entries >> bits, f, c, len(by_cap[cap])))
    base = rows[0][3]
    for cap, p, sl, f, c, n in rows:
        print(f"{cap:9d} {p:3d} {sl:9d} {f:11.2f} {c:9.2f} {f - c:6.2f} "
              f"{f / base:7.3f} {n:5d}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))

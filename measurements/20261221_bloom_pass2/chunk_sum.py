#!/usr/bin/env python3
"""Filter-phase device ms against records a table fill, for a chunk_sweep.sh directory.

  python3 -I chunk_sum.py build/nsys_chunk [records_a_batch] [batches]

Given the last three it also prints the clear saved and the implied marginal cost of a
pass-1 survivor, which is the one fitted constant in the README's chunking model.
"""
from collections import defaultdict
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import sys

KERNEL = "replay_bloom_select"
# bloom_clear issues uint4 stores, so the traces this reads are clearing at 1340 GB/s, not
# the 1172 of the 32-bit path. Using 14.314 here overstated the clear budget by 14.3% and
# understated the back-solved survivor cost by the same.
CLEAR_US = 12.521          # 16 MiB, uint4 stores, clear_bench.cu


def trace(rep):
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
            if short.startswith("k_trans") or short.startswith(
                    ("emit_collisions", "replay_emit_grouped", "replay_verify_buckets")):
                continue
            filt += end - start
            if KERNEL in short:
                coop += end - start
        for start, end in con.execute(
                "select start, end from CUPTI_ACTIVITY_KIND_MEMSET"):
            # select_full clears with cudaMemsetAsync, once a record; the Bloom clears inside
            # its own kernel. Counting kernels only charged one arm for its clears.
            filt += end - start
    p1 = 0
    log = rep.with_suffix(".log")
    if log.exists():
        m = re.search(r"bloom_pass1_survivors=(\d+)", log.read_text())
        if m:
            p1 = int(m.group(1))
    return filt / 1e6, coop / 1e6, p1


def main(directory, recs=None, batches=None):
    by = defaultdict(list)
    for rep in sorted(Path(directory).glob("*.nsys-rep")):
        tag, _, _ = rep.stem.rpartition("-")
        by[int(tag.removeprefix("cap"))].append(trace(rep))
    head = f"{'R':>3} {'filter_med':>11} {'min':>9} {'max':>9} {'coop':>9} {'pass1':>10} {'vs R=1':>7}"
    if recs:
        head += f" {'clear saved':>12} {'implied c2':>11}"
    print(head)
    rows = [(R, statistics.median(x[0] for x in by[R]),
             min(x[0] for x in by[R]), max(x[0] for x in by[R]),
             statistics.median(x[1] for x in by[R]),
             statistics.median(x[2] for x in by[R])) for R in sorted(by)]
    base_ms, base_p1 = rows[0][1], rows[0][5]
    clear_ms = batches * recs * CLEAR_US / 1000 if recs else None
    for R, f, lo, hi, c, p1 in rows:
        line = (f"{R:3d} {f:11.2f} {lo:9.2f} {hi:9.2f} {c:9.2f} {p1/1e6:9.1f}M "
                f"{base_ms/f:7.3f}")
        if recs:
            saved = clear_ms * (1 - 1.0 / R)
            # measured net = saved - c2*(extra survivors)  =>  c2 = (saved - net) / extra
            net = base_ms - f
            extra = p1 - base_p1
            c2 = (saved - net) / extra * 1e9 if extra else 0.0
            line += f" {saved:12.1f} {c2:10.0f}ps"
        print(line)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], *(int(x) for x in a[1:]))

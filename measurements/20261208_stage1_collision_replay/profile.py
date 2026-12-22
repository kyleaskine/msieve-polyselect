#!/usr/bin/env python3
"""Summarize one-lane Nsight traces by collision-engine phase."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sqlite3
from subprocess import run


def phase(name):
    if name.startswith("k_trans"):
        return "transform"
    if any(key in name for key in ("scatter", "replay_count", "DeviceReduce")):
        return "partition"
    if name.startswith("replay_select_record"):
        return "select records"
    # The cooperative Bloom does clear, mark, select and pass 2 inside one launch, so its
    # time cannot be split by phase here; it is the whole of record selection for that engine.
    if name.startswith("replay_bloom_select"):
        return "select records"
    if name.startswith("replay_verify_buckets"):
        return "verify+emit"
    if name.startswith(("emit_collisions", "replay_emit_grouped")):
        return "emit"
    return "filter+sort"


def report(path):
    with sqlite3.connect(path) as db:
        names = dict(db.execute("select id, value from StringIds"))
        kernels = [(start, end, names[name]) for start, end, name in db.execute(
            "select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL")]
        start = min(a for a, _, name in kernels if name.startswith("k_trans"))
        totals = defaultdict(lambda: [0, 0, 0])

        def account(category, begin, end, slot=0):
            if begin >= start:
                totals[category][slot] += end - begin
                totals[category][1] += 1

        for a, b, name in kernels:
            account(phase(name), a, b)
        for a, b in db.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMSET"):
            account("clear", a, b)
        for a, b in db.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMCPY"):
            account("copy", a, b)
        for a, b, name in db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME"):
            if names[name].startswith(("cudaLaunchKernel", "cudaLaunchCooperativeKernel")):
                account("launch API", a, b, slot=2)

    for category, (device_ns, events, host_ns) in sorted(totals.items()):
        print(path.stem, category, f"{device_ns / 1e6:.4f}", events, f"{host_ns / 1e6:.4f}", sep="\t")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print("trace\tphase\tdevice_ms\tevents\thost_launch_ms")
    for trace in sorted(args.directory.glob("*.nsys-rep")):
        db = trace.with_suffix(".sqlite")
        if not db.exists():
            run(["nsys", "export", "--type", "sqlite", "-o", str(db), str(trace)],
                check=True, capture_output=True)
        report(db)


if __name__ == "__main__":
    main()

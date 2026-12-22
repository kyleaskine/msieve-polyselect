#!/usr/bin/env python3
"""Sum device time for replay_bloom_select across nsys traces, by arm.

Device start/end comes from CUPTI, so it is the kernel's own time on the GPU: host
contention, launch gaps and blocking-sync spin cannot leak into it. That matters here
because engine_ms spans host waits and doubled between identical rounds when the box
was loaded.
"""
from collections import defaultdict
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys

KERNEL = "replay_bloom_select"


def is_filter(name):
    """The part that differs between engines: everything but the transform and the emit.

    packed and count-full spread the same job over several kernels, so comparing them to
    the Bloom's single cooperative launch needs the whole phase, not one kernel name.
    """
    if name.startswith("k_trans"):
        return False
    if name.startswith(("emit_collisions", "replay_emit_grouped", "replay_verify_buckets")):
        return False
    return True


def trace_ms(rep):
    db = rep.with_suffix(".sqlite")
    if not db.exists():
        subprocess.run(["nsys", "export", "--type", "sqlite", "-o", str(db), str(rep)],
                       check=True, capture_output=True)
    with sqlite3.connect(db) as con:
        names = dict(con.execute("select id, value from StringIds"))
        total, count, filt, allk = 0, 0, 0, 0
        for start, end, name in con.execute(
                "select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
            short = names[name]
            allk += end - start
            if is_filter(short):
                filt += end - start
            if KERNEL in short:
                total += end - start
                count += 1
        for start, end in con.execute(
                "select start, end from CUPTI_ACTIVITY_KIND_MEMSET"):
            # select_full clears with cudaMemsetAsync, once a record; the Bloom clears inside
            # its own kernel. Counting kernels only charged one arm for its clears.
            filt += end - start
            allk += end - start
    return total / 1e6, count, filt / 1e6, allk / 1e6


def main(directory):
    by_arm = defaultdict(list)
    for rep in sorted(Path(directory).glob("*.nsys-rep")):
        arm, _, rnd = rep.stem.rpartition("-")
        ms, launches, filt, allk = trace_ms(rep)
        by_arm[arm].append((int(rnd), filt, launches, ms, allk))
    print("device ms, nsys/CUPTI. filter = every kernel but the transform and the emit,")
    print("which is the whole of what the engines do differently.")
    print(f"{'arm':10} {'reps':>4} {'filter_med':>11} {'min':>9} {'max':>9} "
          f"{'coop_med':>9} {'all_med':>9}")
    med = {}
    for arm in sorted(by_arm):
        reps = sorted(by_arm[arm])
        f = [x[1] for x in reps]
        med[arm] = statistics.median(f)
        print(f"{arm:10} {len(f):4d} {med[arm]:11.2f} {min(f):9.2f} {max(f):9.2f} "
              f"{statistics.median([x[3] for x in reps]):9.2f} "
              f"{statistics.median([x[4] for x in reps]):9.2f}")
    print()
    # Paired per round, which is what the rotation was built for.
    for a, b, label in (("survP2", "gathP2", "surv_h vs gather at P=2"),
                        ("survP1", "gathP1", "surv_h vs gather at P=1"),
                        ("survP2", "survP1", "P=2 vs P=1, both surv_h"),
                        ("gathP2", "gathP1", "P=2 vs P=1, both gather"),
                        ("survP1", "packed", "surv_h P=1 vs packed (the shipped config)"),
                        ("survP1", "countfull", "surv_h P=1 vs count-full"),
                        ("survP2", "packed", "surv_h P=2 vs packed"),
                        ("survP2", "countfull", "surv_h P=2 vs count-full"),
                        ("gathP2", "packed", "gather P=2 vs packed"),
                        ("survP1s28", "survP1", "seen 2^28 vs 2^27 at P=1"),
                        ("survP2s28", "survP2", "seen 2^28 vs 2^27 at P=2"),
                        ("survP1s28", "survP2", "best candidate vs the old default P")):
        if a not in by_arm or b not in by_arm:
            continue
        pa = {x[0]: x[1] for x in by_arm[a]}
        pb = {x[0]: x[1] for x in by_arm[b]}
        rounds = sorted(set(pa) & set(pb))
        if not rounds:
            continue
        ratios = [pb[r] / pa[r] for r in rounds]
        wins = sum(x > 1 for x in ratios)
        print(f"{label}: median {statistics.median(ratios):.4f}x "
              f"({a} faster in {wins}/{len(ratios)}) "
              f"[{' '.join(f'{x:.3f}' for x in ratios)}]")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build/nsys_pass2")

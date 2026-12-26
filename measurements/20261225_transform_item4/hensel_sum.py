#!/usr/bin/env python3
"""Transform device time by arm, from the Hensel A/B traces.

Paired by round and window, because the arms alternate who goes first; the statistic is
the median of per-round paired ratios, which is what survives a load spike that moves
both arms (measurements/20261222_filter_port/ had two such rounds in six).
"""
from collections import defaultdict
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import sys

# every transform instance: the change touches both the r64 and the short-q paths
KERNEL = "k_trans"


def kernel_ms(rep):
    db = rep.with_suffix(".sqlite")
    if not db.exists():
        subprocess.run(["nsys", "export", "--type", "sqlite", "-o", str(db), str(rep)],
                       check=True, capture_output=True)
    with sqlite3.connect(db) as con:
        names = dict(con.execute("select id, value from StringIds"))
        sel, tot, launches = 0, 0, 0
        for start, end, nid in con.execute(
                "select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
            tot += end - start
            if KERNEL in names[nid]:
                sel += end - start
                launches += 1
    return sel / 1e6, tot / 1e6, launches


def main(directory):
    runs = {}
    for rep in sorted(Path(directory).glob("*.nsys-rep")):
        m = re.fullmatch(r"(c\d+)-(\w+)-r(\d+)", rep.stem)
        if not m:
            continue
        w, k, r = m.group(1), m.group(2), int(m.group(3))
        runs[(w, k, r)] = kernel_ms(rep)

    windows = sorted({w for w, _, _ in runs})
    arms = sorted({k for _, k, _ in runs})
    base = "hensel0" if "hensel0" in arms else arms[0]
    print(f"Transform device ms ({KERNEL}*, nsys/CUPTI), each arm against {base}.")
    print("hensel0 is modinv64 + a Montgomery conversion; hensel1 is modinv_pp_mont.")
    print("Ratio > 1 means the arm is faster than the baseline.\n")
    for w in windows:
        rounds = sorted({r for ww, _, r in runs if ww == w})
        print(f"  {w}")
        print(f"    {'arm':6} {'round':>5} {'trans ms':>9} {'base ms':>9} {'trans x':>7} "
              f"{'all ms':>9} {'all x':>7}")
        for arm in arms:
            if arm == base:
                continue
            sel_r, all_r = [], []
            for r in rounds:
                a, b = runs.get((w, base, r)), runs.get((w, arm, r))
                if not a or not b:
                    continue
                sel_r.append(a[0] / b[0])
                all_r.append(a[1] / b[1])
                print(f"    {arm:6} {r:5d} {b[0]:9.1f} {a[0]:9.1f} {a[0] / b[0]:7.4f} "
                      f"{b[1]:9.1f} {a[1] / b[1]:7.4f}")
            if sel_r:
                print(f"    {arm:6} {'med':>5} {'':9} {'':9} "
                      f"{statistics.median(sel_r):7.4f} {'':9} "
                      f"{statistics.median(all_r):7.4f}   <- {len(sel_r)} paired rounds")
        # the baseline's own spread, as a read on the noise floor
        bs = [runs[(w, base, r)][0] for r in rounds if (w, base, r) in runs]
        if len(bs) > 1:
            print(f"    {base:6} spread {min(bs):9.1f} to {max(bs):9.1f} ms "
                  f"({100 * (max(bs) / min(bs) - 1):.2f}% across rounds)")
        print()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build/hensel_ab")

#!/usr/bin/env python3
"""Device time by kernel category from an nsys trace, for the transform's share.

Device start/end comes from CUPTI, so it is time on the GPU: host contention, launch
gaps and blocking-sync spin cannot leak in, which is why this and not engine_ms or wall.

MEMSET is counted with KERNEL. Leaving it out understated a phase by 60.3 ms once
already (measurements/20261221_bloom_pass2/, the count-full arm), because clearing is
real device work that some phases do with cudaMemsetAsync and others inside a kernel.
"""
from collections import defaultdict
from pathlib import Path
import sqlite3
import subprocess
import sys


def category(name):
    """Which phase a kernel belongs to. Unknown names are reported, never bucketed."""
    if name.startswith("k_trans"):
        return "transform"
    if "k_filter_select" in name:
        return "selection"
    if name.startswith(("scatter_roots", "filter_per_bucket", "select_")):
        return "selection"
    if "RadixSort" in name or "radix_sort" in name or "DeviceRadixSort" in name:
        return "sort"
    if name.startswith("emit_collisions"):
        return "emit"
    return None


def trace(rep):
    db = rep.with_suffix(".sqlite")
    if not db.exists():
        subprocess.run(["nsys", "export", "--type", "sqlite", "-o", str(db), str(rep)],
                       check=True, capture_output=True)
    per_kernel = defaultdict(lambda: [0, 0])   # name -> [ns, launches]
    with sqlite3.connect(db) as con:
        names = dict(con.execute("select id, value from StringIds"))
        for start, end, nid in con.execute(
                "select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
            e = per_kernel[names[nid]]
            e[0] += end - start
            e[1] += 1
        memset = [0, 0]
        for start, end in con.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMSET"):
            memset[0] += end - start
            memset[1] += 1
    return per_kernel, memset


def main(paths):
    for rep in paths:
        rep = Path(rep)
        per_kernel, memset = trace(rep)
        by_cat = defaultdict(lambda: [0, 0])
        unknown = []
        for name, (ns, n) in per_kernel.items():
            cat = category(name)
            if cat is None:
                unknown.append((ns, n, name))
                cat = "UNCLASSIFIED"
            by_cat[cat][0] += ns
            by_cat[cat][1] += n
        # the memsets belong to whichever phase issues them; stage 1's are the engine's
        # counter and table clears, so they are charged to selection and named separately
        by_cat["selection"][0] += memset[0]
        by_cat["selection"][1] += memset[1]
        total = sum(v[0] for v in by_cat.values())
        print(f"\n=== {rep.stem} ===")
        print(f"{'phase':14} {'device ms':>10} {'share':>7} {'launches':>10}")
        for cat in sorted(by_cat, key=lambda c: -by_cat[c][0]):
            ns, n = by_cat[cat]
            print(f"{cat:14} {ns / 1e6:10.1f} {100 * ns / total:6.1f}% {n:10d}")
        print(f"{'total':14} {total / 1e6:10.1f} {100.0:6.1f}% "
              f"{sum(v[1] for v in by_cat.values()):10d}")
        print(f"  (of which memset: {memset[0] / 1e6:.1f} ms in {memset[1]} calls)")
        if unknown:
            print("  UNCLASSIFIED kernels, largest first:")
            for ns, n, name in sorted(unknown, reverse=True):
                print(f"    {ns / 1e6:9.1f} ms {n:8d}  {name}")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(Path("build/nsys_share").glob("*.nsys-rep")))

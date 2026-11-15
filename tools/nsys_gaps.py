#!/usr/bin/env python3
"""GPU idle time in an nsys profile (STANDALONE_PLAN.md, M7): the union of every kernel,
memcpy and memset on the device, the gaps between them, and the gaps grouped by the
operation before and after each one. Analysis only; nothing on the build path uses it.

    nsys export --type sqlite -o prof.sqlite prof.nsys-rep   (or nsys stats, which writes it)
    python3 tools/nsys_gaps.py prof.sqlite [--top 20] [--from-kernel k_trans]

The window runs from the first kernel whose name starts with --from-kernel (default
k_trans, stage 1's first per-batch kernel) to the end of the last operation, so the
context setup and the begin-coefficient copies are left out.
"""
import argparse
import sqlite3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--from-kernel", default="k_trans")
    a = ap.parse_args()
    db = sqlite3.connect(a.db)
    names = dict(db.execute("select id, value from StringIds"))
    ev = []
    for s, e, n in db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
        ev.append((s, e, names[n]))
    kinds = {1: "HtoD", 2: "DtoH", 8: "DtoD"}
    for s, e, k in db.execute("select start, end, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY"):
        ev.append((s, e, "memcpy " + kinds.get(k, str(k))))
    for s, e in db.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMSET"):
        ev.append((s, e, "memset"))
    ev.sort()
    starts = [x[0] for x in ev if x[2].startswith(a.from_kernel)]
    if not starts:
        raise SystemExit("no kernel named %s*" % a.from_kernel)
    ev = [x for x in ev if x[0] >= starts[0]]
    first, last = ev[0][0], max(x[1] for x in ev)

    kernel_ns = {}
    for s, e, n in ev:
        kernel_ns[n] = kernel_ns.get(n, 0) + (e - s)
    gaps, total_gap = {}, 0
    prev, end = ev[0], ev[0][1]
    for x in ev[1:]:
        if x[0] > end:
            g = x[0] - end
            total_gap += g
            key = (prev[2], x[2])
            t = gaps.setdefault(key, [0, 0])
            t[0] += g
            t[1] += 1
        if x[1] > end:
            end, prev = x[1], x
    span = last - first
    print("window %.3f s: device busy %.3f s, idle %.3f s (%.1f%%), %d gaps" %
          (span / 1e9, (span - total_gap) / 1e9, total_gap / 1e9, 100.0 * total_gap / span,
           sum(v[1] for v in gaps.values())))
    print("\ndevice time by operation (overlaps counted twice):")
    for n, t in sorted(kernel_ns.items(), key=lambda kv: -kv[1])[:a.top]:
        print("  %9.1f ms  %5.1f%%  %s" % (t / 1e6, 100.0 * t / span, n[:70]))
    print("\nidle gaps by (operation before -> operation after):")
    for k, v in sorted(gaps.items(), key=lambda kv: -kv[1][0])[:a.top]:
        print("  %9.1f ms  %6d x %7.1f us  %s -> %s" % (v[0] / 1e6, v[1], v[0] / v[1] / 1e3, k[0][:40], k[1][:40]))


if __name__ == "__main__":
    main()

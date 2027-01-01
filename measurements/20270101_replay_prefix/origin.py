#!/usr/bin/env python3
"""Phase A: which stage-1 unit did each seed -- and the winner -- come from?

The chain is seeds.json -> pipeline/top_input.ms -> stream/e0.log. Y1 is the key: sopt's
and ropt's rotation is by multiples of (Y1*x - Y0), and translation is x -> x + t, so
neither touches Y1, while both change Y0 and the c_i (measured: 300 of 300 seed Y1 values
appear in top_input.ms, and a seed's c5 matches its unit's a_d only 32 times in 321).

e0.log is driver/framelog.h frames, but each unit opens with a text header
"E <idx> <a_d> <count> <first> recovered", so a sequential scan that tracks the last header
attributes every following entry to that unit without decoding frames. Only Y1 lines are
kept, and only those in the wanted set.

Output per run: the winner's origin unit, and the unit histogram of all its seeds.
"""
import json, mmap, os, re, sys

# Not anchored to a line start: the headers sit inside framelog.h frames ("S1LG" | type |
# len | payload | CRC32), so the bytes before one are frame header, not a newline. Scanning
# by position with mmap also lets the E headers and the Y1 lines be read in one ordered
# pass, which is what makes the attribution correct -- an entry belongs to the last header
# before it.
E_HDR = re.compile(rb"E (\d+) (-?\d+) (\d+) (\d+) recovered")
Y1 = re.compile(rb"Y1: *(-?\d+)")


def units_of(run):
    """(unit_idx, a_d, count, first) for each published unit, from the E headers."""
    out = []
    with open(os.path.join(run, "stream", "e0.log"), "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for m in E_HDR.finditer(mm):
                out.append(tuple(int(x) for x in m.groups()))
    return out


def origins(run, wanted):
    """map |Y1| -> unit index, for the Y1 values in `wanted`."""
    found = {}
    with open(os.path.join(run, "stream", "e0.log"), "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            bounds = [(m.start(), int(m.group(1))) for m in E_HDR.finditer(mm)]
            starts = [b[0] for b in bounds]
            import bisect
            for m in Y1.finditer(mm):
                v = abs(int(m.group(1)))
                if v in wanted and v not in found:
                    i = bisect.bisect_right(starts, m.start()) - 1
                    found[v] = bounds[i][1] if i >= 0 else None
    return found


def main(runs):
    for run in runs:
        name = os.path.basename(run.rstrip("/"))
        try:
            seeds = json.load(open(os.path.join(run, "seeds.json")))
            report = open(os.path.join(run, "results", "report.txt")).read()
        except Exception as e:
            print("%-34s skipped (%s)" % (name, e))
            continue
        us = units_of(run)
        if not us:
            print("%-34s skipped (no E headers)" % name)
            continue
        total = us[-1][3] + us[-1][2]
        m = re.search(r"^Winner:\s+\S+\s+(\S+)", report, re.M)
        win_id = m.group(1) if m else None
        by_id = {s["search"]: abs(s["poly"]["Y1"]) for s in seeds}
        wanted = set(by_id.values())
        got = origins(run, wanted)
        hist = {}
        for sid, y in by_id.items():
            u = got.get(y)
            hist[u] = hist.get(u, 0) + 1
        wu = got.get(by_id.get(win_id)) if win_id else None
        cum = dict((u[0], u[3] + u[2]) for u in us)
        frac = (cum.get(wu, 0) / total) if wu is not None and total else None
        print("%-34s units %2d  e0 %9d  winner %-8s unit %-4s %s"
              % (name, len(us), total, win_id or "?", wu if wu is not None else "?",
                 ("hits through it: %6.1f%%" % (100 * frac)) if frac is not None else ""))
        print("     seed origins by unit: %s"
              % " ".join("%s:%d" % (k, hist[k]) for k in sorted(hist, key=lambda x: (x is None, x))))
        sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv[1:])

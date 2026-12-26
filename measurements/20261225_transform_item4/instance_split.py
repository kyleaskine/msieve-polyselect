#!/usr/bin/env python3
"""Transform device time split by template instance, for one round of the device A/B.

The aggregate hides the whole result: the same k_trans_pp64_short gains 1.79x on C217 and
1.06x on C172, and the reason is only visible per instance. CUPTI's shortName collapses
template arguments, so this reads demangledName.
"""
import re
import sqlite3
import sys
from pathlib import Path


def split(rep):
    con = sqlite3.connect(rep)
    names = dict(con.execute("select id, value from StringIds"))
    agg = {}
    for start, end, nid in con.execute(
            "select start, end, demangledName from CUPTI_ACTIVITY_KIND_KERNEL"):
        n = names[nid]
        if "k_trans" not in n:
            continue
        m = re.search(r'k_trans_pp64_(r64|short)<([^>]*)>', n)
        key = f"{m.group(1)}<{m.group(2)}>" if m else n[:60]
        a = agg.setdefault(key, [0, 0])
        a[0] += end - start
        a[1] += 1
    con.close()
    return agg


def main(directory, round_="r1"):
    d = Path(directory)
    for w in ("c217", "c172"):
        a0, a1 = d / f"{w}-hensel0-{round_}.sqlite", d / f"{w}-hensel1-{round_}.sqlite"
        if not a0.exists() or not a1.exists():
            continue
        s0, s1 = split(a0), split(a1)
        print(f"=== {w} {round_} ===")
        for k in sorted(s0, key=lambda k: -s0[k][0]):
            ms0, c = s0[k][0] / 1e6, s0[k][1]
            ms1 = s1.get(k, [0, 0])[0] / 1e6
            r = ms0 / ms1 if ms1 else float("nan")
            print(f"   {ms0:9.1f} -> {ms1:9.1f} ms  x{r:6.3f}  {c:6d} launches  {k}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build/hensel_ab",
         sys.argv[2] if len(sys.argv) > 2 else "r1")

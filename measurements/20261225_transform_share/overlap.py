#!/usr/bin/env python3
"""How much of each phase is hidden behind another, for a multi-lane trace.

With one lane the sum of kernel durations is the GPU's busy time. With two it is not:
the cooperative filter holds the whole grid, so one lane's filter cannot overlap the
other's, but the other lane's transform can overlap it. That makes the one-lane device
share an upper bound on what speeding the transform up is worth in wall time, which is
the number transform item 4 has to be judged on.

Reports, per phase: the sum of durations, the union of its intervals (what it would cost
alone), and how much of that union runs concurrently with another phase.
"""
from pathlib import Path
import sqlite3
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from share import category  # noqa: E402  the same classifier, so the phases agree


def union_ns(intervals):
    """Total length covered by a set of [start, end) intervals."""
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def main(rep):
    rep = Path(rep)
    db = rep.with_suffix(".sqlite")
    if not db.exists():
        subprocess.run(["nsys", "export", "--type", "sqlite", "-o", str(db), str(rep)],
                       check=True, capture_output=True)
    by_phase = {}
    with sqlite3.connect(db) as con:
        names = dict(con.execute("select id, value from StringIds"))
        for start, end, nid in con.execute(
                "select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
            cat = category(names[nid]) or "UNCLASSIFIED"
            by_phase.setdefault(cat, []).append((start, end))

    all_iv = [iv for ivs in by_phase.values() for iv in ivs]
    busy = union_ns(all_iv)
    print(f"\n=== {rep.stem} ===")
    print(f"GPU busy (union of every kernel): {busy / 1e9:.2f} s")
    print(f"{'phase':14} {'sum ms':>10} {'union ms':>10} {'alone ms':>10} {'hidden':>8}")
    for cat in sorted(by_phase, key=lambda c: -sum(e - s for s, e in by_phase[c])):
        ivs = by_phase[cat]
        tot = sum(e - s for s, e in ivs)
        uni = union_ns(ivs)
        others = union_ns([iv for c, o in by_phase.items() if c != cat for iv in o])
        # time this phase covers that nothing else covers: union(all) - union(others)
        alone = busy - others
        hidden = 100 * (1 - alone / uni) if uni else 0
        print(f"{cat:14} {tot / 1e6:10.1f} {uni / 1e6:10.1f} {alone / 1e6:10.1f} {hidden:7.1f}%")
    print("  union: what the phase would cost if it were the only thing running.")
    print("  alone: GPU time no other phase covers -- removing the phase entirely could")
    print("         not save more than this, whatever the other lane is doing.")


if __name__ == "__main__":
    for r in sys.argv[1:]:
        main(r)

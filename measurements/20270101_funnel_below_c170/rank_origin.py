#!/usr/bin/env python3
"""Where do the best breadth families come from in e50-rank terms, below C170?

measurements/20261230_depth_gap measured this over 7 runs at C170 and above and found
90.2% of top-16 breadth slots and 94.3% of top-5 inside e50 ranks 1..100. That is the
evidence behind trimming `seeds`, but it has nothing below C170 -- which is exactly where
the t*-calibrated tiers would trim it. This runs the same audit on the smaller runs.

e50 rank is the `parent` field: seeds are drawn in resopt (effort-50) rank order, so a
family's parent is its rank in that pool, 1-indexed and capped at the run's `seeds`.

Read-only over runs/. Writes nothing, re-runs nothing, no GPU.
"""
import json, os, sys, collections

BINS = ((1, 50), (51, 100), (101, 250), (251, 10 ** 9))


def families(run):
    """[(best breadth score, e50 rank)] one per family, best first."""
    p = os.path.join(run, "scores", "breadth.json")
    if not os.path.exists(p):
        return []
    try:
        rows = json.load(open(p))
    except Exception:
        return []
    best = {}
    for r in rows:
        sid, sc, par = r.get("search"), r.get("score"), r.get("parent")
        if sid is None or sc is None or par is None:
            continue
        try:
            sc = float(sc)
        except (TypeError, ValueError):
            continue
        base = sid.split("_")[0]
        if sc > best.get(base, (0.0, None))[0]:
            best[base] = (sc, int(par))
    return sorted(best.values(), reverse=True)


def digits(run):
    try:
        return len(str(json.load(open(os.path.join(run, "stage1", "summary.json")))["n"]))
    except Exception:
        return None


def main(runs):
    tot = {n: collections.Counter() for n in (5, 16)}
    slots = {5: 0, 16: 0}
    print("%-24s %4s %5s  %-28s %s" % ("run", "dig", "fam", "top-5 e50 ranks", "top-16 e50 ranks"))
    rows = []
    for run in runs:
        d = digits(run)
        fam = families(run)
        if d is None or len(fam) < 16:
            continue
        rows.append((d, os.path.basename(run.rstrip("/")), fam))
    for d, name, fam in sorted(rows):
        r5 = [p for _, p in fam[:5]]
        r16 = [p for _, p in fam[:16]]
        for n, rr in ((5, r5), (16, r16)):
            slots[n] += len(rr)
            for p in rr:
                for lo, hi in BINS:
                    if lo <= p <= hi:
                        tot[n][(lo, hi)] += 1
                        break
        print("%-24s %4d %5d  %-28s %s"
              % (name[:24], d, len(fam), " ".join("%d" % p for p in sorted(r5)),
                 " ".join("%d" % p for p in sorted(r16))))
    print()
    for n in (5, 16):
        if not slots[n]:
            continue
        c = tot[n]
        in50 = c[(1, 50)]
        in100 = in50 + c[(51, 100)]
        print("top-%-2d  %3d slots:  1..50 %5.1f%% (%d)   1..100 %5.1f%% (%d)   "
              "101..250 %.1f%% (%d)   251+ %.1f%% (%d)"
              % (n, slots[n], 100 * in50 / slots[n], in50, 100 * in100 / slots[n], in100,
                 100 * c[(101, 250)] / slots[n], c[(101, 250)],
                 100 * c[(251, 10 ** 9)] / slots[n], c[(251, 10 ** 9)]))




def split(runs):
    """The decision-relevant cut: by tier size, and by rank as a fraction of the pool.

    A run whose `seeds` was 40 cannot place a family at rank 200, so comparing absolute
    ranks across tiers is meaningless. What can be compared is how far down its OWN pool a
    run had to reach.
    """
    rows = []
    for run in runs:
        d, fam = digits(run), families(run)
        if d is None or len(fam) < 16:
            continue
        rows.append((d, os.path.basename(run.rstrip("/")), fam))
    print("\n%-24s %4s %5s %9s %9s  %s"
          % ("run", "dig", "pool", "top5 deep", "top16 deep", "top-5 worst rank / pool"))
    for d, name, fam in sorted(rows):
        pool = len(fam)
        r5 = [p for _, p in fam[:5]]
        r16 = [p for _, p in fam[:16]]
        back5 = sum(1 for p in r5 if p > pool / 2)
        back16 = sum(1 for p in r16 if p > pool / 2)
        print("%-24s %4d %5d %8.0f%% %8.0f%%  %d/%d = %.0f%%"
              % (name[:24], d, pool, 100 * back5 / len(r5), 100 * back16 / len(r16),
                 max(r5), pool, 100 * max(r5) / pool))
    for lo, hi, label in ((0, 169, "below C170"), (170, 10 ** 9, "C170 and above")):
        sel = [(d, n, f) for d, n, f in rows if lo <= d <= hi]
        if not sel:
            continue
        s5 = [p for _, _, f in sel for _, p in f[:5]]
        s16 = [p for _, _, f in sel for _, p in f[:16]]
        b5 = sum(1 for _, _, f in sel for _, p in f[:5] if p > len(f) / 2)
        b16 = sum(1 for _, _, f in sel for _, p in f[:16] if p > len(f) / 2)
        print("\n%s (%d runs)" % (label, len(sel)))
        print("  top-5:  1..50 %5.1f%%  1..100 %5.1f%%   in the back half of its own pool %5.1f%%"
              % (100 * sum(1 for p in s5 if p <= 50) / len(s5),
                 100 * sum(1 for p in s5 if p <= 100) / len(s5), 100 * b5 / len(s5)))
        print("  top-16: 1..50 %5.1f%%  1..100 %5.1f%%   in the back half of its own pool %5.1f%%"
              % (100 * sum(1 for p in s16 if p <= 50) / len(s16),
                 100 * sum(1 for p in s16 if p <= 100) / len(s16), 100 * b16 / len(s16)))


if __name__ == "__main__":
    main(sys.argv[1:])
    split(sys.argv[1:])

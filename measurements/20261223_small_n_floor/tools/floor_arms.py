#!/usr/bin/env python3
"""What the Murphy stage buys, from the finalists of a finished run.

Three arms that need no GPU, all judged by the band score of the best candidate
each would have left in the final ranking:

  A   as run: every finalist (murphy_seeds 2 at the small-N tier)
  B'  murphy_seeds 1: drop the finalists of every Murphy family but the first
  B   no Murphy stage: drop every Murphy finalist

The Murphy families are the top `murphy_seeds` searches of the depth scoring, so
B' keeps the first of them. Scored at each record's own skew under both the
parameters the run ranked with and the ones cuda-sieve then used.

Usage: floor_arms.py ROOT [JOB ...]
"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
POLY = os.environ.get("POLYSELECT", os.path.join(HERE, "..", "..", "..", "build", "polyselect"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "20261222_cuda_factor_jobs", "tools"))
from rescore_ab import params_pair, score, fmt  # noqa: E402


def depth_order(jd):
    """Searches by best depth-scoring row, best first: the Murphy families in order."""
    rows = json.load(open(os.path.join(jd, "polysel", "scores", "depth.json")))
    best = {}
    for r in rows:
        best[r["search"]] = max(best.get(r["search"], -1.0), r["score"])
    return [k for k, _ in sorted(best.items(), key=lambda kv: -kv[1])]


def main():
    root, want = sys.argv[1], sys.argv[2:]
    print("# arms judged by band score; shortfall is against arm A under the same parameters")
    print("\t".join(["job", "digits", "params", "A_band", "A_from", "B'_band", "B'_short%",
                     "B_band", "B_short%", "A_murphyE", "B_murphyE"]))
    for d in sorted(os.listdir(root)):
        jd = os.path.join(root, d)
        fin = os.path.join(jd, "polysel", "results", "finalists.poly")
        if (want and d not in want) or not os.path.exists(fin):
            continue
        scored, actual = params_pair(jd)
        labels = [l.strip()[2:] for l in open(fin) if l.startswith("#")]
        phase = [l.split()[0] for l in labels]
        search = [l.split()[1] for l in labels]
        fams = depth_order(jd)
        nmur = int(re.search(r"(\d+) Murphy families", open(os.path.join(jd, "polyselect.log")).read())[1])
        keep_first = set(fams[:1])
        digits = len(open(os.path.join(jd, "n.txt")).read().strip())
        for tag, p in (("ranked-with", scored), ("sieved-with", actual)):
            rows = score(fin, p)
            def best(pred):
                cand = [r for r in rows if pred(r[0])]
                return max(cand, key=lambda r: r[1]) if cand else None
            A = best(lambda i: True)
            Bp = best(lambda i: phase[i] != "murphy" or search[i] in keep_first)
            B = best(lambda i: phase[i] != "murphy")
            short = lambda x: "" if x is None else f"{(A[1]-x[1])/A[1]*100:.2f}"
            print("\t".join([d, str(digits), tag, f"{A[1]:.4e}",
                             f"{phase[A[0]]} {search[A[0]]}",
                             f"{Bp[1]:.4e}" if Bp else "", short(Bp),
                             f"{B[1]:.4e}" if B else "", short(B),
                             f"{A[3]:.4e}", f"{B[3]:.4e}" if B else ""]))
        print(f"# {d}: {nmur} Murphy families {fams[:nmur]}, depth order {fams[:4]}")


if __name__ == "__main__":
    main()

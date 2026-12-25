#!/usr/bin/env python3
"""Judge the cheaper-Murphy arms: band score of what each -rerank produced, against
the stage as it ran and against dropping it.

Reads the rerank runs' outputs (rerank_arms.py), scores each under the parameters
the run ranked with and the ones cuda-sieve used, and prints, per job and seed:
the best band score and MurphyE per -rerank, the recorded stage's own output, and
whether the -rerank 4096 rerun reproduces it byte for byte.

Usage: compare_arms.py ROOT PASS1_TSV
"""
import hashlib, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "20261222_cuda_factor_jobs", "tools"))
from rescore_ab import params_pair, score  # noqa: E402


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    root, tsv = sys.argv[1], sys.argv[2]
    runs = {}
    for line in open(tsv):
        f = line.rstrip("\n").split("\t")
        if f[0] == "job" or len(f) < 10:
            continue
        runs.setdefault((f[0], f[1]), {})[int(f[2])] = dict(wall=float(f[3]), refine=f[5], e=f[6], out=f[9])
    print("\t".join(["job", "seed", "rerank", "wall_s", "refine_s", "best_murphyE",
                     "band_ranked_with", "band_sieved_with", "same_bytes_as_run"]))
    for (job, seed), by_r in sorted(runs.items()):
        jd = os.path.join(root, job)
        scored, actual = params_pair(jd)
        orig = os.path.join(jd, "polysel", "murphy", seed + ".poly")
        for R in sorted(by_r, reverse=True):
            r = by_r[R]
            bs = max(x[1] for x in score(r["out"], scored))
            ba = max(x[1] for x in score(r["out"], actual))
            same = ""
            if R == 4096 and os.path.exists(orig):
                same = "yes" if sha(r["out"]) == sha(orig) else "no"
            print("\t".join([job, seed, str(R), f"{r['wall']:.1f}", r["refine"], r["e"],
                             f"{bs:.4e}", f"{ba:.4e}", same]))


if __name__ == "__main__":
    main()

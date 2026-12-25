#!/usr/bin/env python3
"""Rerun the Murphy stage of finished runs at smaller -rerank, from the saved depth
pools, and report wall time and the MurphyE it reaches.

The argument list comes from each run's own checkpoint (checkpoints/murphy/*.json),
so the reproduction at -rerank 4096 is the pipeline's exact job; only -rerank,
-refine and -out change.  The GPU gate runs before every job and stops the batch.

Usage: rerank_arms.py ROOT OUTDIR REANKS [--reverse] [JOB ...]
       rerank_arms.py ../../runs/cuda_factor_jobs_20261222 ../../build/floor_arms 4096,1024,256
"""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
POLY = os.path.join(TREE, "build", "polyselect")


def gate():
    time.sleep(2)
    g = subprocess.run(["sh", os.path.join(TREE, "tests", "gpu_free.sh")],
                       capture_output=True, text=True)
    if g.returncode:
        sys.exit("gpu gate refused: " + (g.stdout + g.stderr).strip()[:300])


def main():
    root, outdir, reranks = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
    args = sys.argv[4:]
    rev = "--reverse" in args
    want = [a for a in args if a != "--reverse"]
    if rev:
        reranks = list(reversed(reranks))
    os.makedirs(outdir, exist_ok=True)
    print("\t".join(["job", "seed", "rerank", "wall_s", "prog_s", "refine_s", "best_murphyE",
                     "optimized", "accepted", "out"]), flush=True)
    for d in sorted(os.listdir(root)):
        jd = os.path.join(root, d)
        cks = os.path.join(jd, "polysel", "checkpoints", "murphy")
        if (want and d not in want) or not os.path.isdir(cks):
            continue
        for ck in sorted(os.listdir(cks)):
            seed = ck[:-5]
            sig = json.load(open(os.path.join(cks, ck)))["signature"]
            for R in reranks:
                argv = list(sig["argv"])
                out = os.path.abspath(os.path.join(outdir, f"{d}_{seed}_r{R}.poly"))
                for flag, val in (("-rerank", str(R)), ("-refine", str(min(200, R))), ("-out", out)):
                    argv[argv.index(flag) + 1] = val
                for i, a in enumerate(argv):          # paths are relative to the run dir
                    if i and argv[i - 1] in ("-poly", "-pool-in"):
                        argv[i] = os.path.join(jd, "polysel", a)
                cmd = [POLY, "ropt-search"] + argv + ["-t", "2", "-dev", "0", "-launch", "30"]
                gate()
                t0 = time.time()
                p = subprocess.run(cmd, capture_output=True, text=True)
                wall = time.time() - t0
                log = p.stdout + p.stderr
                if p.returncode:
                    sys.exit(f"{d} {seed} rerank {R} failed ({p.returncode}): {log.strip()[-400:]}")
                if "on the CPU" in log or "-cpu" in log:
                    sys.exit(f"{d} {seed} rerank {R} fell back to the CPU: {log.strip()[-300:]}")
                g = lambda pat, dflt="": (re.search(pat, log) or [None, dflt])[1]
                prog = g(r"job status 0, ([\d.]+) s wall")
                refine = g(r"refine ([\d.]+) s")
                e = g(r"MurphyE ([\d.e+-]+)\s+skew")
                opt = g(r"best \d+ by validated MurphyE: (\d+) optimized")
                acc = g(r"(\d+) accepted")
                print("\t".join([d, seed, str(R), f"{wall:.1f}", prog, refine, e, opt, acc, out]), flush=True)


if __name__ == "__main__":
    main()

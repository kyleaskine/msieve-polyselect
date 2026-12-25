#!/usr/bin/env python3
"""Pick test-sieve arms from a finished run: distinct polynomials spanning MurphyE.

    python3 -I pick_arms.py <job-dir> <out-dir> [ratio ...]

<job-dir> is a harvested cuda-factor job directory (it must still have
polysel/scores/{final,breadth}.json and msieve.auto.job).  For each requested
MurphyE ratio against the run's best polynomial, the arm closest to it is
written as <out-dir>/armN.job: the polynomial plus the factor-base bounds and
large-prime/cofactor bounds that cuda-sieve's --auto actually chose for the
winner, so every arm is sieved under one set of parameters.

Records are deduplicated on the coefficients, keeping each coefficient set's
best-scoring skew -- the skew the pipeline would have exported for it.  Arms
come from the murphy/final pool first and fall back to the breadth pool, which
reaches further down in quality (breadth is pre-depth, so its weak tail is the
sort of polynomial the funnel exists to reject).
"""
import json
import os
import sys

COEFFS = ("c5", "c4", "c3", "c2", "c1", "c0")
KEY = ("Y0", "Y1") + COEFFS


def load(path):
    with open(path) as fh:
        return json.load(fh)


def distinct(records):
    """Best-scoring record per coefficient set."""
    best = {}
    for r in records:
        k = tuple(r["poly"][x] for x in KEY)
        if k not in best or r["score"] > best[k]["score"]:
            best[k] = r
    return list(best.values())


def job_params(path):
    """rlim/alim/lpb/mfb from the resolved --auto job file."""
    want = ("rlim", "alim", "lpbr", "lpba", "mfbr", "mfba")
    out = {}
    with open(path) as fh:
        for line in fh:
            if ":" not in line or line.startswith("#"):
                continue
            k, v = line.split(":", 1)
            if k.strip() in want:
                out[k.strip()] = v.strip()
    missing = [k for k in want if k not in out]
    if missing:
        sys.exit("%s has no %s" % (path, ", ".join(missing)))
    return out


def write_job(path, rec, params):
    p = rec["poly"]
    with open(path, "w") as fh:
        fh.write("# test-sieve arm: %s %s rank %d %s\n"
                 % (rec["search"], rec["phase"], rec["rank"], rec.get("configuration", "-")))
        fh.write("# window %.6e MurphyE %.6e\n" % (rec["score"], rec["murphy"]))
        fh.write("# %s\n" % rec["label"])
        fh.write("n: %d\n" % p["n"])
        fh.write("skew: %.10f\n" % p["skew"])
        fh.write("Y0: %d\nY1: %d\n" % (p["Y0"], p["Y1"]))
        for c in reversed(COEFFS):
            fh.write("%s: %d\n" % (c, p[c]))
        for k in ("rlim", "alim", "lpbr", "lpba", "mfbr", "mfba"):
            fh.write("%s: %s\n" % (k, params[k]))
        fh.write("lss: 0\n")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    job, out = sys.argv[1], sys.argv[2]
    ratios = [float(x) for x in sys.argv[3:]] or [1.0, 0.975, 0.94, 0.90, 0.85, 0.75, 0.65]
    params = job_params(os.path.join(job, "msieve.auto.job"))
    scores = os.path.join(job, "polysel", "scores")
    final = distinct(load(os.path.join(scores, "final.json")))
    breadth = distinct(load(os.path.join(scores, "breadth.json")))
    e0 = max(r["murphy"] for r in final)
    os.makedirs(out, exist_ok=True)

    taken, rows = set(), []
    for i, want in enumerate(ratios):
        pool = final if want >= min(r["murphy"] for r in final) / e0 else breadth
        cand = [r for r in pool
                if tuple(r["poly"][x] for x in KEY) not in taken]
        if not cand:
            sys.exit("no polynomial left for ratio %g" % want)
        rec = min(cand, key=lambda r: abs(r["murphy"] / e0 - want))
        taken.add(tuple(rec["poly"][x] for x in KEY))
        name = "arm%d.job" % i
        write_job(os.path.join(out, name), rec, params)
        rows.append((name, want, rec))

    with open(os.path.join(out, "arms.tsv"), "w") as fh:
        fh.write("arm\twant\tsearch\tphase\trank\tskew\twindow\tmurphyE\tratio\n")
        for name, want, r in rows:
            fh.write("%s\t%.3f\t%s\t%s\t%d\t%.1f\t%.6e\t%.6e\t%.4f\n"
                     % (name, want, r["search"], r["phase"], r["rank"],
                        r["poly"]["skew"], r["score"], r["murphy"],
                        r["murphy"] / e0))
    print(open(os.path.join(out, "arms.tsv")).read(), end="")


main()

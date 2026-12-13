"""Score additional archived jobs with the Dec 12 thresholds, one row per N."""
import argparse
import csv
import math
import random
import sys

from audit import (RUNS, OLDER, NEWER, check, families, parse, poly_key, quality,
                   read_json, resopt_opt_keys, spearman)
from recover import recover, denominator

REFERENCE = RUNS.parents[1] / "msieve-s/stage23_gpu/runs"
C206 = "c206-5cb2386abecfa158"


def pools():
    # Give the original selection precedence over other runs on the same N.
    seen = set()
    for name in OLDER + NEWER:
        run = RUNS / name
        n = read_json(run / "results/summary.json")["n"]
        assert n not in seen
        seen.add(n)
        yield "original", run
    for root in (RUNS, REFERENCE):
        for path in sorted(root.rglob("results/summary.json")):
            run = path.parents[1]
            s = read_json(path)
            if s["objective"] != "lattice band model" or s["n"] in seen:
                continue
            widths = tuple(s["settings"][k] for k in ("extract", "seeds", "depth_seeds"))
            if widths == (200, 40, 4):
                group = "small"
            elif widths == (1000, 300, 16):
                if root == REFERENCE and not (run / "seeds.json").exists():
                    continue  # secondary copies of the same run
                group = "archive" if root == REFERENCE else "export"
                if run.name in (C206, "c206_export"):
                    group = "new206"
            else:
                continue
            seen.add(s["n"])
            yield group, run


def sample_scores(path, count):
    wanted = set(random.Random(9).sample(range(count), 50000))
    rest = b""
    i = 0
    with path.open("rb") as f:
        while block := f.read(2**21):
            *rows, rest = (rest + block).split(b"\n\n")
            for row in rows:
                if i in wanted:
                    yield quality(parse(row.decode()))
                i += 1
    if rest.strip():
        if i in wanted:
            yield quality(parse(rest.decode()))
        i += 1
    assert i == count


def record(group, run, sample):
    s = read_json(run / "results/summary.json")
    winner = s["winner"]
    raw = recover(winner["poly"])
    check(raw)
    assert s["n"] == raw["n"]
    parent = winner["parent"]
    lam = abs(winner["poly"]["c5"] // raw["c5"])
    path = run.relative_to(REFERENCE if group == "archive" else RUNS)
    row = dict(group=group, run=str(path), digits=len(str(s["n"])), inputs=s["input_polynomials"],
               seed=parent, Q=f"{quality(raw):.10g}", raw_ad=raw["c5"], abs_lambda=lam,
               denominator=denominator(raw))
    if group == "new206" and not (run / "seeds.json").exists():
        # Use the raw records from the later full download if available.
        for root in (RUNS, RUNS.parent / "results"):
            if (root / C206 / "pipeline/top_input.ms").exists():
                run = root / C206
                break
    if (run / "seeds.json").exists():
        top = [parse(t) for t in (run / "pipeline/top_input.ms").read_text().strip().split("\n\n")]
        index = {k: i for i, k in enumerate(resopt_opt_keys(run / "pipeline/resopt_output.txt"))}
        assert len(index) == len(top) == s["settings"]["extract"]
        seeds = read_json(run / "seeds.json")
        source = {}
        for seed in seeds:
            if seed["content"] == 1:
                source[seed["parent"]] = index[poly_key(seed["poly"])]
        for seed in seeds:
            assert recover(seed["poly"]) == top[source[seed["parent"]]]
        assert raw == top[source[parent]]
        for finalist in s["finalists"]:
            assert recover(finalist["poly"]) == top[source[finalist["parent"]]]
        depth = {int(p.stem.split("_")[0][1:]) for p in (run / "checkpoints/depth").glob("s*.json")}
        if (run / "scores/depth.json").exists():
            depth = set(families(read_json(run / "scores/depth.json")))
        assert len(depth) == s["settings"]["depth_seeds"]
        scores = [quality(top[source[k]]) for k in depth]
        row.update(verified_seeds=len(seeds), verified_finalists=len(s["finalists"]),
                   e0_rank=source[parent]+1, depth=len(depth),
                   depth_1=sum(x <= .001 for x in scores), depth_5=sum(x <= .005 for x in scores))
        if group == "new206" and not (run / "scores/breadth.json").exists():
            return row
        breadth = families(read_json(run / "scores/breadth.json"))
        assert breadth.keys() == source.keys()
        base = {e["parent"]: e["poly"]["exp_E"] for e in seeds if e["content"] == 1}
        adjusted = {}
        for seed in seeds:
            if seed["content"] == 1:
                k = seed["parent"]
                multiplier = abs(seed["poly"]["c5"] // top[source[k]]["c5"])
                adjusted[k] = base[k] + 0.1 * math.log2(multiplier)
        for key, vals in (("exp", base), ("adj", adjusted)):
            row["rho_"+key] = round(spearman([-vals[k] for k in breadth], list(breadth.values())), 6)
            order = sorted(source, key=lambda k: (vals[k], k))
            row["rank_"+key] = order.index(parent)+1
    pool = run / "preprocess/msieve.dat.deduped.ms"
    if sample and group == "archive" and pool.is_file():
        values = list(sample_scores(pool, s["input_polynomials"]))
        assert len(values) == 50000
        row.update(sample=len(values), sample_1=sum(x <= .001 for x in values),
                   sample_5=sum(x <= .005 for x in values))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    rows = [record(group, run, args.sample) for group, run in pools()]
    columns = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(sys.stdout, columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

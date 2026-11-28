#!/usr/bin/env python3
"""Compare two C214 stage-2 replays of the same ordered input."""

import argparse
from array import array
from itertools import islice
import json
from math import isfinite
from pathlib import Path
import re
from typing import NamedTuple

STOCK_BUILD = "a6afdb1c2b9c97cd4673d5b6e1ee2def44d9ec2787e8f48c08cf949884ab0f40"


class Replay(NamedTuple):
    input_digest: str
    top: list[int]
    scores: array
    seconds: float


def read_json(run, path):
    return json.loads((run / path).read_text())


def read_provenance(run, build):
    config = read_json(run, "config.json")
    if config["build"] != build or config.get("continued_by"):
        raise ValueError(f"{run}: expected a run from build {build} alone")
    if build != STOCK_BUILD and config.get("stock_sopt"):
        raise ValueError(f"{run}: expected recovered rotation candidates")
    if config["policy"] != "legacy-v1":
        raise ValueError(f"{run}: expected legacy-v1")

    log = (run / "logs/sopt_e0.log").read_text()
    modes = re.findall(r"^# polyselect sopt: effort (.+)$", log, re.MULTILINE)
    candidate_mode = "stock" if build == STOCK_BUILD else "recovered"
    gpu_mode = rf"0, GPU port with exact fallback, batches of [1-9]\d*(?:, using {candidate_mode} rotation candidates)?"
    if len(modes) != 1 or not re.fullmatch(gpu_mode, modes[0]):
        raise ValueError(f"{run}: e0 log does not record a single GPU effort-0 run")
    devices = re.findall(r"^# polyselect sopt: (.+), \d+ workers \(", log, re.MULTILINE)
    if len(devices) != 1:
        raise ValueError(f"{run}: expected one GPU device header")
    totals = re.findall(r"^# polyselect sopt: (\d+) polynomials, effort 0; .*; (\d+) redone on the exact path$",
                        log, re.MULTILINE)
    if len(totals) != 1 or not re.search(r"^# polyselect sopt: phases: .*; [1-9]\d* launches$", log, re.MULTILINE):
        raise ValueError(f"{run}: missing completed GPU e0 totals")
    count, fallbacks = map(int, totals[0])
    if count != read_json(run, "import/e0.json")["count"] or fallbacks > count:
        raise ValueError(f"{run}: GPU log totals disagree with the e0 index")
    return devices[0], fallbacks


def read_replay(run, top):
    raw_digest = read_json(run, "checkpoints/raw.json")["outputs"]["import/hits.poly"]
    count = read_json(run, "import/e0.json")["count"]
    with (run / "import/e0_rank.txt").open() as source:
        rank = [int(row) - 1 for row in islice(source, top)]
    if len(rank) != top or len(set(rank)) != top or min(rank) < 0 or max(rank) >= count:
        raise ValueError(f"{run}: invalid top ranks")

    # The import prints one stats line per optimized pair in raw input order.
    scores = array("d")
    with (run / "import/e0.txt").open("rb") as source:
        for line in source:
            if line.startswith(b"# side 1 lognorm "):
                scores.append(float(line.split(b", exp_E ", 1)[1].split(b",", 1)[0]))
    if len(scores) != count:
        raise ValueError(f"{run}: expected {count:,} scores, got {len(scores):,}")

    seconds = read_json(run, "checkpoints/sopt_e0.json")["seconds"]
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{run}: invalid e0 wall time")
    return Replay(raw_digest, rank, scores, seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("recovery", type=Path)
    parser.add_argument("--recovery-build", required=True, help="source hash of the recovery executable")
    parser.add_argument("--top", type=int, default=1000)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    if not re.fullmatch(r"[0-9a-f]{64}", args.recovery_build) or args.recovery_build == STOCK_BUILD:
        parser.error("--recovery-build must be a source hash distinct from the stock build")

    try:
        stock_device, stock_fallbacks = read_provenance(args.stock, STOCK_BUILD)
        recovery_device, recovery_fallbacks = read_provenance(args.recovery, args.recovery_build)
        if stock_device != recovery_device:
            raise ValueError(f"e0 GPU models differ ({stock_device} vs {recovery_device})")
        stock = read_replay(args.stock, args.top)
        recovery = read_replay(args.recovery, args.top)
        if stock.input_digest != recovery.input_digest or len(stock.scores) != len(recovery.scores):
            raise ValueError("ordered replay inputs differ")
        complete = all((run / "results/summary.json").is_file() for run in (args.stock, args.recovery))
        if complete and read_json(args.stock, "settings.json") != read_json(args.recovery, "settings.json"):
            raise ValueError("replay funnel settings differ")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    print(f"e0 GPU model: {stock_device}")
    for name, run, build, fallbacks in (("stock", stock, STOCK_BUILD, stock_fallbacks),
                                        ("recovery", recovery, args.recovery_build, recovery_fallbacks)):
        rate = len(run.scores) / run.seconds
        print(f"{name} e0 ({build}): {run.seconds:.1f} s, {rate:,.1f} hits/s, {fallbacks:,} host fallbacks")

    cutoff = stock.scores[stock.top[-1]]
    gains = losses = 0
    for original, changed in zip(stock.scores, recovery.scores):
        gains += changed <= cutoff < original
        losses += original <= cutoff < changed
    print(f"stock e0 cutoff {cutoff:.2f}: {gains:,} gained, {losses:,} lost")
    before, after = set(stock.top), set(recovery.top)
    print(f"top {args.top:,} after tie-breaking: {len(after - before):,} gained, {len(before - after):,} lost")

    if complete:
        before = read_json(args.stock, "results/summary.json")["winner"]["score"]
        after = read_json(args.recovery, "results/summary.json")["winner"]["score"]
        print(f"best window: stock {before:.6e}, recovery {after:.6e} ({after / before - 1:+.2%})")


if __name__ == "__main__":
    main()

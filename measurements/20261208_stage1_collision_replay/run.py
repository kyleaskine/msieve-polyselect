#!/usr/bin/env python3
from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path
from subprocess import run
from time import sleep

HERE = Path(__file__).resolve().parent
MODES = ("packed", "bucket", "count")


def workload(name):
    if name == "c194":
        n = json.loads(Path("fixtures/stage1/c194_60060_q1e8.json").read_text())["n"]
        return [n, "60060", "0", "100000000", "102000000"]
    n = (HERE / "as4788-n.txt").read_text().strip()
    limits = {
        "c217-low": ("100000000", "100500000"),
        "c217-mid": ("1000000000", "1000500000"),
        "c217": ("4294967296", "4295967296"),
    }
    return [n, "332640", "9.796855987424675e+32", *limits[name]]


def gpu_free():
    for _ in range(24):
        if run(["sh", "tests/gpu_free.sh"]).returncode == 0:
            return
        sleep(5)
    raise RuntimeError("GPU idle check timed out")


def fields(line):
    return dict(value.split("=", 1) for value in line.split()[1:])


def trial(binary, output, name, mode, lanes, label, profile=False, multiple_planes=False):
    settings = workload(name)
    if multiple_planes:
        settings[4:] = ["100100000", "2"]
    args = [str(binary), mode, str(lanes), *settings]
    log = output / f"{name}-{label}-{mode}.txt"
    if profile:
        args = ["nsys", "profile", "-t", "cuda", "--sample=none", "--cpuctxsw=none",
                "-o", str(log.with_suffix("")), *args]
    gpu_free()
    with log.open("w") as stream:
        run(args, stdout=stream, stderr=stream, check=True)
    lines = log.read_text().splitlines()
    summary = next(fields(line) for line in lines if line.startswith("result "))
    lane_stats = [fields(line) for line in lines if line.startswith("lane ")]
    assert len(lane_stats) == lanes
    print(name, label, mode, summary["wall"], summary["collisions"], flush=True)
    return summary, sorted(lane["sha256"] for lane in lane_stats)


def main():
    parser = ArgumentParser()
    parser.add_argument("mode", choices=("check", "timing", "profile", "survey"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/collision-replay/replay"))
    parser.add_argument("--workload", choices=("c194", "c217", "c217-low", "c217-mid"), action="append")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--full-count", action="store_true", help="compare only packed and full-table counting")
    variant.add_argument("--short-transform", action="store_true", help="compare general and short transforms")
    args = parser.parse_args()
    binary = args.binary.resolve()
    args.output.mkdir()
    names = args.workload or (("c217-low", "c217-mid", "c217") if args.mode == "survey" else
                             ("c217",) if args.short_transform else ("c194", "c217"))
    modes = ("packed", "short") if args.short_transform else ("packed", "count-full") if args.full_count else MODES
    if args.mode == "survey":
        with (args.output / "shapes.tsv").open("w") as table:
            print("workload\tdistinct_q\tbatches", file=table)
            for name in names:
                log = args.output / f"{name}.txt"
                with log.open("w") as stream:
                    run([str(binary), "survey", "1", *workload(name)], stdout=stream, stderr=stream, check=True)
                for line in log.read_text().splitlines():
                    if line.startswith("q_groups "):
                        row = fields(line)
                        print(name, row["count"], row["batches"], sep="\t", file=table, flush=True)
    elif args.mode == "check":
        gpu_free()
        with (args.output / "synthetic.txt").open("w") as stream:
            run([str(binary), "short-gpu-test" if args.short_transform else "synthetic"],
                stdout=stream, stderr=stream, check=True)
        compare = "short-check" if args.short_transform else "compare-full" if args.full_count else "compare"
        for name in names:
            trial(binary, args.output, name, compare, 2 if len(modes) == 2 else 1, "correctness")
        if "c194" in names:
            trial(binary, args.output, "c194", compare, 1, "two-planes", multiple_planes=True)
    elif args.mode == "profile" and not args.short_transform:
        for name in names:
            for mode in modes:
                trial(binary, args.output, name, mode, 1, "profile", profile=True)
    else:
        profile = args.mode == "profile"
        with (args.output / ("profile-wall.tsv" if profile else "wall.tsv")).open("w") as table:
            print("workload\ttrial\tmode\twall_seconds\tcollisions\thit_sha256", file=table, flush=True)
            for name in names:
                reference = None
                orders = (modes, modes[::-1]) * 3 if len(modes) == 2 else permutations(modes)
                for round_no, order in enumerate((modes, *orders)):
                    for mode in order:
                        label = "warmup" if round_no == 0 else str(round_no)
                        summary, raw = trial(binary, args.output, name, mode, 1 if profile else 2, label,
                                             profile=profile)
                        identity = (summary["q_roots"], summary["collisions"], summary["polys"],
                                    summary["hit_sha256"], raw)
                        if reference is None:
                            reference = identity
                        elif reference != identity:
                            raise ValueError(f"{name} {mode}: replay diverged from packed output")
                        print(name, label, mode, summary["wall"], summary["collisions"], summary["hit_sha256"],
                              sep="\t", file=table, flush=True)


if __name__ == "__main__":
    main()

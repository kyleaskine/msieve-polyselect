#!/usr/bin/env python3
"""Score entire stage 1 arms at e0 and optimize equal-time replays."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from signal import SIGINT
from struct import unpack_from
from subprocess import Popen, TimeoutExpired, run
from time import sleep, time
from zlib import crc32


BUDGET_FILE = "prefix-budget.json"
JOURNAL = "stage1/in-progress.log"


def wait_for_gpu():
    for _ in range(24):
        if run(["sh", "tests/gpu_free.sh"]).returncode == 0:
            return
        sleep(5)
    raise RuntimeError("GPU-idle check timed out")


def gpu_run(command, log):
    wait_for_gpu()
    with log.open("w") as output:
        run(command, stdout=output, stderr=output, check=True)


def read_frames(path):
    data = path.read_bytes()
    cursor = 0
    while cursor < len(data):
        if data[cursor:cursor + 4] != b"S1LG":
            raise ValueError(f"invalid frame at {cursor}")
        size = unpack_from("<I", data, cursor + 5)[0]
        end = cursor + 9 + size
        if crc32(data[cursor + 4:end]) != unpack_from("<I", data, end)[0]:
            raise ValueError(f"invalid CRC at {cursor}")
        yield data[cursor + 4:cursor + 5], data[cursor + 9:end]
        cursor = end + 4


def stopped_pool(directory):
    records = []
    frames = iter(read_frames(directory / JOURNAL))
    roots = 0
    for tag, payload in frames:
        commit = b"C " + sha256(payload).hexdigest().encode() + b"\n"
        if tag != b"P" or next(frames) != (b"C", commit):
            raise ValueError("invalid checkpoint commit")
        header, _, _, hits = payload.split(b"\n", 3)
        version, _, _, _, roots, _, _, _, count = header.split()
        if version != b"P2" or hits.count(b"\n\n") != int(count):
            raise ValueError("invalid checkpoint hit count")
        records.append(hits)
    return b"".join(records), int(roots)


def time_prefix(binary, directory, alpha, budget, control):
    coefficient = str(control["coefficients"]["min"])
    audit = control["audit"]
    settings = [
        "--n", str(control["n"]), "--stage1-norm", str(control["stage1_norm"]),
        "--min-coeff", coefficient, "--max-coeff", coefficient,
        "--qmin", str(audit["qmin"]), "--qmax", str(audit["qmax"]),
        "--aprog", "1", "--lanes", "2", "--offset-alpha", alpha, "--run-dir", str(directory),
    ]
    wait_for_gpu()
    with Path(f"{directory}.stdout").open("w") as output:
        started = time()
        with Popen([binary, "stage1", *settings], stdout=output, stderr=output) as process:
            try:
                process.wait(timeout=budget - 0.2)
            except TimeoutExpired:
                process.send_signal(SIGINT)
                sleep(max(0, started + budget - time()))
                process.send_signal(SIGINT)
                stopped = time() - started
                if process.wait(timeout=15) != 3:
                    raise RuntimeError(f"expected a batch-boundary stop, got {process.returncode}")
            else:
                raise RuntimeError("stage 1 exited before the time budget")
    hits, roots = stopped_pool(directory)
    (directory / BUDGET_FILE).write_text(json.dumps({
        "budget_seconds": budget,
        "elapsed_seconds": stopped,
        "journal_sha256": sha256((directory / JOURNAL).read_bytes()).hexdigest(),
    }, indent=2) + "\n")
    print(alpha, f"{stopped:.3f}", roots, hits.count(b"\n\n"), sha256(hits).hexdigest(), flush=True)


def check_prefix_budgets(directories, requested):
    budgets = set()
    for directory in directories:
        path = directory / BUDGET_FILE
        saved = json.loads(path.read_text())
        budget = saved["budget_seconds"]
        if not isfinite(budget) or budget <= 0.2:
            raise ValueError(f"{path}: invalid capture budget")
        if requested is not None and budget != requested:
            raise ValueError(f"{path}: captured with {budget:g} seconds, requested {requested:g} seconds")
        if sha256((directory / JOURNAL).read_bytes()).hexdigest() != saved["journal_sha256"]:
            raise ValueError(f"{path}: checkpoint does not match the recorded budget")
        budgets.add(budget)
    if len(budgets) != 1:
        raise ValueError("the two checkpoints have different capture budgets")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, help="capture budget (default 20, or the saved budget on reuse)")
    parser.add_argument("--reuse-prefix", action="store_true")
    parser.add_argument("--params", default="job:31,32,15,45000000")
    parser.add_argument("--qband", default="45000000,200000000,7")
    args = parser.parse_args()
    if args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0.2):
        parser.error("--seconds must be finite and greater than 0.2")
    binary = str(args.binary.resolve())
    alphas = ("0.50", "0.25")
    directories = {alpha: args.output / f"stage1-{alpha}" for alpha in alphas}
    if args.reuse_prefix:
        try:
            check_prefix_budgets(directories.values(), args.seconds)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    control = json.loads((args.pilot / "warmup-0.50/stage1/settings.json").read_text())
    if control["coefficients"]["min"] != control["coefficients"]["max"]:
        parser.error("the pilot must use a single leading coefficient")
    if not args.reuse_prefix:
        args.output.mkdir()
        print("alpha seconds q_roots hits checkpoint_records_sha256", flush=True)
        for alpha, directory in directories.items():
            time_prefix(binary, directory, alpha, args.seconds if args.seconds is not None else 20, control)
    n = str(control["n"]).encode()
    for alpha in alphas:
        full = args.pilot / f"warmup-{alpha}/stage1/hits.ms"
        stopped = directories[alpha]
        hits, _ = stopped_pool(stopped)
        records = sorted(b"n: " + n + b"\n" + hit for hit in hits.rstrip(b"\n").split(b"\n\n"))
        full_records = full.read_bytes().rstrip(b"\n").split(b"\n\n")
        if Counter(records) - Counter(full_records):
            raise ValueError(f"{alpha}: stopped hits are absent from the completed search")
        pool = stopped / "pool.ms"
        pool.write_bytes(b"\n\n".join(records) + b"\n\n")
        for label, hits in (("full", full), ("timed", pool)):
            directory = args.output / f"{label}-{alpha}"
            gpu_run([binary, "import", "--run-dir", str(directory), "--input", str(hits),
                     "--policy", "canonical-v1"], args.output / f"import-{label}-{alpha}.log")
    report_e0(args.output)
    for alpha in alphas:
        directory = args.output / f"timed-{alpha}"
        gpu_run([binary, "ropt", "--run-dir", str(directory), "--params", args.params,
                 "--lattice", "15,16384", "--qband", args.qband,
                 "--extract", "96", "--seeds", "24", "--maxcells", "2e10", "--depth-seeds", "4",
                 "--depth-maxcells", "2e11", "--murphy-seeds", "8", "--finalists", "24"],
                args.output / f"ropt-{alpha}.log")


def report_e0(directory):
    def scores(alpha):
        e0 = (directory / f"full-{alpha}/import/e0.txt").read_text()
        records = {}
        for pair in e0.split("### Input raw polynomial (")[1:]:
            y0, y1 = (int(re.search(rf"^# {key}: (-?\d+)$", pair, re.M)[1]) for key in ("Y0", "Y1"))
            score = float(re.search(r"exp_E (-?\d+\.\d+)", pair)[1])
            key = (y1, y0)
            if key in records:
                raise ValueError(f"nonunique raw Y1, Y0 pair: {key}")
            records[key] = score
        return records

    control, shifted = scores("0.50"), scores("0.25")
    cutoff = sorted(control.values())[(len(control) + 9) // 10 - 1]
    print(f"\ne0 exp_E cutoff {cutoff:.2f}")
    for label, hits, other in (("control", control, shifted), ("shifted", shifted, control)):
        qualified = {key for key, score in hits.items() if score <= cutoff}
        exclusive = qualified - other.keys()
        best_exclusive = min(((hits[key], key) for key in hits.keys() - other.keys()), default=None)
        print(f"{label}: {len(hits)} unique, {len(qualified)} pass, {len(exclusive)} exclusive pass, "
              f"best exclusive {best_exclusive}", flush=True)


if __name__ == "__main__":
    main()

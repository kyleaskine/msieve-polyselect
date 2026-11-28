"""Repeat seven fresh C214 windows with the polynomial order reversed per window."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path.cwd()
old = root / "runs/c214_root_testsieve"
trial = root / "runs/c214_lambda"
baseline = root / "runs/c214_root_recovery"
out = root / "runs/c214_lambda_sieve"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path.home() / "msieve-s/stage23_bench/tools"))
import pair_testsieve as tool


def read(path):
    return json.loads(path.read_text())


def key(poly):
    return tuple(poly[k] for k in ("n", "Y0", "Y1", "c0", "c1", "c2", "c3", "c4", "c5", "skew"))


def seed_hash(run, name):
    return hashlib.sha256((run / "seeds" / (name + ".poly")).read_bytes()).digest()


def candidates():
    prev = read(baseline / "results/summary.json")
    weighted = read(trial / "results/summary.json")
    known_polys = {key(row["poly"]) for row in prev["finalists"]}
    known_seeds = {seed_hash(baseline, seed["search"]) for seed in read(baseline / "seeds.json")}
    polys = {"s0003": baseline / "results/best.poly", "s0008": old / "sources/recovery_s0008.poly"}
    families = set()
    for row in weighted["finalists"]:
        name = row["search"]
        if row["parent"] in families or key(row["poly"]) in known_polys:
            continue
        if seed_hash(trial, name) in known_seeds and row != weighted["winner"]:
            continue
        families.add(row["parent"])
        candidate = "lambda_" + name
        path = out / "candidates" / (candidate + ".poly")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(tool.cado_poly_text(row["poly"]))
        polys[candidate] = path
    return {name: str(path) for name, path in polys.items()}


def run_sieves():
    settings = read(old / "manifest.json")["settings"]
    settings["polys"] = candidates()
    settings["siever"] = str(old / "bin")
    settings["q0s"] = [q + 10000 if i < len(settings["q0s"]) - 1 else q - 10000
                       for i, q in enumerate(settings["q0s"])]
    settings["gpu_idle"] = -1  # The project guard checks every new invocation instead.
    sieve_source = inspect.getsource(tool.sieve)
    order = "            order = names[k % len(names):] + names[:k % len(names)]"
    if sieve_source.count(order) != 1:
        raise ValueError("paired sieve window-order hook has changed")
    exec(compile(sieve_source.replace(order, order + """
            if settings.get("reverse_order"):
                order.reverse()"""), tool.__file__, "exec"), vars(tool))
    native_command = tool.command

    def guarded_command(run, tag, argv, resume, outputs=()):
        # A run can be resumed while the GPU is busy if this operation is already done.
        record = run / f"{tag}.command.json"
        if resume and record.exists():
            previous = read(record)
            if (previous["returncode"] == 0 and previous.get("complete", True)
                    and previous["argv"] == list(map(str, argv)) and (run / f"{tag}.out").exists()
                    and all(Path(p).exists() for p in outputs)):
                return
        while subprocess.call(["sh", str(root / "tests/gpu_free.sh")], env=os.environ):
            time.sleep(60)
        native_command(run, tag, argv, resume, outputs)

    tool.command = guarded_command
    for index in (1, 2):
        run = out / f"pass{index}"
        current = dict(settings)
        current["reverse_order"] = index == 2
        if not (run / "manifest.json").exists():
            tool.prepare(run, current)
        frozen = tool.check_frozen(run)
        if frozen != current or list(frozen["polys"]) != list(current["polys"]):
            raise ValueError(f"repeat settings differ for {run}")
        if not (run / "results.json").exists():
            tool.sieve(run, frozen, resume=True)
    return settings


def compare(settings):
    passes = [read(out / f"pass{i}" / "results.json") for i in (1, 2)]
    second = {(r["poly"], r["q0"]): r for r in passes[1]["rows"]}
    means = []
    timings = []
    for first in passes[0]["rows"]:
        other = second[first["poly"], first["q0"]]
        if first["order"] + other["order"] != len(settings["polys"]) - 1:
            raise ValueError(f"candidate order failed to reverse: {first['poly']}, q={first['q0']}")
        if (first["pairs"], first["primes"]) != (other["pairs"], other["primes"]):
            raise ValueError(f"special-q roots changed for {first['poly']}, q={first['q0']}")
        ms = (first["ms_per_pair"] + other["ms_per_pair"]) / 2
        yield_rate = (first["rel_per_pair"] + other["rel_per_pair"]) / 2
        means.append({**first, "ms_per_pair": ms, "rel_per_pair": yield_rate,
                      "se_rel_per_pair": max(first["se_rel_per_pair"], other["se_rel_per_pair"]),
                      "rel_per_second": yield_rate * 1000 / ms})
        timings.append(dict(poly=first["poly"], q0=first["q0"],
                            ms_per_pair=[first["ms_per_pair"], other["ms_per_pair"]],
                            yield_per_pair=[first["rel_per_pair"], other["rel_per_pair"]],
                            order=[first["order"], other["order"]]))
    summary = out / "combined"
    summary.mkdir(exist_ok=True)
    result = tool.report(summary, settings, means)
    result["caveat"] = ("Timings average two passes per window. Yield intervals use the larger cluster "
                        "standard error of the two passes at each q, treating repeats of the same "
                        "special-q as dependent. Projected yields do not remove duplicates across q.")
    result["repeat_timings"] = timings
    result["engine_commits"] = sorted({v for p in passes for v in p["engine_commits"]})
    result["verified_relations"] = sum(p["verified_relations"] for p in passes)
    tool.write_json(out / "results.json", result)
    tool.set_state(out, "complete", verified_relations=result["verified_relations"],
                   throughput_ratio=result["throughput_ratios"])


if __name__ == "__main__":
    compare(run_sieves())

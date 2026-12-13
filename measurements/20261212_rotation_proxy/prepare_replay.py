"""Build two Q-filtered pools and a separate, unfiltered C206 stopping test."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time

from audit import RUNS, parse, quality, read_json
from raw_pool import hits_path, records

OUT = RUNS / "rotation_replay"
BASE = {
    "c206": RUNS / "c206_export",
    "c217": RUNS / "as4788_pool",
}
# Freeze the counts measured by raw_pool.py and by_ad.py before replaying.
EXPECTED = {"c206": (2283006, 27076), "c217": (2199358, 25821)}
JOBS = ("c206-q001", "c217-q001", "c206-first6")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, info):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    tmp.replace(path)


def prepare(name, run):
    start = time.time()
    if name == "c206":
        source = hits_path(run)
        meta = read_json(run / "stage1/summary.json")
    else:
        source = run / "import/hits.poly"
        raw = read_json(run / "import/raw.json")
        sha = read_json(run / "checkpoints/raw.json")["outputs"]["import/hits.poly"]
        meta = dict(n=raw["n"], polynomials=raw["unique_count"], hits_sha256=sha)

    # The source for C206 is sorted separately within each leading coefficient.
    # C217 is the original deduplicated import. Never sort it by score.
    prev = b""
    ad = seen = kept = prefix = 0
    tmp = OUT / f"{name}-q001.partial"
    first6 = OUT / "c206-first6.partial"
    with tmp.open("wb") as f, (first6.open("wb") if name == "c206" else nullcontext()) as early:
        for block in records(source, meta, False):
            if name == "c206" and block == prev:
                continue
            h = parse(block.decode())
            assert h["n"] == meta["n"]
            if name == "c206":
                assert h["c5"] > ad or (h["c5"] == ad and block > prev)
                ad, prev = h["c5"], block
                if ad <= 2162160:
                    prefix += 1
                    early.write(block + b"\n\n")
            seen += 1
            if quality(h) <= 0.001:
                f.write(block + b"\n\n")
                kept += 1
    assert (seen, kept) == EXPECTED[name]
    assert read_json(run / "results/summary.json")["input_polynomials"] == seen
    inputs = {name+"-q001": (tmp, kept)}
    if name == "c206":
        assert prefix == 1814285 and ad == 2522520
        inputs["c206-first6"] = (first6, prefix)
    seconds = time.time() - start
    for job, (tmp, count) in inputs.items():
        info = dict(source=str(source.relative_to(RUNS.parent)), source_sha256=meta["hits_sha256"],
                    original=seen, count=count, input_sha256=digest(tmp), prepare_seconds=seconds)
        path = OUT / (job + ".ms")
        if (OUT / job).exists():
            old = digest(path) if path.exists() else read_json(OUT / job / "import/source.json")["sha256"]
            if old != info["input_sha256"]:
                raise ValueError(f"existing replay input changed for {job}")
        tmp.replace(path)
        save(OUT / (job + ".json"), info)
        print(job, count, "of", seen, info["input_sha256"], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable Python assertions for input validation")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, run in BASE.items():
        prepare(name, run)

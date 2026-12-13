"""Count raw hits, seed parents and depth families passing the frozen thresholds."""
import argparse
import hashlib
import lzma
from pathlib import Path
import re
import sys
import time

from audit import parse, quality, read_json
from recover import denominator, recover


def hits_path(run):
    raw = run / "stage1/hits.ms"
    return raw if raw.exists() else raw.with_suffix(".ms.xz")


def records(path, summary, follow):
    """Read a sorted stage1/hits.ms, verifying the SHA256 even when following a copy."""
    digest = hashlib.sha256()
    tail = b""
    count = 0
    with (lzma.open(path, "rb") if path.suffix == ".xz" else path.open("rb")) as f:
        while count < summary["polynomials"]:
            data = f.read(2**20)
            if not data:
                if not follow:
                    raise ValueError("incomplete hits.ms")
                time.sleep(3)
                continue
            digest.update(data)
            *rows, tail = (tail + data).split(b"\n\n")
            count += len(rows)
            yield from rows
        assert not tail and not f.read(1)
    assert count == summary["polynomials"] and digest.hexdigest() == summary["hits_sha256"]


def analyze(run, follow):
    summary = read_json(run / "stage1/summary.json")
    seed_file = run / "seeds.json"
    expected = read_json(run / "checkpoints/seeds.json")["outputs"]["seeds.json"]
    assert hashlib.sha256(seed_file.read_bytes()).hexdigest() == expected
    seeds = {s["parent"]: s["poly"] for s in read_json(seed_file) if s["content"] == 1}
    depth = {int(f.stem.split("_")[0][1:]) for f in (run / "checkpoints/depth").glob("s*.json")}
    settings = read_json(run / "selection.json")["pipeline"]
    assert len(seeds) == settings["seeds"] and len(depth) == settings["depth_seeds"]
    predicted = {tuple(sorted(recover(poly).items())): k for k, poly in seeds.items()}
    assert len(predicted) == len(seeds)
    log = (run / "logs/stream.log").read_text()
    counts = {int(a): (int(b), int(c)) for a, b, c in re.findall(
        r"unit \d+ a_d (\d+): (\d+) records, (\d+) new", log)}
    log = (run / "logs/stage1.log").read_text()
    hours = {int(a): float(b)/3600 for a, b in re.findall(r"^coeff (\d+): \d+ polys in (\S+) s", log, re.M)}
    print("ad hours records unique pass_1 pass_5 seeds seeds_1 seeds_5 depth depth_1 depth_5 match_seed match_depth".replace(" ", "\t"))
    rows = iter(records(hits_path(run), summary, follow))
    for ad, (total, unique) in counts.items():
        prev = b""
        n = tight = loose = 0
        parents = {}
        for _ in range(total):
            block = next(rows)
            if block == prev:
                continue
            assert block > prev
            prev = block
            h = parse(block.decode())
            assert h["c5"] == ad and h["n"] == summary["n"]
            n += 1
            score = quality(h)
            tight += score <= .001
            loose += score <= .005
            key = tuple(sorted(h.items()))
            if key in predicted:
                k = predicted.pop(key)
                parents[k] = (score, denominator(h) == abs(seeds[k]["c5"] // ad))
        assert n == unique
        levels, matches = [], []
        for group in (parents, parents.keys() & depth):
            levels.extend([len(group), sum(parents[k][0] <= .001 for k in group),
                           sum(parents[k][0] <= .005 for k in group)])
            matches.append(sum(parents[k][1] for k in group))
        print(ad, round(hours[ad], 4), total, n, tight, loose, *levels, *matches, sep="\t", flush=True)
    assert next(rows, None) is None and not predicted
    print("Verified SHA256, counts and all parent records", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--follow", action="store_true", help="wait for an in-progress hits.ms copy")
    args = parser.parse_args()
    analyze(args.run, args.follow)

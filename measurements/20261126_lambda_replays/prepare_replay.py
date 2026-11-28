"""Freeze an effort-50 pool and index reusable searches by exact seed-file digest."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

BUILD = Path("build/20261126-overnight")
PHASES = ("breadth", "depth", "murphy")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.preparing")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def copy_checked(source, dest, expected=None):
    actual = digest(source)
    if expected and actual != expected:
        raise ValueError(f"bad hash for {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copy2(source, dest)
    if digest(dest) != actual:
        raise ValueError(f"conflicting cache file {dest}")


def verify_record(root, record):
    for path, sha in record["outputs"].items():
        if digest(root / path) != sha:
            raise ValueError(f"{root / path} failed checkpoint verification")


def name_path(text, old, new):
    path = Path(text)
    if path.name.split(".")[0] == old and path.suffix:
        return str(path.with_name(new + path.name[len(old):]))
    return text


def key_for(run, name):
    return digest(run / "seeds" / (name + ".poly"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("caches", type=Path, nargs="*")
    parser.add_argument("--saved-breadth", action="store_true")
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    target, base = args.target, args.baseline
    ready = target / "replay/ready.json"
    if ready.exists():
        print(ready.read_text(), end="")
        return
    settings = read(base / "settings.json")
    for filename in ("settings.json", "config.json", "pipeline/top_input.ms",
                     "pipeline/resopt_output.txt", "checkpoints/resopt.json"):
        copy_checked(base / filename, target / filename)
    resopt = read(base / "checkpoints/resopt.json")
    verify_record(base, resopt)
    if resopt["signature"]["input"] != digest(base / "pipeline/top_input.ms"):
        raise ValueError(f"saved effort-50 does not come from {base / 'pipeline/top_input.ms'}")
    if (base / "checkpoints/rank.json").exists():
        copy_checked(base / "stream/e0.json", target / "stream/e0.json")
        copy_checked(base / "checkpoints/rank.json", target / "checkpoints/rank.json")
    else:
        copy_checked(base / "import/e0.json", target / "stream/e0.json")
        files = ("pipeline/top_input.ms", "stream/e0.json")
        write(target / "checkpoints/rank.json", {
            "signature": {"replay_source": str(base)},
            "outputs": {rel: digest(target / rel) for rel in files},
        })
    subprocess.run([str(BUILD / "polyselect-lambda"), "ropt", "--run-dir", target,
                    "--prepare-lambda", "--allow-other-build", "--cpu"], check=True)
    seeds = read(target / "seeds.json")
    records = {phase: defaultdict(list) for phase in PHASES}
    scores = defaultdict(list)
    base_seed_hashes = set()
    for run in (base, *args.caches):
        if read(run / "settings.json") != settings:
            raise ValueError(f"incompatible pipeline settings in {run}")
        for phase in PHASES:
            for marker in sorted((run / "checkpoints" / phase).glob("*.json")):
                old = marker.stem
                record = read(marker)
                seed_hash = record["signature"]["input"]
                if key_for(run, old) != seed_hash:
                    raise ValueError(f"{marker} points to the wrong seed")
                records[phase][seed_hash].append((run, old, record))
                if phase == "breadth" and run == base:
                    base_seed_hashes.add(seed_hash)
    if args.saved_breadth:
        score_record = read(base / "checkpoints/score_breadth.json")
        verify_record(base, score_record)
        for row in read(base / "scores/breadth.json"):
            scores[row["search"]].append(row)

    cached_scores = []
    cache_report = []
    missing_breadth = []
    for phase in PHASES:
        template = next((base / "checkpoints" / phase).glob("*.json"))
        breadth_args = tuple(name_path(arg, template.stem, "SEED")
                             for arg in read(template)["signature"]["argv"])
        for seed in seeds:
            new = seed["search"]
            seed_hash = key_for(target, new)
            for run, old, record in records[phase][seed_hash]:
                sig = record["signature"]
                if phase == "breadth" and tuple(name_path(arg, old, "SEED") for arg in sig["argv"]) != breadth_args:
                    continue
                outputs = record["outputs"]
                if all((run / f).is_file() for f in outputs):
                    for f, sha in outputs.items():
                        copy_checked(run / f, target / name_path(f, old, new), sha)
                    sig["argv"] = [name_path(arg, old, new) for arg in sig["argv"]]
                    record["outputs"] = {name_path(f, old, new): sha for f, sha in outputs.items()}
                    write(target / "checkpoints" / phase / (new + ".json"), record)
                    cache_report.append(dict(phase=phase, seed=new, source=str(run), source_seed=old))
                    break
                if args.saved_breadth and phase == "breadth" and run == base and scores[old]:
                    for row in scores[old]:
                        cached_scores.append({**row, "search": new, "parent": seed["parent"]})
                    cache_report.append(dict(phase=phase, seed=new, source=str(run), source_seed=old,
                                             score_cache=True))
                    break
            else:
                if phase == "breadth":
                    missing_breadth.append(new)
    counts = Counter(row["phase"] for row in cache_report)
    print(f"{target}: {len(seeds)} searches, {dict(counts)} cached, "
          f"{len(missing_breadth)} uncached breadth", flush=True)
    if len(missing_breadth) != args.expected:
        raise ValueError(f"expected {args.expected} uncached breadth searches: {missing_breadth}")
    if args.saved_breadth:
        write(target / "replay/saved_breadth_scores.json", cached_scores)
    write(target / "replay/cache.json", cache_report)
    write(ready, dict(source=str(base), source_effort50_sha256=digest(base / "pipeline/resopt_output.txt"),
                      weight=0.1, seed_count=len(seeds), added_searches=sum(
                          key_for(target, s["search"]) not in base_seed_hashes for s in seeds),
                      cached=dict(counts), uncached_breadth=missing_breadth,
                      lambda_binary_sha256=digest(BUILD / "polyselect-lambda"),
                      saved_breadth_scores=len(cached_scores)))


if __name__ == "__main__":
    main()

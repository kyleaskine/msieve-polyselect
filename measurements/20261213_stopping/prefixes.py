"""Prepare complete coefficient prefixes from the original stage 1 files on CPU."""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261212_rotation_proxy"))
from prepare_replay import BASE, OUT, RUNS, digest, save, read_json
from raw_pool import hits_path, records

BASE.update(c177=RUNS / "c177-6b166ea6147c6257", c178=RUNS / "as2664")
PLAN = {"c206-first5": (5, 1801800), "c177-first8": (8, 249480), "c178-first7": (7, 194040)}


def prepare(job):
    start = time.time()
    run = BASE[job.split("-")[0]]
    units, last = PLAN[job]
    path = hits_path(run)
    meta = read_json(run / "stage1/summary.json")
    ref = read_json(run / "results/summary.json")
    blocks = [(int(a), int(n), float(t)) for a, n, t in re.findall(
        r"^coeff (\d+): (\d+) polys in (\S+) s", (run / "logs/stage1.log").read_text(), re.M)]
    assert len(blocks) == meta["units_published"] and sum(n for _, n, _ in blocks) == meta["polynomials"]
    assert blocks[units-1][0] == last and ref["n"] == meta["n"]
    assert len({a for a, _, _ in blocks}) == len(blocks)
    rows = iter(records(path, meta, False))
    out = OUT / (job+".ms")
    tmp = out.with_suffix(".partial")
    seen = kept = 0
    counts = []
    with tmp.open("wb") as f:
        for i, (ad, n, seconds) in enumerate(blocks):
            prev = b""
            count = 0
            for _ in range(n):
                row = next(rows)
                if prev == row:
                    continue
                assert row > prev and b"\nc5: "+str(ad).encode()+b"\n" in row
                prev = row
                count += 1
                if i < units:
                    f.write(row+b"\n\n")
                    kept += 1
            counts.append(dict(ad=ad, records=n, unique=count, seconds=seconds))
            seen += count
    assert next(rows, None) is None and seen == ref["input_polynomials"]
    info = dict(source=str(path.relative_to(RUNS.parent)), source_sha256=meta["hits_sha256"],
                original=seen, count=kept, input_sha256=digest(tmp), prepare_seconds=time.time()-start,
                used_units=units, blocks=counts, omitted_seconds=sum(t for a,n,t in blocks[units:]))
    if (OUT / job).exists():
        assert read_json(OUT / (job+".json"))["input_sha256"] == info["input_sha256"]
    tmp.replace(out)
    save(OUT / (job+".json"), info)
    print(job, kept, "of", seen, "unique hits", info["omitted_seconds"], "s omitted", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions to validate hit files")
    OUT.mkdir(parents=True, exist_ok=True)
    for job in sys.argv[1:] or PLAN:
        prepare(job)

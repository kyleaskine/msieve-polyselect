"""Read-only rotation approximation and seed ranking audit. Run from any directory."""
import argparse
import json
import lzma
import math
import mmap
from pathlib import Path
import random
import re
import statistics
import sys

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs"
sys.path[:0] = [str(HERE.parent / d) for d in ("20261115_funnel", "20261124_proxies")]
from funnel import families, poly_key, resopt_opt_keys
from proxies import spearman

OLDER = """backups/c156 backups/c166 backups/c170 backups/c188 backups/c207
           as3366_c208_union backups/c210 c214""".split()
NEWER = """as33733380 c149-6e4bf5ac6fa32cb0 as3373380 as3270_control as1464_control
           c164-a79caad4d3406c52 as9336 c172_center c177-6b166ea6147c6257 as2664
           as1632 as2484 as1134 as4788_pool""".split()
SAMPLE_DIGITS = {149, 164, 172, 208, 214, 217}
SAMPLE_SIZE = 50000


def rotations(h, bits=64):
    """Return the two real ideal rotations or the k=0 fallback as integer ratios."""
    m, p = -h["Y0"], h["Y1"]
    a, b, c, d = (h[f"c{i}"] for i in (5, 4, 3, 2))
    A, B, C = 10*m*a + 2*p*b, 4*m*b + 2*p*c, m*c + p*d
    assert A > 0 and m > 0
    D = B*B - 4*A*C
    if D < 0:
        return [(d, m)]
    # k = (-B +/- sqrt(D))/(2A), A*r = 4*S*k + K
    S, K = 5*a*c - 2*b*b, 2*(5*a*d - b*c)
    root = math.isqrt(D << (2*bits))
    return [(((2*A*K) << bits) + 4*S*(t*root - (B << bits)), (2*A*A) << bits)
            for t in (-1, 1)]


def error(n, d, q):
    rem = q*n % d
    return q * min(rem, d-rem) / d


def approximation(n, d):
    """A minimum of q||q*r|| occurs at a continued-fraction convergent."""
    a, b, prev, q = n, d, 1, 0
    best = 1
    while b:
        t, rem = divmod(a, b)
        prev, q = q, t*q + prev
        if q > 1000:
            break
        best = min(best, error(n, d, q))
        a, b = b, rem
    return best


def quality(h):
    return min(approximation(n, d) for n, d in rotations(h))


def parse(block):
    return {k: int(v) for k, v in (s.split(": ") for s in block.strip().splitlines())}


def read_json(path):
    return json.loads(path.read_text())


def sample(run):
    """Sample uniform record numbers in the unique e0 input, without replacement."""
    stream = run / "stream/e0.log"
    directory = run / ("stream" if stream.exists() else "import")
    count = read_json(directory / "e0.json")["count"]
    wanted = set(random.Random(9).sample(range(count), SAMPLE_SIZE))
    if stream.exists():
        with stream.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for i, match in enumerate(re.finditer(b"### Input raw polynomial ", data)):
                if i in wanted:
                    start = data.find(b"# n: ", match.end())
                    end = data.find(b"# skew:", start)
                    assert match.end() < start < end
                    yield parse(data[start:end].replace(b"# ", b"").decode())
            assert i+1 == count
    else:
        path = directory / "hits.poly"
        i, rest = 0, b""
        with (path.open("rb") if path.exists() else lzma.open(path.with_suffix(".poly.xz"))) as f:
            while chunk := f.read(2**21):
                *rows, rest = (rest + chunk).split(b"\n\n")
                for row in rows:
                    if i in wanted:
                        yield parse(row.decode())
                    i += 1
            if rest.strip():
                if i in wanted:
                    yield parse(rest.decode())
                i += 1
        assert i == count


def check(h):
    """Cross-check with more precision and direct enumeration of denominators."""
    brute = min(error(n, d, q) for n, d in rotations(h, 128) for q in range(1, 1001))
    assert abs(brute - quality(h)) < 1e-14


def audit(run, with_sample):
    raw = [parse(t) for t in (run / "pipeline/top_input.ms").read_text().strip().split("\n\n")]
    n = raw[0]["n"]
    digits = len(str(n))
    index = {k: i for i, k in enumerate(resopt_opt_keys(run / "pipeline/resopt_output.txt"))}
    assert len(index) == len(raw) == 1000
    breadth = families(read_json(run / "scores/breadth.json"))
    depth = families(read_json(run / "scores/depth.json"))
    final = read_json(run / "scores/final.json")[0]
    winner = final["parent"]
    scores = list(map(quality, raw))
    hits, exp, adjusted = {}, {}, {}
    for s in read_json(run / "seeds.json"):
        if s["content"] != 1:
            continue
        v, parent = s["poly"], s["parent"]
        i = index[poly_key(v)]
        h = raw[i]
        assert v["Y1"] == h["Y1"] and v["c5"] % h["c5"] == 0
        hits[parent] = i
        exp[parent] = v["exp_E"]
        adjusted[parent] = exp[parent] + 0.1 * math.log2(abs(v["c5"] // h["c5"]))
    assert len(hits) == len(breadth) == 300 and len(depth) == 16
    assert hits.keys() == breadth.keys() and depth.keys() <= hits.keys()
    w = raw[hits[winner]]
    assert w["Y1"] == final["poly"]["Y1"] and n == final["poly"]["n"]
    for h in raw[:10] + [w]:
        check(h)
    row = dict(digits=digits, job=str(run.relative_to(RUNS)), e0_rank=hits[winner]+1,
               seed=winner, breadth_rank=1+sum(v > breadth[winner] for v in breadth.values()),
               raw_ad=w["c5"], win_proxy=f"{quality(w):.8g}", fallback=int(len(rotations(w)) == 1))
    for label, values in (("e0", scores), ("seeds", [scores[i] for i in hits.values()]),
                          ("depth", [scores[hits[p]] for p in depth])):
        for limit in (1, 5):
            row[f"{label}_{limit}"] = sum(x <= limit/1000 for x in values)
    for label, values in (("exp", exp), ("adj", adjusted)):
        order = sorted(hits, key=lambda p: (values[p], p))
        row[f"rho_{label}"] = round(spearman([-values[p] for p in hits],
                                            [breadth[p] for p in hits]), 6)
        row[f"depth_in_50_{label}"] = len(set(order[:50]).intersection(depth))
        row[f"win_rank_{label}"] = order.index(winner)+1
    if with_sample:
        rates = []
        if digits in SAMPLE_DIGITS:
            rates = [quality(h) for h in sample(run)]
            assert len(rates) == SAMPLE_SIZE
        for limit in (1, 5):
            row[f"sample_{limit}"] = sum(x <= limit/1000 for x in rates) if rates else "-"
    return n, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="also sample the six raw pools")
    args = parser.parse_args()
    rows = dict(audit(RUNS / job, args.sample) for job in OLDER + NEWER)
    assert len(rows) == len(OLDER) + len(NEWER)
    print(*next(iter(rows.values())), sep="\t")
    for n, row in sorted(rows.items()):
        print(*row.values(), sep="\t")
    for names in (NEWER, OLDER + NEWER):
        subset = [r for r in rows.values() if r["job"] in names]
        print(len(subset), "jobs", file=sys.stderr)
        for key in ("rho_exp", "rho_adj", "depth_in_50_exp", "depth_in_50_adj", "depth_1", "depth_5"):
            aggregate = statistics.median if key.startswith("rho") else sum
            print(key, aggregate(r[key] for r in subset), file=sys.stderr)


if __name__ == "__main__":
    main()

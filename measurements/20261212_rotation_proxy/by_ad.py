"""Check whether approximation quality distinguishes C217 leading coefficients."""
import collections
import itertools
import re

from audit import RUNS, parse, quality, read_json

run = RUNS / "as4788_pool" / "import"
times = {}
for name in ("as4788", "as4788_local", "as4788_x17"):
    log = (RUNS / name / "logs/stage1.log").read_text()
    for ad, seconds in re.findall(r"^coeff (\d+): \d+ polys in (\S+) s", log, re.M):
        times[int(ad)] = ("5080" if name == "as4788" else "5070", float(seconds)/3600)

with (run / "e0_rank.txt").open() as f:
    rank = {int(s): i for i, s in enumerate(itertools.islice(f, 10000), 1)}
rows = collections.defaultdict(collections.Counter)
with (run / "hits.poly").open("rb") as f:
    for i, first in enumerate(f, 1):
        h = parse((first + b"".join(itertools.islice(f, 9))).decode())
        score = quality(h)
        row = rows[h["c5"]]
        row["hits"] += 1
        row["pass"] += score <= 0.001
        row["loose"] += score <= 0.005
        row["best1k"] += rank.get(i, 10001) <= 1000
        row["best10k"] += i in rank
        row["pass1k"] += rank.get(i, 10001) <= 1000 and score <= 0.001
assert i == read_json(run / "e0.json")["count"]
assert sum(row["pass1k"] for row in rows.values()) == 583
print("a_d gpu hours unique pass_1 pass_5 top1k top10k pass_1_pct top1k_per_hour".replace(" ", "\t"))
for ad, row in sorted(rows.items()):
    gpu, hours = times[ad]
    print(ad, gpu, round(hours, 2), row["hits"], row["pass"], row["loose"], row["best1k"],
          row["best10k"], round(100*row["pass"]/row["hits"], 4), round(row["best1k"]/hours, 2),
          sep="\t")

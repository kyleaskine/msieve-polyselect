import csv, re, sys, collections

def kname(k):
    m = re.search(r"(k_trans_pp\d+_(?:r\d+|short))<([^>]*)>", k)
    if m:
        return "%s<%s>" % (m.group(1), m.group(2).replace(" ", ""))
    if "k_trans" in k:
        return re.search(r"(k_trans_\w+)", k).group(1)
    if "cub::" in k or "thrust" in k or "radix_sort::" in k or "reduce::" in k:
        return "cub/thrust (sort, scan, reduce)"
    m2 = re.search(r"(\w+_kernel)", k)
    return m2.group(1) if m2 else k[:44]

def load(path):
    dur, cnt, occ = collections.Counter(), collections.Counter(), collections.Counter()
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return None
    for i, l in enumerate(lines):
        if l.startswith('"ID"'):
            lines = lines[i:]
            break
    else:
        return None
    for r in csv.DictReader(lines):
        k, mn, v = r.get("Kernel Name") or "", r.get("Metric Name") or "", r.get("Metric Value") or ""
        try:
            x = float(v.replace(",", ""))
        except ValueError:
            continue
        n = kname(k)
        if "gpu__time_duration" in mn:
            dur[n] += x
            cnt[n] += 1
        elif "warps_active" in mn:
            occ[n] += x
            occ[n + "\0n"] += 1
    return dur, cnt, occ

work = sys.argv[1]
arms = {}
for arm in ("old", "new"):
    r = load("build/ncu/%s_%s.csv" % (work, arm))
    if r:
        arms[arm] = r
if len(arms) < 2:
    sys.exit("%s: missing an arm" % work)

print("\n=== %s: per-kernel GPU time, same launch window both arms ===" % work)
print("%-40s %10s %10s %9s %7s %7s" % ("kernel", "old (ms)", "new (ms)", "speedup", "occ %", "n"))
keys = set(arms["old"][0]) | set(arms["new"][0])
tr = {"old": 0.0, "new": 0.0}
for k in sorted(keys, key=lambda x: -(arms["new"][0].get(x, 0) + arms["old"][0].get(x, 0))):
    o, n = arms["old"][0].get(k, 0) / 1e6, arms["new"][0].get(k, 0) / 1e6
    sp = ("%8.2fx" % (o / n)) if n > 0 and o > 0 else "       -"
    oc = arms["new"][2]
    om = oc[k] / oc[k + "\0n"] if oc.get(k + "\0n") else 0
    print("%-40s %10.2f %10.2f %9s %7s %7d" % (k, o, n, sp, ("%.1f" % om) if om else "-",
                                               arms["new"][1].get(k, 0)))
    if "k_trans" in k:
        tr["old"] += o
        tr["new"] += n
ao = sum(arms["old"][0].values()) / 1e6
an = sum(arms["new"][0].values()) / 1e6
print("-" * 88)
print("%-40s %10.2f %10.2f %8.2fx" % ("transform kernels, all", tr["old"], tr["new"],
                                      tr["old"] / tr["new"] if tr["new"] else 0))
print("%-40s %10.2f %10.2f %8.2fx" % ("all profiled kernels", ao, an, ao / an if an else 0))
print("transform share: old %.1f%%, new %.1f%%" % (100 * tr["old"] / ao, 100 * tr["new"] / an))
# the engine kernels are untouched by this change: they are the run-to-run control
ctl_o = sum(v / 1e6 for k, v in arms["old"][0].items() if "k_trans" not in k)
ctl_n = sum(v / 1e6 for k, v in arms["new"][0].items() if "k_trans" not in k)
print("control (untouched engine kernels): old %.2f ms, new %.2f ms -> %.3fx (1.000x means clocks matched)"
      % (ctl_o, ctl_n, ctl_o / ctl_n if ctl_n else 0))
print("old occupancy of transform kernels:")
oc = arms["old"][2]
for k in sorted(arms["old"][0]):
    if "k_trans" in k and oc.get(k + "\0n"):
        print("  %-38s %.1f%%" % (k, oc[k] / oc[k + "\0n"]))
print("new occupancy of transform kernels:")
oc = arms["new"][2]
for k in sorted(arms["new"][0]):
    if "k_trans" in k and oc.get(k + "\0n"):
        print("  %-38s %.1f%%" % (k, oc[k] / oc[k + "\0n"]))

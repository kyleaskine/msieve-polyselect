#!/bin/sh
# Equal-Stage-1-time finalist quality check via production `polyselect import` + `polyselect ropt`.
#
#   sh measurements/20261227_pscale_sweep/run_finalists.sh c170|c208 [arm...]
#
# Subsamples each arm's hits.ms uniformly to the minimum Stage 1 wall time across the
# selected arms (equal Stage 1 GPU time budget), then runs identical import + ropt settings
# (same params/lattice/qband/seeds/budget) and prints each arm's best finalist scores.
set -e
cd "$(dirname "$0")/../.." || exit 1

target=${1:?usage: run_finalists.sh c170|c208 [arm...]}
shift
arms=${*:-"m64_s2.4 m64_s6.0 m48_s6.0 m32_s6.0"}

W=build/pscale_sweep
D="$W/$target"
FDIR="$D/finalists"
mkdir -p "$FDIR"

case "$target" in
    c170)
        params="job:30,31,14,25000000"
        lattice="14,8192"
        qband="25000000,105000000,7"
        ;;
    c208|c208_full)
        params="job:33,34,16,80000000"
        lattice="16,32768"
        qband="80000000,500000000,7"
        ;;
    *)
        echo "run_finalists: unknown target '$target'" >&2
        exit 1
        ;;
esac

# Build equal-Stage-1-time subsampled hits.ms for each arm
python3 - "$D" "$FDIR" $arms << 'PYEOF'
import os, re, sys
base, fdir = sys.argv[1], sys.argv[2]
arms = sys.argv[3:]
info = {}
for tag in arms:
    log = open(f"{base}/{tag}/logs/stage1.log").read()
    s1 = float(re.search(r"polys in ([0-9.]+) s", log).group(1))
    polys, cur = [], []
    for line in open(f"{base}/{tag}/stage1/hits.ms"):
        if line.startswith("n: "):
            if cur: polys.append("".join(cur))
            cur = [line]
        elif line.strip():
            cur.append(line)
    if cur: polys.append("".join(cur))
    info[tag] = (s1, polys)

min_s1 = min(v[0] for v in info.values())
print(f"Equal Stage 1 time budget = {min_s1:.2f} s")
for tag in arms:
    s1, polys = info[tag]
    k = max(1, int(round(len(polys) * min_s1 / s1)))
    step = len(polys) / k
    sub = [polys[int(i * step)] for i in range(k)]
    out_p = os.path.join(fdir, f"{tag}_eq.ms")
    with open(out_p, "w") as f:
        for p in sub:
            f.write(p + "\n")
    print(f"  {tag}: {len(polys)} total in {s1:.1f}s -> {len(sub)} eq-time polys written to {out_p}")
PYEOF

gpu_wait() {
    tries=0
    until sh tests/gpu_free.sh > /dev/null; do
        tries=$((tries + 1))
        [ "$tries" -lt 60 ] || { sh tests/gpu_free.sh; return 1; }
        sleep 5
    done
}

for tag in $arms; do
    rd="$FDIR/$tag"
    rm -rf "$rd" "$rd.import.out" "$rd.ropt.out"
    gpu_wait
    build/polyselect import --run-dir "$rd" --input "$FDIR/${tag}_eq.ms" --policy canonical-v1 --dev 0 \
        > "$rd.import.out" 2>&1
    gpu_wait
    build/polyselect ropt --run-dir "$rd" --params "$params" --lattice "$lattice" --qband "$qband" \
        --extract 200 --resopt-effort 50 --seeds 32 --budget 0.5 \
        --maxcells 20000000000 --depth-maxcells 200000000000 \
        --depth-seeds 8 --murphy-seeds 2 --rerank 2048 --keep 64 --score-top 16 --finalists 16 \
        --workers 1 --dev 0 > "$rd.ropt.out" 2>&1
    best=$(head -n 2 "$rd/results/best.poly" | tr '\n' ' ')
    echo "[$target finalist] $tag: $best"
done

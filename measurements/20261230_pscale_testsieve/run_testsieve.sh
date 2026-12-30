#!/bin/sh
# End-to-end test-sieve comparison of m64_s2.4 (msieve default) vs m48_s6.0 using
# production build/polyselect (--p-max-mult / --p-scale) and ~/code/cuda-sieve/bench/testsieve.sh.
#
#   sh measurements/20261230_pscale_testsieve/run_testsieve.sh [c170|c208]
#
# Method:
#   1. Run production `polyselect stage1` on a fixed multi-coefficient + q window for both
#      arms (m64_s2.4 and m48_s6.0), gating every GPU run with tests/gpu_free.sh.
#   2. Subsample the slower arm's hits uniformly to match the faster arm's Stage 1 wall
#      time (strictly equal Stage 1 GPU time budget).
#   3. Run identical production `polyselect import` + `polyselect ropt` on both equal-time
#      pools to obtain each arm's winner (`results/best.poly`).
#   4. Write both winners with ONE identical set of fixed siever bounds (no --auto
#      per arm, avoiding retuning confounds as in measurements/20261223_murphye_elasticity/)
#      and sieve both via ~/code/cuda-sieve/bench/testsieve.sh.
#
# Work files go in build/pscale_testsieve/<target>/.
set -eu
cd "$(dirname "$0")/../.." || exit 1

target=${1:-c170}
bin=build/polyselect
work=build/pscale_testsieve/$target
bench=${BENCH:-$HOME/code/cuda-sieve/bench}
gate=$PWD/tests/gpu_free.sh
settle=25

[ -x "$bin" ] || { echo "run_testsieve: build first with make -j" >&2; exit 1; }
mkdir -p "$work"

case "$target" in
    c170)
        n=10061998928089051737717523459603835859147239709826695052539993966520210692775710757259761210379478956310452268918039368493576144922240373619642972248534990243048041803173
        printf '15120\n30240\n45360\n60480\n' > "$work/coeffs.txt"
        qmin=100000000
        qmax=140000000
        params="job:30,31,14,25000000"
        lattice="14,8192"
        qband="25000000,105000000,7"
        # Fixed C170 siever parameters (held identical across both arms)
        rlim=28000000; alim=40000000; lpbr=30; lpba=31; mfbr=58; mfba=62
        ts_qmin=25; ts_qmax=105; ts_points=5; ts_width=50000; ts_target=120; ts_geom="14,8192"; ts_extra="--region 14"
        ;;
    c208)
        n=1991979465818281600729772904112164050259923915688976657421881215882651768187880988247353946968897309297043932926120829163302830265532734505542550001985183019017300829357915414016745088424005327578745897580143
        printf '360360\n720720\n' > "$work/coeffs.txt"
        qmin=1000000000
        qmax=1050000000
        params="job:33,34,16,80000000"
        lattice="16,32768"
        qband="80000000,500000000,7"
        # Fixed C208 siever parameters (matching runs/as3366_testsieve/manifest.json; held identical across both arms)
        rlim=200000000; alim=300000000; lpbr=33; lpba=34; mfbr=64; mfba=96
        ts_qmin=80; ts_qmax=500; ts_points=5; ts_width=10000; ts_target=400; ts_geom="16,32768"; ts_extra=""
        ;;
    *)
        echo "run_testsieve: unknown target '$target' (expected c170 or c208)" >&2
        exit 1
        ;;
esac

gpu_wait() {
    tries=0
    until sh "$gate" > /dev/null; do
        tries=$((tries + 1))
        [ "$tries" -lt 60 ] || { sh "$gate"; return 1; }
        sleep 5
    done
}

# 1. Stage 1 for both arms (resumable across interruptions; skips only once hits.ms exists)
for spec in "m64_s2.4:64:2.4" "m48_s6.0:48:6.0"; do
    IFS=: read -r tag mult scale <<EOF
$spec
EOF
    rd="$work/s1_$tag"
    if [ -s "$rd/stage1/hits.ms" ]; then
        echo "[$target] $tag stage1 exists, skipping"
        continue
    fi
    load1=$(cut -d' ' -f1 /proc/loadavg)
    if [ -f "$rd/stage1/settings.json" ]; then
        gpu_wait && "$bin" stage1 --run-dir "$rd" --dev 0 >> "$work/s1_${tag}.out" 2>&1
    else
        gpu_wait && "$bin" stage1 --run-dir "$rd" --dev 0 --n "$n" --coeff-list "$work/coeffs.txt" \
            --qmin "$qmin" --qmax "$qmax" --p-max-mult "$mult" --p-scale "$scale" \
            > "$work/s1_${tag}.out" 2>&1
    fi
    echo "[$target] $tag stage1 done (start load $load1)"
done

# 2. Equalize Stage 1 GPU time by uniform stride across each arm's hits.ms
python3 - "$work" << 'PYEOF'
import os, re, sys
work = sys.argv[1]
arms = ["m64_s2.4", "m48_s6.0"]
info = {}
for tag in arms:
    log_path = f"{work}/s1_{tag}/logs/stage1.log"
    log = open(log_path).read()
    secs = sum(float(m.group(1)) for m in re.finditer(r"polys in ([0-9.]+) s;", log))
    if secs <= 0:
        sys.exit(f"run_testsieve: {tag}: no positive Stage 1 timing found in {log_path}")
    polys, cur = [], []
    for line in open(f"{work}/s1_{tag}/stage1/hits.ms"):
        if line.startswith("n: "):
            if cur: polys.append("".join(cur))
            cur = [line]
        elif line.strip():
            cur.append(line)
    if cur: polys.append("".join(cur))
    if not polys:
        sys.exit(f"run_testsieve: {tag}: zero polynomials in hits.ms")
    info[tag] = (secs, polys)

min_s = min(v[0] for v in info.values())
print(f"Equal Stage 1 budget = {min_s:.2f} s")
for tag in arms:
    secs, polys = info[tag]
    k = max(1, int(round(len(polys) * min_s / secs)))
    step = len(polys) / k
    out_ms = os.path.join(work, f"{tag}_eq.ms")
    with open(out_ms, "w") as fh:
        for i in range(k):
            fh.write(polys[int(i * step)] + "\n")
    print(f"  {tag}: {len(polys)} polys in {secs:.1f}s -> {k} equal-time polys")
PYEOF

# 3. Identical import + ropt on both equal-time pools (resumable across interruptions)
for tag in m64_s2.4 m48_s6.0; do
    rd="$work/pipe_$tag"
    if [ -s "$rd/results/best.poly" ]; then
        echo "[$target] $tag pipeline exists, skipping"
        continue
    fi
    gpu_wait && "$bin" import --run-dir "$rd" --input "$work/${tag}_eq.ms" --policy canonical-v1 --dev 0 \
        >> "$work/import_${tag}.out" 2>&1
    gpu_wait && "$bin" ropt --run-dir "$rd" --params "$params" --lattice "$lattice" --qband "$qband" \
        --extract 400 --resopt-effort 50 --seeds 64 --budget 0.5 \
        --maxcells 20000000000 --depth-maxcells 200000000000 \
        --depth-seeds 8 --murphy-seeds 4 --rerank 2048 --keep 64 --score-top 16 --finalists 16 \
        --workers 1 --dev 0 >> "$work/ropt_${tag}.out" 2>&1
    echo "[$target] $tag winner: $(head -n 1 "$rd/results/best.poly")"
done

# 4. Build identical-parameter .job files and run testsieve.sh
for tag in m64_s2.4 m48_s6.0; do
    poly="$work/pipe_$tag/results/best.poly"
    job="$PWD/$work/${tag}.job"
    {
        cat "$poly"
        printf 'rlim: %s\nalim: %s\nlpbr: %s\nlpba: %s\nmfbr: %s\nmfba: %s\nlss: 0\n' \
            "$rlim" "$alim" "$lpbr" "$lpba" "$mfbr" "$mfba"
    } > "$job"
done

[ -x "$bench/testsieve.sh" ] || { echo "run_testsieve: $bench/testsieve.sh not found; .job files ready in $work" >&2; exit 1; }
for tag in m64_s2.4 m48_s6.0; do
    job="$PWD/$work/${tag}.job"
    out="$PWD/$work/${tag}.testsieve.out"
    [ -s "$out" ] && { echo "[$target] $tag testsieve exists, skipping"; continue; }
    sleep "$settle"
    sh "$gate" && (cd "$bench" && if [ -n "$ts_extra" ]; then
        nice -n 19 ./testsieve.sh --poly "$job" \
            --qmin "$ts_qmin" --qmax "$ts_qmax" --points "$ts_points" --width "$ts_width" \
            --target-rels "$ts_target" --geom "$ts_geom" --extra "$ts_extra"
    else
        nice -n 19 ./testsieve.sh --poly "$job" \
            --qmin "$ts_qmin" --qmax "$ts_qmax" --points "$ts_points" --width "$ts_width" \
            --target-rels "$ts_target" --geom "$ts_geom"
    fi) > "$out" 2>&1
    echo "[$target] $tag testsieve:"
    tail -n 6 "$out"
done

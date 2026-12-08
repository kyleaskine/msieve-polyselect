#!/bin/sh
# M4 gate for the driver, against the reference run directories (needs fixtures/large):
# for each run, `polyselect import --stock-sopt` of its inputs/source.raw, then `polyselect ropt` with
# its params, lattice and q band (settings.json) and the reference's other settings, on
# the GPU at nice 19. Byte for byte:
#   results/best.poly (after its two-line msieve-style comment, which the reference
#     driver didn't write) and finalists.poly
#   summary.json's canonical keys: n, input_polynomials, searches, objective, winner,
#     finalists, final_scoring, partial_murphy_searches (the rest names paths and
#     settings), and "policy" must be legacy-v1
#   every step's outputs, to say where a difference starts: the deduplicated input, the
#     e0 and resopt pairs (against the reference's after its first line, which names
#     s23_sopt; this program writes that line to the step's log), the top 1000, the
#     seeds and seeds.json, every breadth, depth and murphy output and pool, and every
#     score step's pool, table and ranked rows
# and every sopt step and root optimization ran on the GPU (their logs).
#
#   sh tests/gate_driver.sh [RUN...]      (default: c188 c194)
#
# Run directories go to WORK (default build/gate_driver_stock) and are kept, so a rerun
# resumes them (delete one to start it again). FORCE_GPU=1 skips the idle-GPU check.
# ALLOW_OTHER_BUILD=1 lets a rebuilt binary resume them (--allow-other-build), for
# development only: the gate proper starts from empty run directories. BIN selects the
# build.
cd "$(dirname "$0")/.." || exit 1
bin=${BIN:-build/polyselect}
work=${WORK:-build/gate_driver_stock}
runs=${*:-c188 c194}
mkdir -p "$work"
fail=0
other_build=
[ "${ALLOW_OTHER_BUILD:-}" = 1 ] && other_build=--allow-other-build

# the value of "key" in a reference settings.json (a string)
setting() {
    sed -n "s/^  \"$2\": \"\(.*\)\",\{0,1\}$/\1/p" "$1"
}

# a top-level key's section of a summary.json, its trailing comma removed
section() {
    awk -v key="$2" '
        /^  "[^"]*": / { k = $0; sub(/^  "/, "", k); sub(/": .*/, "", k); on = (k == key) }
        /^}$/ { on = 0 }
        on { print }' "$1" | sed '$ s/,$//'
}

# best.poly and finalists.poly are written for msieve (since 2026-12-02): each block's
# skew right after n, and f negated when its leading coefficient is negative. The reference
# driver wrote the skew last and kept the sign. This puts a block in one form for comparing:
# skew last, leading coefficient positive. Both sides go through it.
canonical() {
    awk 'function flush(   i, k, top, neg, key, v) {
             top = -1
             for (i = 1; i <= nl; i++)
                 if (L[i] ~ /^c[0-9]+:/) {
                     k = substr(L[i], 2) + 0
                     if (k > top) { top = k; neg = (L[i] ~ /^c[0-9]+: *-/) }
                 }
             for (i = 1; i <= nl; i++) {
                 if (neg && L[i] ~ /^c[0-9]+:/) {
                     key = L[i]; sub(/:.*/, "", key)
                     v = L[i]; sub(/^c[0-9]+: */, "", v)
                     if (v ~ /^-/) v = substr(v, 2); else if (v != "0") v = "-" v
                     print key ": " v
                 } else
                     print L[i]
             }
             if (s != "") print s
             nl = 0; s = ""
         }
         /^skew:/ { s = $0; next }
         /^$/ { flush(); print; next }
         { L[++nl] = $0 }
         END { flush() }'
}

same() {
    if cmp -s "$1" "$2"; then
        return 0
    fi
    echo "gate_driver: $run: $3 differs ($1, $2)"
    fail=$((fail + 1))
    return 1
}

for run in $runs; do
    ref=fixtures/large/$run
    dir=$work/$run
    params=$(setting "$ref/settings.json" params)
    lattice=$(setting "$ref/settings.json" lattice)
    qband=$(setting "$ref/settings.json" qband)
    if [ -z "$params" ] || [ ! -f "$ref/inputs/source.raw" ]; then
        echo "gate_driver: $run: no reference settings or input"
        fail=$((fail + 1))
        continue
    fi
    if ! FORCE_GPU=${FORCE_GPU:-} sh tests/gpu_free.sh; then
        echo "gate_driver: $run: the GPU is busy; stopped"
        exit 1
    fi
    start=$(date +%s)
    # shellcheck disable=SC2086
    if ! nice -n 19 "$bin" import --run-dir "$dir" --input "$ref/inputs/source.raw" --stock-sopt --sopt-threads 8 $other_build \
        > "$work/$run.import.out" 2>&1; then
        echo "gate_driver: $run: import failed; see $work/$run.import.out"
        fail=$((fail + 1))
        continue
    fi
    mid=$(date +%s)
    lattice_args=
    [ -n "$lattice" ] && lattice_args="--lattice $lattice --qband $qband"
    # shellcheck disable=SC2086
    if ! nice -n 19 "$bin" ropt --run-dir "$dir" --params "$params" $lattice_args --workers 2 --ropt-threads 2 \
        --sopt-threads 8 --score-threads 8 $other_build > "$work/$run.ropt.out" 2>&1; then
        echo "gate_driver: $run: ropt failed; see $work/$run.ropt.out"
        fail=$((fail + 1))
        continue
    fi
    end=$(date +%s)
    echo "gate_driver: $run: import $((mid - start)) s, ropt $((end - mid)) s wall (resumed steps count as 0)"

    before=$fail
    same "$dir/import/hits.poly" "$ref/preprocess/msieve.dat.deduped.ms" "the deduplicated input"
    same "$dir/import/raw.json" "$ref/preprocess/raw.json" "raw.json"
    tail -n +2 "$ref/preprocess/cado_sopt_unsorted.txt" > "$work/$run.e0.ref"
    same "$dir/import/e0.txt" "$work/$run.e0.ref" "the e0 pairs"
    rm -f "$work/$run.e0.ref"
    same "$dir/pipeline/top_input.ms" "$ref/pipeline/top_input.ms" "the top inputs"
    tail -n +2 "$ref/pipeline/resopt_output.txt" > "$work/$run.resopt.ref"
    same "$dir/pipeline/resopt_output.txt" "$work/$run.resopt.ref" "the resopt pairs"
    rm -f "$work/$run.resopt.ref"
    same "$dir/seeds.json" "$ref/seeds.json" "seeds.json"
    for phase in seeds breadth depth murphy; do
        mine=$(cd "$dir/$phase" && ls | LC_ALL=C sort | tr '\n' ' ')
        theirs=$(cd "$ref/$phase" && ls | LC_ALL=C sort | tr '\n' ' ')
        if [ "$mine" != "$theirs" ]; then
            echo "gate_driver: $run: $phase/ holds other files than the reference's"
            fail=$((fail + 1))
            continue
        fi
        n=0
        for f in "$ref/$phase"/*; do
            same "$dir/$phase/$(basename "$f")" "$f" "$phase/$(basename "$f")" || break
            n=$((n + 1))
        done
        echo "gate_driver: $run: $phase: $n files"
    done
    for f in "$ref"/scores/*.poly "$ref"/scores/*.tsv "$ref"/scores/*.json; do
        same "$dir/scores/$(basename "$f")" "$f" "scores/$(basename "$f")"
    done
    # best.poly less its two-line opening comment, which the reference driver didn't write
    if [ "$(head -n 2 "$dir/results/best.poly" | grep -c '^# ')" -ne 2 ]; then
        echo "gate_driver: $run: best.poly doesn't open with its two comment lines"
        fail=$((fail + 1))
    fi
    tail -n +3 "$dir/results/best.poly" | canonical > "$work/$run.best"
    canonical < "$ref/results/best.poly" > "$work/$run.best.ref"
    same "$work/$run.best" "$work/$run.best.ref" "best.poly"
    canonical < "$dir/results/finalists.poly" > "$work/$run.finalists"
    canonical < "$ref/results/finalists.poly" > "$work/$run.finalists.ref"
    same "$work/$run.finalists" "$work/$run.finalists.ref" "finalists.poly"
    rm -f "$work/$run.best.ref" "$work/$run.finalists" "$work/$run.finalists.ref"
    for key in n input_polynomials searches objective winner finalists final_scoring partial_murphy_searches; do
        section "$dir/results/summary.json" "$key" > "$work/$run.mine"
        section "$ref/results/summary.json" "$key" > "$work/$run.ref"
        if [ ! -s "$work/$run.mine" ]; then
            echo "gate_driver: $run: summary.json has no \"$key\""
            fail=$((fail + 1))
        else
            same "$work/$run.mine" "$work/$run.ref" "summary.json \"$key\""
        fi
    done
    rm -f "$work/$run.mine" "$work/$run.ref"
    if ! grep -q '^  "policy": "legacy-v1",$' "$dir/results/summary.json"; then
        echo "gate_driver: $run: summary.json doesn't name the legacy-v1 policy"
        fail=$((fail + 1))
    fi

    # where it ran: both sopt steps on the device, every search's sieve (breadth, depth),
    # refinement and MurphyE stage (murphy) too, nothing redone on the host
    for log in "$dir/logs/sopt_e0.log" "$dir/logs/resopt.log"; do
        if ! grep -q 'using stock rotation candidates' "$log"; then
            echo "gate_driver: $run: $log: missing stock sopt mode"
            fail=$((fail + 1))
        fi
        if ! grep -q 'device log verified against host' "$log"; then
            echo "gate_driver: $run: $log: not on the GPU"
            fail=$((fail + 1))
        fi
    done
    for phase in breadth depth murphy; do
        jobs=$(ls "$dir/logs/$phase"/*.log | wc -l)
        gpu=$(grep -l 'device log verified$' "$dir/logs/$phase"/*.log | wc -l)
        ref_gpu=$(grep -l '^# refinement GPU:' "$dir/logs/$phase"/*.log | wc -l)
        case $phase in
            murphy) part=$(grep -l '^# MurphyE GPU: [0-9]* cells' "$dir/logs/$phase"/*.log | wc -l) ;;
            *) part=$(grep -l 'cells/s, GPU)' "$dir/logs/$phase"/*.log | wc -l) ;;
        esac
        if [ "$gpu" -ne "$jobs" ] || [ "$ref_gpu" -ne "$jobs" ] || [ "$part" -ne "$jobs" ] ||
            grep -q 'redone on the host' "$dir/logs/$phase"/*.log; then
            echo "gate_driver: $run: $phase: not every job ran on the GPU ($gpu sessions, $ref_gpu refinements," \
                "$part sieves or MurphyE stages, of $jobs)"
            fail=$((fail + 1))
        fi
    done
    [ "$fail" -eq "$before" ] && echo "gate_driver: $run: identical to the reference, every step on the GPU"
done
echo "gate_driver: $fail failure(s)"
[ "$fail" -eq 0 ]

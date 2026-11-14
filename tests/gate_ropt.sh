#!/bin/sh
# M3 gate for root optimization, byte for byte against the reference run directories
# (needs fixtures/large):
#   replay   each breadth and depth search's saved pool (-pool-in) through the
#            refinement: its output must be the run's breadth/ or depth/ .poly
#   breadth  every seed of the run's breadth step, searched in full (-maxcells 2e11):
#            its pool and its output must be the run's
#   depth    the same for the depth step's seeds (-maxcells 6e12)
#   murphy   the murphy step: the run's depth pools replayed with -murphy and the job's
#            Bf, Bg and area: the output must be the run's murphy/ .poly
#
#   sh tests/gate_ropt.sh [STEP...]        (default: replay breadth depth murphy)
#
# RUNS (default "c188 c194") picks the runs, SEEDS=N only the first N seeds of each step.
# ROPT_PATH=gpu (the default) checks before each step that the GPU is free
# (tests/gpu_free.sh), and after it that every job ran on the GPU (its sieve, refinement
# and MurphyE stage: the CPU gives the same breadth, depth and replay results, so
# identical files alone don't show it); ROPT_PATH=cpu runs everything with -cpu, which gives the same
# breadth and depth results but takes hours per search, and different murphy results
# (MurphyE on the GPU differs from the host's in the last bits), so murphy is skipped.
# Jobs run as `polyselect ropt-search -batch`, at nice 19 with 2 threads each, as the
# reference ran them. BIN selects the build.
cd "$(dirname "$0")/.." || exit 1
bin=${BIN:-build/polyselect}
build=$(dirname "$bin")
runs=${RUNS:-c188 c194}
steps=${*:-replay breadth depth murphy}
seeds=${SEEDS:-0}
path=${ROPT_PATH:-gpu}
case $path in
    gpu) path_flag= ;;
    cpu) path_flag=-cpu ;;
    *) echo "gate_ropt: ROPT_PATH must be gpu or cpu"; exit 2 ;;
esac
common='-budget	3.0	-aw	1.3	-rerank	4096	-top	3	-refine	200	-t	2	-launch	30	-maxlines	1000	-umax	20000'
fail=0
# the value after option $2 in the reference job log $1 (one JSON array element per line)
json_arg() {
    awk -v opt="\"$2\"," 'found { gsub(/[ ",]/, ""); print; exit } $1 == opt { found = 1 }' "$1"
}
# on the GPU path: the step's log $1 shows the GPU session, and each of its $3 jobs ran
# its refinement, sieve (breadth, depth) and MurphyE (murphy, with no host redo) on it
ran_on_gpu() {
    [ "$path" = gpu ] || return 0
    n_ref=$(grep -c '^# refinement GPU:' "$1")
    n_sieve=$(grep -c 'cells/s, GPU)' "$1")
    n_murphy=$(grep -c '^# MurphyE GPU: [0-9]* cells' "$1")
    want_sieve=0 want_murphy=0
    case $2 in breadth|depth) want_sieve=$3 ;; murphy) want_murphy=$3 ;; esac
    if grep -q 'device log verified' "$1" && [ "$n_ref" -eq "$3" ] && [ "$n_sieve" -eq "$want_sieve" ] &&
        [ "$n_murphy" -eq "$want_murphy" ] && ! grep -q 'redone on the host' "$1"; then
        return 0
    fi
    echo "gate_ropt: $1: not every job ran on the GPU ($n_ref of $3 refinements, $n_sieve sieves, $n_murphy MurphyE stages)"
    return 1
}
# the seeds of a step: the names of the run's outputs there, at most SEEDS of them
step_seeds() {
    for f in "$1"/*.poly; do basename "$f" .poly; done | if [ "$seeds" -gt 0 ]; then head -n "$seeds"; else cat; fi
}
for run in $runs; do
    F=fixtures/large/$run
    W=$build/gate_ropt_$path/$run
    for step in $steps; do
        start=$(date +%s)
        if [ "$path" = gpu ]; then sh tests/gpu_free.sh || { fail=1; break 2; }; fi
        if [ "$path" = cpu ] && [ "$step" = murphy ]; then
            echo "gate_ropt: $run murphy: skipped on the CPU (MurphyE differs from the GPU's in the last bits)"
            continue
        fi
        mkdir -p "$W/$step"
        manifest=$W/$step.batch
        echo "POLYSELECT_ROPT_BATCH 1" > "$manifest"
        case $step in
        replay)
            mkdir -p "$W/replay/breadth" "$W/replay/depth"
            for s2 in breadth depth; do
                cells=$([ $s2 = breadth ] && echo 200000000000.0 || echo 6000000000000.0)
                for s in $(step_seeds "$F/$s2"); do
                    printf -- '-poly\t%s\t%s\t-maxcells\t%s\t-out\t%s\t-pool-in\t%s\n' "$F/seeds/$s.poly" "$common" \
                        "$cells" "$W/replay/$s2/$s.poly" "$F/$s2/$s.pool" >> "$manifest"
                done
            done ;;
        breadth|depth)
            cells=$([ $step = breadth ] && echo 200000000000.0 || echo 6000000000000.0)
            for s in $(step_seeds "$F/$step"); do
                printf -- '-poly\t%s\t%s\t-maxcells\t%s\t-out\t%s\t-pool-out\t%s\n' "$F/seeds/$s.poly" "$common" \
                    "$cells" "$W/$step/$s.poly" "$W/$step/$s.pool" >> "$manifest"
            done ;;
        murphy)
            for s in $(step_seeds "$F/murphy"); do
                log=$F/logs/murphy/$s.json
                printf -- '-poly\t%s\t%s\t-maxcells\t6000000000000.0\t-out\t%s\t-pool-in\t%s' "$F/seeds/$s.poly" \
                    "$common" "$W/murphy/$s.poly" "$F/depth/$s.pool" >> "$manifest"
                for o in -Bf -Bg -area -murphy-points -murphy-eval-points -maxeval; do
                    printf '\t%s\t%s' "$o" "$(json_arg "$log" "$o")" >> "$manifest"
                done
                printf '\t-murphy\n' >> "$manifest"
            done ;;
        *)
            echo "gate_ropt: unknown step $step"
            fail=1
            continue ;;
        esac
        jobs=$(($(wc -l < "$manifest") - 1))
        nice -n 19 "$bin" ropt-search -batch "$manifest" $path_flag > "$W/$step.log" 2> "$W/$step.err"
        rc=$?
        # every output (and, for a search, its pool) against the run's
        same=0 differ=0
        for f in $(awk -F '\t' 'NR > 1 { for (i = 1; i < NF; i++) if ($i == "-out" || $i == "-pool-out") print $(i + 1) }' "$manifest"); do
            case $f in
            */replay/*) ref=$F/$(basename "$(dirname "$f")")/$(basename "$f") ;;
            *) ref=$F/$step/$(basename "$f") ;;
            esac
            if cmp -s "$f" "$ref"; then same=$((same + 1)); else differ=$((differ + 1)); echo "gate_ropt: $run $step: $f DIFFERS from $ref"; fi
        done
        if [ $rc -eq 0 ] && [ $differ -eq 0 ] && [ $same -gt 0 ] && ran_on_gpu "$W/$step.log" "$step" "$jobs"; then
            echo "gate_ropt: $run $step: $jobs jobs, $same files identical"
        else
            echo "gate_ropt: $run $step: FAILED (exit $rc, $same identical, $differ differ)"
            tail -n 5 "$W/$step.err"
            fail=1
        fi
        echo "gate_ropt: $run $step took $(( $(date +%s) - start )) s"
    done
done
exit $fail

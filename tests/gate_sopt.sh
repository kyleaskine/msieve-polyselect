#!/bin/sh
# M2 gate for size optimization, byte for byte against the reference (needs
# fixtures/large):
#   c146     the acceptance set: 13,000 polys at effort 0, 3,000 at effort 50
#   resopt   the C188 and C194 effort-50 step: pipeline/top_input.ms through
#            `polyselect sopt -sopteffort 50`, against pipeline/resopt_output.txt
#   e0       C188's effort-0 step over the first E0_ROWS polys (default 20000; 0 = all
#            1,563,110) of preprocess/msieve.dat.deduped.ms, against
#            preprocess/cado_sopt_unsorted.txt
#
#   sh tests/gate_sopt.sh [STEP...]        (default: c146 resopt e0)
#
# SOPT_PATH=gpu runs every step on the GPU path (test_sopt_gpu for c146, `polyselect
# sopt -gpu` for the others), checking before each step that the GPU is idle
# (tests/gpu_free.sh) and failing if the program fell back to the CPU port. The default,
# SOPT_PATH=cpu, runs c146 on both host paths and the others on the CPU port (-cpu).
#
# The first line of each output names its implementation ("# s23_sopt: effort 50, GPU,
# ..." against "# polyselect sopt: ..."), so comparisons start at the line after it.
# Runs at nice 19 on GATE_THREADS threads (default 4); BIN selects the build.
cd "$(dirname "$0")/.." || exit 1
bin=${BIN:-build/polyselect}
build=$(dirname "$bin")
threads=${GATE_THREADS:-4}
rows=${E0_ROWS:-20000}
steps=${*:-c146 resopt e0}
sopt_path=${SOPT_PATH:-cpu}
case $sopt_path in
    cpu) path_flag=-cpu; c146_bin=$build/tests/test_sopt; c146_path= ;;
    gpu) path_flag=-gpu; c146_bin=$build/tests/test_sopt_gpu; c146_path=gpu ;;
    *) echo "gate_sopt: SOPT_PATH must be cpu or gpu"; exit 2 ;;
esac
# on the GPU path: the GPU must be idle, and the output must say it ran there
gpu_ready() {
    [ "$sopt_path" = gpu ] || return 0
    sh tests/gpu_free.sh
}
ran_on_gpu() {
    [ "$sopt_path" = gpu ] || return 0
    head -n 1 "$1" | grep -q 'GPU port' && return 0
    echo "gate_sopt: $1 did not run on the GPU"
    return 1
}
work=$build/gate_sopt
[ "$sopt_path" = gpu ] && work=$build/gate_sopt_gpu
mkdir -p "$work"
fail=0
for step in $steps; do
    start=$(date +%s)
    gpu_ready || { fail=1; break; }
    case $step in
    c146)
        PS_TEST_THREADS=$threads nice -n 19 "$c146_bin" 13000 3000 $c146_path > "$work/c146.log" 2>&1
        rc=$?
        grep '^c146' "$work/c146.log"
        [ $rc -eq 0 ] || { tail -n 20 "$work/c146.log"; fail=1; }
        ;;
    resopt)
        for run in c188 c194; do
            dir=fixtures/large/$run/pipeline
            nice -n 19 "$bin" sopt -sopteffort 50 -t "$threads" $path_flag "$dir/top_input.ms" \
                > "$work/$run.resopt.txt" 2> "$work/$run.resopt.err"
            rc=$?
            tail -n +2 "$work/$run.resopt.txt" > "$work/$run.resopt.got"
            tail -n +2 "$dir/resopt_output.txt" > "$work/$run.resopt.want"
            n=$(grep -c '^### Size' "$work/$run.resopt.want")
            if [ $rc -eq 0 ] && [ "$n" -gt 0 ] && ran_on_gpu "$work/$run.resopt.txt" &&
                cmp -s "$work/$run.resopt.got" "$work/$run.resopt.want"; then
                echo "gate_sopt: $run resopt (effort 50): $n polys identical"
            else
                echo "gate_sopt: $run resopt: DIFFERS"
                diff "$work/$run.resopt.got" "$work/$run.resopt.want" | head -n 8
                cat "$work/$run.resopt.err"
                fail=1
            fi
        done
        ;;
    e0)
        dir=fixtures/large/c188/preprocess
        # a copy of the read-only fixture is read-only too, so replace it rather than overwrite
        rm -f "$work/e0.input"
        if [ "$rows" -gt 0 ]; then
            awk -v n="$rows" 'BEGIN { RS = ""; ORS = "\n\n" } NR <= n' "$dir/msieve.dat.deduped.ms" \
                > "$work/e0.input"
        else
            cp "$dir/msieve.dat.deduped.ms" "$work/e0.input"
        fi || { echo "gate_sopt: c188 e0: can't read $dir/msieve.dat.deduped.ms"; fail=1; continue; }
        # how many polys went in: all of them must come out, and at least one
        n_in=$(awk 'BEGIN { RS = "" } END { print NR }' "$work/e0.input")
        if [ "$n_in" -eq 0 ] || { [ "$rows" -gt 0 ] && [ "$n_in" -ne "$rows" ]; }; then
            echo "gate_sopt: c188 e0: input has $n_in polys (E0_ROWS=$rows)"
            fail=1
            continue
        fi
        nice -n 19 "$bin" sopt -sopteffort 0 -t "$threads" $path_flag "$work/e0.input" \
            > "$work/e0.txt" 2> "$work/e0.err"
        rc=$?
        tail -n +2 "$work/e0.txt" > "$work/e0.got"
        lines=$(wc -l < "$work/e0.got" | tr -d ' ')
        tail -n +2 "$dir/cado_sopt_unsorted.txt" | head -n "$lines" > "$work/e0.want"
        # the golden must continue with a new pair (or end) right after the compared part
        next=$(tail -n +2 "$dir/cado_sopt_unsorted.txt" | sed -n "$((lines + 1))p")
        n=$(grep -c '^### Size' "$work/e0.got")
        if [ $rc -eq 0 ] && [ "$n" -eq "$n_in" ] && [ -z "$next" ] && ran_on_gpu "$work/e0.txt" &&
            cmp -s "$work/e0.got" "$work/e0.want"; then
            echo "gate_sopt: c188 e0: first $n polys identical"
        else
            echo "gate_sopt: c188 e0: DIFFERS (exit $rc, $n of $n_in polys out)"
            diff "$work/e0.got" "$work/e0.want" | head -n 8
            cat "$work/e0.err"
            fail=1
        fi
        ;;
    *)
        echo "gate_sopt: unknown step $step"
        fail=1
        ;;
    esac
    echo "gate_sopt: $step took $(( $(date +%s) - start )) s"
done
exit $fail

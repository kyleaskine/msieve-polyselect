#!/bin/sh
# Stage 2/3 of the C214's band above 2^32 (README.md here): the 1,561,353 hits of the 11
# units the RTX 5080 box searched over 2^32..2^33 (runs/c214_q2/hits.log.tar.zst,
# exported by ../20261115_as3366/union_ms.py into build/c214_q2_box/hits.ms), alone into
# runs/c214_band, with the C214's job parameters and the default funnel; its winner is
# then set against runs/c214's (the user, 2026-11-24: the old corpus's stage 2/3 is
# done, so a union would mostly redo it). Waits for the C148 rerun
# (../20261124_q_past_cap/c148.sh) and the user's linear-algebra tune to end, then two
# quiet minutes and the GPU check before each step; a watchdog stops a step if CUDA
# linear algebra starts (rerun to resume).
cd /home/kylea/msieve-polyselect || exit 1
band=build/c214_q2_box/hits.ms
la_pattern='(msieve[^ ]* (.* )?-nc[23r]?( |$)|[ ]-nc[23r]( |$)|bwc)'
exec 3>&1
say() { echo "c214_q2: $* ($(date '+%F %T'))" >&3; }
guarded() {
    "$@" &
    pid=$!
    while kill -0 $pid 2> /dev/null; do
        # msieve's all_matbuild=1 and only_matbuild=1 build matrices on the CPU (the user, 2026-11-24)
        la=$(ps -eo pid=,args= | grep -E "$la_pattern" | grep -v -E 'grep|gpu_free|(all|only)_matbuild=1' |
            awk -v ig=" ${GPU_FREE_IGNORE_PIDS:-} " 'index(ig, " " $1 " ") == 0' | head -n 1)
        if [ -n "$la" ]; then
            say "CUDA linear algebra started; stopping pid $pid (rerun this script to resume): $(echo "$la" | cut -c1-100)"
            kill -INT $pid
            sleep 5
            kill -INT $pid 2> /dev/null
            # a command sh starts with & ignores SIGINT; only stage 1 sets its own handler,
            # so elsewhere (import, ropt) the stop needs SIGTERM (a rerun resumes)
            sleep 25
            kill -TERM $pid 2> /dev/null
            wait $pid
            exit 9
        fi
        sleep 20
    done
    wait $pid
}
quiet() {
    while pgrep -f 'measurements/20261124_q_past_cap/c148\.sh|tune_la\.sh|bench_la\.sh' > /dev/null; do sleep 60; done
    sh measurements/20261115_backups/wait_quiet.sh 2 1440 > /dev/null || exit 1
    sh tests/gpu_free.sh > /dev/null || { say "GPU not free"; exit 1; }
}
step() { # $1 run directory, $2 input
    run=$1
    if [ ! -f $run/import/e0.json ]; then # written last: raw.json comes before the e0
        quiet
        start=$(date +%s)
        guarded nice -n 19 build/polyselect import --run-dir $run --input "$2" --sopt-threads 8 > $run.import.out 2>&1 ||
            { say "import $run failed"; tail -n 5 $run.import.out; exit 1; }
        say "import $run: $(( $(date +%s) - start )) s wall; $(tr -d '\n ' < $run/import/raw.json | sed 's/"n":[0-9]*,//')"
    fi
    quiet
    start=$(date +%s)
    guarded nice -n 19 build/polyselect ropt --run-dir $run --params job:33,34,16.5,95000000 \
        --lattice 17,32768 --qband 95000000,555000000,7 \
        --workers 2 --ropt-threads 2 --sopt-threads 8 --score-threads 8 > $run.ropt.out 2>&1 ||
        { say "ropt $run failed"; tail -n 5 $run.ropt.out; exit 1; }
    say "ropt $run: $(( $(date +%s) - start )) s wall"
    tail -n 9 $run.ropt.out >&3
    head -n 2 $run/results/best.poly >&3
    rm -f $run/import/e0.txt # 2-4 GB; polyselect import rebuilds it from import/hits.poly
}
[ -f runs/c214_band/import/e0.json ] || [ -s $band ] || { say "no $band"; exit 1; }
step runs/c214_band $band
rm -rf build/c214_q2_box
say "done; the GPU is free"

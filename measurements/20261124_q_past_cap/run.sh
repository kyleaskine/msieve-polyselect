#!/bin/sh
# Special-q past msieve's size-formula bound (README.md here): --no-q-bound's gates, then
# the C166 of measurements/20261115_backups/ (AS9336) at a_d 2520 and 5040, each searched
# below its bound (msieve's default) and from the bound to 10x it, and both bands'
# hits size-optimized at effort 0 on the GPU for band_e0.py. Waits for two quiet GPU
# minutes after the user's linear-algebra tune (tune_la.sh, which leaves the GPU quiet
# for a minute or two between benches) has ended; a watchdog stops a run (two SIGINTs)
# if CUDA linear algebra starts.
cd /home/kylea/msieve-polyselect || exit 1
d=measurements/20261124_q_past_cap
w=build/qcap
n=$(cat $d/c166_n.txt)
la_pattern='(msieve[^ ]* (.* )?-nc[23r]?( |$)|[ ]-nc[23r]( |$)|bwc)'
exec 3>&1 # say() writes here, even inside a redirected guarded command
say() { echo "q_past_cap: $* ($(date '+%F %T'))" >&3; }
guarded() { # "$@" in the background, stopped if CUDA linear algebra starts
    "$@" &
    pid=$!
    while kill -0 $pid 2> /dev/null; do
        la=$(ps -eo pid=,args= | grep -E "$la_pattern" | grep -v -E 'grep|gpu_free' | head -n 1)
        if [ -n "$la" ]; then
            say "CUDA linear algebra started; stopping pid $pid: $(echo "$la" | cut -c1-100)"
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
mkdir -p $w
while pgrep -f 'tune_la\.sh|bench_la\.sh' > /dev/null; do sleep 60; done
say "no linear-algebra tune running"
sh measurements/20261115_backups/wait_quiet.sh 3 1440 || exit 1
sh tests/gpu_free.sh || { say "GPU not free"; exit 1; }
say "make test-gpu"
guarded nice -n 19 make test-gpu > $w/test_gpu.log 2>&1 || { say "make test-gpu failed"; tail -n 5 $w/test_gpu.log; exit 1; }
say "gate_stage1"
guarded env WORK=$w/gate nice -n 19 sh tests/gate_stage1.sh > $w/gate_stage1.log 2>&1
rc=$?
grep -E 'nobound|failure' $w/gate_stage1.log
[ $rc -eq 0 ] || { say "gate_stage1 failed"; exit 1; }
for spec in 2520:87597926 5040:121050872; do
    a=${spec%%:*} cap=${spec#*:}
    echo "$a" > $w/coeff_$a.txt
    for band in below above; do
        r=$w/${a}_$band
        rm -rf $r
        if [ $band = below ]; then q=""; else q="--qmin $((cap + 1)) --qmax $((10 * cap)) --no-q-bound"; fi
        sh tests/gpu_free.sh > /dev/null || { say "GPU not free before $a $band"; exit 1; }
        start=$(date +%s)
        # shellcheck disable=SC2086
        guarded nice -n 19 build/polyselect stage1 --run-dir $r --n "$n" --coeff-list $w/coeff_$a.txt $q > $r.out 2>&1 ||
            { say "stage 1 $a $band failed"; tail -n 3 $r.out; exit 1; }
        say "stage 1 $a $band: $(( $(date +%s) - start )) s wall; $(grep "^coeff $a: " $r/logs/stage1.log | cut -c1-200)"
        sh tests/gpu_free.sh > /dev/null || { say "GPU not free before sopt $a $band"; exit 1; }
        start=$(date +%s)
        guarded nice -n 19 build/polyselect sopt -sopteffort 0 $r/stage1/hits.ms > $r.e0 2> $r.e0.err ||
            { say "sopt $a $band failed"; tail -n 3 $r.e0.err; exit 1; }
        say "sopt $a $band: $(( $(date +%s) - start )) s wall"
    done
    python3 measurements/20261115_as3366/band_e0.py $w/${a}_below.e0 $w/${a}_above.e0 "$a below the bound" \
        "$a bound to 10x" > $d/band_e0_$a.txt
    cat $d/band_e0_$a.txt
done
for r in $w/*_below $w/*_above; do
    grep -h '^coeff [0-9]*: ' $r/logs/stage1.log | sed "s|^|$(basename $r): |"
done > $d/stage1_lines.txt
say "done; the GPU is free"

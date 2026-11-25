#!/bin/sh
# AS33733380's C148 again (README.md here), with --no-q-bound: a_d 420, 840 and 1260 to
# q 1.2e9 (16.1x, 11.7x and 9.7x their size-formula bounds; about 434,000 hits, against
# the first run's 443,476 from ten coefficients at msieve's bounds, runs/as33733380), with
# the first run's job parameters and funnel, into runs/as33733380_nobound. Waits for the
# C214's stage 2/3 (../20261117_c214/q2.sh) and the user's linear-algebra tune, then two
# quiet minutes and the GPU check; a watchdog stops it (rerun to resume) if CUDA linear
# algebra starts.
cd /home/kylea/msieve-polyselect || exit 1
d=measurements/20261124_q_past_cap
la_pattern='(msieve[^ ]* (.* )?-nc[23r]?( |$)|[ ]-nc[23r]( |$)|bwc)'
say() { echo "c148: $* ($(date '+%F %T'))"; }
while pgrep -f 'measurements/20261117_c214/q2\.sh|tune_la\.sh|bench_la\.sh' > /dev/null; do sleep 60; done
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
sh tests/gpu_free.sh || { say "GPU not free"; exit 1; }
start=$(date +%s)
nice -n 19 build/polyselect run --run-dir runs/as33733380_nobound \
    --n 1850469029385585886015630746441630587655070570232558645198923672239995089479632824623498233330276455669892254823304505486842947433284129636843826287 \
    --coeff-list $d/c148_coeffs.txt --no-q-bound --qmax 1200000000 \
    --params job:29,30,14,10000000 --lattice 14,8192 --qband 10000000,30000000,7 \
    >> runs/as33733380_nobound.out 2>&1 &
pid=$!
while kill -0 $pid 2> /dev/null; do
    la=$(ps -eo pid=,args= | grep -E "$la_pattern" | grep -v -E 'grep|gpu_free' | head -n 1)
    if [ -n "$la" ]; then
        say "CUDA linear algebra started; stopping pid $pid (rerun to resume): $(echo "$la" | cut -c1-100)"
        kill -INT $pid
        sleep 5
        kill -INT $pid 2> /dev/null
        # a command sh starts with & ignores SIGINT; polyselect run sets its own handler
        # only over stage 1, the e0 and the rank step, so in root optimization the stop
        # needs SIGTERM (a rerun resumes from the last step)
        sleep 25
        kill -TERM $pid 2> /dev/null
        break
    fi
    sleep 20
done
wait $pid
rc=$?
say "polyselect run exit $rc, $(( $(date +%s) - start )) s wall"
tail -n 12 runs/as33733380_nobound.out
exit $rc

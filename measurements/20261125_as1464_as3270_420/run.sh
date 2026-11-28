#!/bin/sh
# AS1464's C158 and AS3270's C157 (README.md here): polylocal's tier for them (multiples
# of 420 to 400,000 polynomials) replaced by a_d 420 alone with --no-q-bound, its --qmax
# set from qroots and a calibration window for about 400,000 polynomials (35 and 46 times
# the size formula's bound), with the user's C156 job parameters. One run at a time, each
# after two quiet minutes and the GPU check. A watchdog stops a run if CUDA linear algebra
# starts or $d/STOP exists; rerun this script to resume (stage 1 is one unit here, so an
# interrupted stage 1 starts over; a finished one is kept).
cd /home/kylea/msieve-polyselect || exit 1
d=measurements/20261125_as1464_as3270_420
say() { echo "as420: $* ($(date '+%F %T'))"; }
one() { # name qmax
    name=$1 qmax=$2
    [ -e $d/STOP ] && { say "$d/STOP exists; not starting $name"; return 1; }
    sh measurements/20261115_backups/wait_quiet.sh 2 1440 || return 1
    sh tests/gpu_free.sh || { say "GPU not free"; return 1; }
    say "starting $name: a_d 420, q 1 to $qmax"
    start=$(date +%s)
    nice -n 19 build/polyselect run --run-dir runs/${name}_420 --n "$(cat $d/${name}_n.txt)" \
        --coeff-list $d/coeffs.txt --no-q-bound --qmax "$qmax" \
        --params job:29,30,14,10000000 --lattice 14,8192 --qband 10000000,25000000,7 \
        >> runs/${name}_420.out 2>&1 &
    pid=$!
    while kill -0 $pid 2> /dev/null; do
        why=
        # FORCE_GPU=1: gpu_free.sh's linear-algebra check only (this run holds the GPU)
        FORCE_GPU=1 sh tests/gpu_free.sh > /dev/null 2>&1 || why="CUDA linear algebra started"
        [ -e $d/STOP ] && why="$d/STOP exists"
        if [ -n "$why" ]; then
            say "$why; stopping pid $pid (rerun to resume)"
            kill -INT $pid
            sleep 5
            kill -INT $pid 2> /dev/null
            # sh starts a command run with & with SIGINT ignored, and polyselect run sets its
            # own handler only over stage 1, the e0 and the rank step: ropt needs SIGTERM
            sleep 25
            kill -TERM $pid 2> /dev/null
            break
        fi
        sleep 20
    done
    wait $pid
    rc=$?
    say "$name: polyselect run exit $rc, $(( $(date +%s) - start )) s wall"
    tail -n 6 runs/${name}_420.out
    return $rc
}
one as1464 5960000000 && one as3270 6240000000
rc=$?
du -sh build runs
exit $rc

#!/bin/sh
# Stage 1 of AS3366's C208 above 2^32 (README.md here; the user, 2026-11-15): the same 9
# leading coefficients (coeffs.txt), special-q 2^32..2^33, into runs/as3366_c208_q2.
# It starts only after measurements/20261115_wide_q/run_gates.sh has finished, and only
# if its GPU checks passed (make test-gpu, make gate-stage1 with the wide step, the A/B's
# hits identical): an engine wrong above 2^32 would waste the GPU. Then it waits for the
# GPU check and two quiet minutes. While stage 1 runs, a watchdog looks for CUDA linear
# algebra once a minute (tests/gpu_free.sh's pattern) and, if one starts, stops stage 1
# with two SIGINTs (stop at the next batch; the coefficient is redone on a rerun).
# Rerun this script, or the polyselect command below, to resume. It runs the build that
# started the run (source 503d579d...), kept as runs/bin/polyselect-503d579d, since a
# resume by another build is refused (2026-11-17: the tree has changed since).
cd /home/kylea/msieve-polyselect || exit 1
d=measurements/20261115_as3366
g=measurements/20261115_wide_q/run_gates.log
say() { echo "stage1_hi: $* ($(date '+%F %T'))"; }
while pgrep -f "^sh measurements/20261115_wide_q/run_gates.sh" > /dev/null; do sleep 60; done
ok=1
grep -q '^test-gpu exit 0$' $g || { say "make test-gpu didn't pass"; ok=0; }
grep -q '^gate-stage1 exit 0$' $g || { say "make gate-stage1 didn't pass"; ok=0; }
[ "$(grep -c '^round [0-9]: hits identical$' $g)" -eq 5 ] || { say "the A/B's hits weren't identical in all 5 rounds"; ok=0; }
grep -q '^== done' $g || { say "run_gates.sh didn't finish"; ok=0; }
[ $ok -eq 1 ] || { say "not starting stage 1; see $g"; exit 1; }
say "GPU checks passed"
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
sh tests/gpu_free.sh || { say "GPU not free"; exit 1; }
n=$(head -n 1 /home/kylea/code/polyselect-distributed/polylocal-work/f85839f8-94c3-4f06-a9c0-a81c82e670bb/worktodo.ini |
    tr -cd '0-9')
[ -n "$n" ] || { say "no N"; exit 1; }
say "starting stage 1"
nice -n 19 runs/bin/polyselect-503d579d stage1 --run-dir runs/as3366_c208_q2 --n "$n" --coeff-list $d/coeffs.txt \
    --qmin 4294967296 --qmax 8589934592 >> runs/as3366_c208_q2.out 2>&1 &
pid=$!
la_pattern='(msieve[^ ]* (.* )?-nc[23r]?( |$)|[ ]-nc[23r]( |$)|bwc)'
while kill -0 $pid 2> /dev/null; do
    la=$(ps -eo pid=,args= | grep -E "$la_pattern" | grep -v -E 'grep|gpu_free' || true)
    if [ -n "$la" ]; then
        say "CUDA linear algebra started; stopping stage 1 (pid $pid): $(echo "$la" | head -n 1 | cut -c1-100)"
        kill -INT $pid
        sleep 5
        kill -INT $pid 2> /dev/null
        break
    fi
    sleep 60
done
wait $pid
say "stage 1 exit $?"

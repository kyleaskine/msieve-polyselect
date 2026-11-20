#!/bin/sh
# Test sieve of AS3366's C208 winners (README.md here; the user, 2026-11-20: "You can run
# the test sieves once the current bench is off the gpu for a minute or two. I'd want
# 1.35B relations probably for the c208 with qmax/qmin < 6.5"):
#   union = runs/as3366_c208_union/results/best.poly (the window's 1.804737e9, skewopt's best)
#   last2 = runs/as3366_c208_last2/results/best.poly (the window's best, 1.813213e9)
# Waits for two quiet minutes (no bench running, tests/gpu_free.sh passing), checks the GPU
# again, then runs msieve-s's pair_testsieve.py (matched windows, order rotated, the GPU
# idle before each) and target.py (where each reaches 1.35B with qmax/qmin <= 6.5).
# Settings: the C208's (lpb 33/34, mfb 64/96, lims 200M/300M, algebraic side) and the
# 16e region the user gave for the C207 (logI 16, J 32768). To resume a stopped run:
#   python3 ~/msieve-s/stage23_bench/tools/pair_testsieve.py runs/as3366_testsieve --resume
cd /home/kylea/msieve-polyselect || exit 1
d=measurements/20261120_as3366_testsieve
run=runs/as3366_testsieve
say() { echo "testsieve: $* ($(date '+%F %T'))"; }
[ -e $run ] && { say "$run exists; resume it with pair_testsieve.py --resume"; exit 1; }
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
sh tests/gpu_free.sh || { say "GPU not free"; exit 1; }
say "start"
python3 ~/msieve-s/stage23_bench/tools/pair_testsieve.py $run \
    --poly union=runs/as3366_c208_union/results/best.poly \
    --poly last2=runs/as3366_c208_last2/results/best.poly \
    --lim 200000000,300000000 --lpb 33,34 --mfb 64,96 --logI 16 --J 32768 --side a \
    --band 60000000,1600000000 --points 17 --width 20000 --gpu-idle 30 --gpu-wait 21600
rc=$?
say "pair_testsieve exit $rc"
if [ $rc -eq 0 ]; then
    python3 $d/target.py $run 1350000000 6.5 > $d/target.txt 2>&1
    cat $d/target.txt
fi
du -sh $run
say "done; the GPU is free for the user"
exit $rc

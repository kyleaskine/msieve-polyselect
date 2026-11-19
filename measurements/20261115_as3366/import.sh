#!/bin/sh
# polyselect import of AS3366's C208 partial stage 1 (msieve-s via polylocal, 2026-11-07..12,
# a_d 360360 x 1..9, 1,363,534 hits) into runs/as3366_c208, once the GPU has been free
# (tests/gpu_free.sh: no CUDA linear algebra) for 2 consecutive minutes (README.md here)
cd /home/kylea/msieve-polyselect || exit 1
src=/home/kylea/code/polyselect-distributed/polylocal-work/f85839f8-94c3-4f06-a9c0-a81c82e670bb/msieve.dat.ms
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
sh tests/gpu_free.sh > /dev/null || { echo "GPU not free"; exit 1; }
start=$(date +%s)
nice -n 19 build/polyselect import --run-dir runs/as3366_c208 --input "$src" --sopt-threads 8 \
    > runs/as3366_c208.import.out 2>&1
rc=$?
echo "as3366_c208: import exit $rc, $(( $(date +%s) - start )) s wall, done $(date '+%F %T')"
exit $rc

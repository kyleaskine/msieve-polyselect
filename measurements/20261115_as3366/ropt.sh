#!/bin/sh
# polyselect ropt of AS3366's C208 (runs/as3366_c208, after import.sh), with the C207's
# job parameters (the user, 2026-11-15), once the GPU has been free for 2 minutes
cd /home/kylea/msieve-polyselect || exit 1
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
sh tests/gpu_free.sh > /dev/null || { echo "GPU not free"; exit 1; }
start=$(date +%s)
nice -n 19 build/polyselect ropt --run-dir runs/as3366_c208 --params job:33,34,16,80000000 \
    --lattice 16,32768 --qband 80000000,500000000,7 \
    --workers 2 --ropt-threads 2 --sopt-threads 8 --score-threads 8 > runs/as3366_c208.ropt.out 2>&1
rc=$?
echo "as3366_c208: ropt exit $rc, $(( $(date +%s) - start )) s wall, done $(date '+%F %T')"
exit $rc

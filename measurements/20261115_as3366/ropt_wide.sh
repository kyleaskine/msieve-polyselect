#!/bin/sh
# The wider funnel on AS3366's C208 (README.md here): the same import (hard-linked from
# runs/as3366_c208, with its select_inputs, resopt and seeds steps) and job parameters,
# with breadth's cell cap 4x (--maxcells 8e11), depth's 4x (--depth-maxcells 2.4e13),
# twice the depth families (--depth-seeds 32) and the murphy families (--murphy-seeds 8)
cd /home/kylea/msieve-polyselect || exit 1
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
sh tests/gpu_free.sh > /dev/null || { echo "GPU not free"; exit 1; }
start=$(date +%s)
nice -n 19 build/polyselect ropt --run-dir runs/as3366_c208_wide --params job:33,34,16,80000000 \
    --lattice 16,32768 --qband 80000000,500000000,7 \
    --maxcells 8e11 --depth-maxcells 2.4e13 --depth-seeds 32 --murphy-seeds 8 \
    --workers 2 --ropt-threads 2 --sopt-threads 8 --score-threads 8 > runs/as3366_c208_wide.ropt.out 2>&1
rc=$?
echo "as3366_c208_wide: ropt exit $rc, $(( $(date +%s) - start )) s wall, done $(date '+%F %T')"
exit $rc

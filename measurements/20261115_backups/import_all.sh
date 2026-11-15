#!/bin/sh
# polyselect import of each ~/msieve-s backup's raw stage 1 output, one at a time, each
# after the GPU has been quiet (free, no cuda-sieve bench) for 2 minutes
cd /home/kylea/msieve-polyselect || exit 1
for b in 20261114_173057:c156 20261114_203410:c207 20261113_094831:c166 20261112_215440:c170 \
         20261113_145302:c188 20261112_202152:c210; do
    src=/home/kylea/msieve-s/backup_${b%%:*} name=${b##*:}
    dir=runs/backups/$name
    sh measurements/20261115_backups/wait_quiet.sh 2 720 || exit 1
    sh tests/gpu_free.sh > /dev/null || { echo "$name: GPU not free"; exit 1; }
    start=$(date +%s)
    nice -n 19 build/polyselect import --run-dir "$dir" --input "$src/msieve.dat.ms" --sopt-threads 8 \
        > "runs/backups/$name.import.out" 2>&1
    rc=$?
    echo "$name: import exit $rc, $(( $(date +%s) - start )) s wall, done $(date '+%F %T')"
    [ "$rc" = 0 ] || exit 1
done

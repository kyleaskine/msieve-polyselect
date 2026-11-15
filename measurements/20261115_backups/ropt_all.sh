#!/bin/sh
# polyselect ropt of each imported backup with the user's job parameters (2026-11-15;
# measurements/20261115_backups/README.md), one at a time, each after the GPU has been
# quiet for 2 minutes. As tests/gate_driver.sh runs it, with the settings' defaults.
cd /home/kylea/msieve-polyselect || exit 1
for spec in "c156 job:29,30,14,10000000 14,8192 10000000,25000000,7" \
            "c207 job:33,34,16,80000000 16,32768 80000000,500000000,7" \
            "c166 job:30,31,14,25000000 14,8192 25000000,85000000,7" \
            "c170 job:30,31,14,25000000 14,8192 25000000,105000000,7" \
            "c188 job:32,33,15,50000000 15,16384 50000000,240000000,7" \
            "c210 job:33,34,16.5,95000000 17,32768 95000000,555000000,7"; do
    set -- $spec
    name=$1 params=$2 lattice=$3 qband=$4
    dir=runs/backups/$name
    [ -f "$dir/results/best.poly" ] && { echo "$name: done already"; continue; }
    sh measurements/20261115_backups/wait_quiet.sh 2 720 || exit 1
    sh tests/gpu_free.sh > /dev/null || { echo "$name: GPU not free"; exit 1; }
    start=$(date +%s)
    nice -n 19 build/polyselect ropt --run-dir "$dir" --params "$params" --lattice "$lattice" --qband "$qband" \
        --workers 2 --ropt-threads 2 --sopt-threads 8 --score-threads 8 > "runs/backups/$name.ropt.out" 2>&1
    rc=$?
    echo "$name: ropt exit $rc, $(( $(date +%s) - start )) s wall, done $(date '+%F %T')"
    [ "$rc" = 0 ] || exit 1
done

#!/bin/sh
# polyselect ropt of the C214 (runs/c214, imported from ~/msieve-s/msieve.dat.ms) with the
# C210's job parameters (the user, 2026-11-17), once the import has exited and
# finished, and the GPU has been free for 2 minutes (README.md here)
cd /home/kylea/msieve-polyselect || exit 1
while pgrep -f "^build/polyselect import --run-dir runs/c214 " > /dev/null; do sleep 30; done
[ -f runs/c214/import/e0.json ] || { echo "c214: the import didn't finish; see runs/c214.import.out"; exit 1; }
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
sh tests/gpu_free.sh || { echo "GPU not free"; exit 1; }
start=$(date +%s)
nice -n 19 build/polyselect ropt --run-dir runs/c214 --params job:33,34,16.5,95000000 \
    --lattice 17,32768 --qband 95000000,555000000,7 \
    --workers 2 --ropt-threads 2 --sopt-threads 8 --score-threads 8 > runs/c214.ropt.out 2>&1
rc=$?
echo "c214: ropt exit $rc, $(( $(date +%s) - start )) s wall, done $(date '+%F %T')"
tail -n 8 runs/c214.ropt.out
exit $rc

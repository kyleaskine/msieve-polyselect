#!/bin/sh
# AS4788 pooled stages 2/3: import then ropt, each gated on a free GPU.
# README.md here. Logs in runs/as4788_pool.{import,ropt}.out.
cd /home/kylea/msieve-polyselect || exit 1
RUN=runs/as4788_pool
POOL=$RUN/pool_hits.ms
PARAMS="job:33,34,16.5,95000000"

echo "=== import start $(date '+%F %T') ==="
sh tests/gpu_free.sh || { echo "GPU not free before import"; exit 1; }
s=$(date +%s)
nice -n 19 build/polyselect import --run-dir $RUN --input $POOL \
    --sopt-threads 8 > runs/as4788_pool.import.out 2>&1
rc=$?
echo "import exit $rc, $(( $(date +%s) - s )) s, done $(date '+%F %T')"
[ $rc -eq 0 ] || { tail -n 15 runs/as4788_pool.import.out; exit $rc; }
[ -f $RUN/import/e0.json ] || { echo "import produced no e0.json"; exit 1; }

echo "=== ropt start $(date '+%F %T') ==="
sh tests/gpu_free.sh || { echo "GPU not free before ropt"; exit 1; }
s=$(date +%s)
nice -n 19 build/polyselect ropt --run-dir $RUN --params "$PARAMS" \
    --lattice 17,32768 --qband 95000000,555000000,7 \
    --workers 2 --ropt-threads 2 --sopt-threads 8 --score-threads 8 \
    > runs/as4788_pool.ropt.out 2>&1
rc=$?
echo "ropt exit $rc, $(( $(date +%s) - s )) s, done $(date '+%F %T')"
tail -n 8 runs/as4788_pool.ropt.out
exit $rc

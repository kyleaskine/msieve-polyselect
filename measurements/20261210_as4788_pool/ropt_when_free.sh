#!/bin/sh
# Run the AS4788 pool ropt step as soon as tests/gpu_free.sh passes.
# The import already finished (runs/as4788_pool/import/e0.json present); this is
# the ropt half of pool.sh, split out after a transient desktop-VRAM blip tripped
# the gate. Polls the real gate every 60s (no bypass); gives up after 3 h.
cd /home/kylea/msieve-polyselect || exit 1
RUN=runs/as4788_pool
[ -f $RUN/import/e0.json ] || { echo "no import e0.json; import did not finish"; exit 1; }
i=0
until sh tests/gpu_free.sh >/dev/null 2>&1; do
    i=$((i+1))
    if [ $i -ge 180 ]; then echo "gate never passed in 3 h; giving up $(date '+%F %T')"; exit 2; fi
    sleep 60
done
echo "=== gate passed, ropt start $(date '+%F %T') ==="
s=$(date +%s)
nice -n 19 build/polyselect ropt --run-dir $RUN --params job:33,34,16.5,95000000 \
    --lattice 17,32768 --qband 95000000,555000000,7 \
    --workers 2 --ropt-threads 2 --sopt-threads 8 --score-threads 8 \
    > runs/as4788_pool.ropt.out 2>&1
rc=$?
echo "ropt exit $rc, $(( $(date +%s) - s )) s, done $(date '+%F %T')"
tail -n 8 runs/as4788_pool.ropt.out
exit $rc

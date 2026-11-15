#!/bin/sh
# wait until the GPU has been free (tests/gpu_free.sh) with no cuda-sieve bench running
# for $1 consecutive minutes, checking once a minute, for at most $2 minutes
need=${1:-10} max=${2:-720} ok=0 t=0
while [ "$ok" -lt "$need" ]; do
    if sh tests/gpu_free.sh > /dev/null 2>&1 && ! pgrep -x bench > /dev/null; then ok=$((ok + 1)); else ok=0; fi
    t=$((t + 1))
    [ "$t" -le "$max" ] || { echo "wait_quiet: not quiet in $max minutes"; exit 1; }
    sleep 60
done
echo "wait_quiet: quiet for $need minutes at $(date '+%F %T')"

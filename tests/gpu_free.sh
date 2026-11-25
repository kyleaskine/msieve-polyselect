#!/bin/sh
# Gate for ad hoc GPU work: refuse while CUDA linear algebra may run (msieve -nc, -nc2,
# -nc3 or -ncr, or a CADO bwc), then apply tests/gpu_idle.sh's utilization and memory
# limits. msieve -nc1 alone (filtering) is CPU work and passes, and so is a matrix build
# (all_matbuild=1 or only_matbuild=1: it builds its matrices on the CPU and stops before
# any linear algebra; the user, 2026-11-24). Only msieve's own process counts as one (its
# argv[0] msieve...): a shell, screen or timeout whose command line holds the build may
# chain linear algebra after it, so its line still refuses. A build line that also names
# a restart (-ncr) or skip_matbuild=1 refuses too.
# FORCE_GPU=1 skips the idle check but never the linear-algebra one (CLAUDE.md: never
# run polyselect alongside CUDA linear algebra).
# GPU_FREE_IGNORE_PIDS="pid ..." leaves those processes out of the linear-algebra check:
# only for a process the user has said won't reach the GPU. The idle check still applies.
#
#   sh tests/gpu_free.sh && build/polyselect ...
la=$(ps -eo pid=,args= | grep -E '(msieve[^ ]* (.* )?-nc[23r]?( |$)|[ ]-nc[23r]( |$)|bwc)' |
    grep -v -E 'grep|gpu_free' || true)
builds=$(echo "$la" | awk '{
    n = split($2, path, "/"); s = " " $0 " "
    if (path[n] ~ /^msieve/ && s ~ / (all|only)_matbuild=1 / && s !~ / -ncr / && s !~ / skip_matbuild=1 /)
        print $1 }')
for p in $builds; do
    echo "gpu_free: not counting pid $p as linear algebra (msieve building matrices: all_matbuild=1 or only_matbuild=1)" >&2
    la=$(echo "$la" | awk -v p="$p" '$1 != p')
done
for p in ${GPU_FREE_IGNORE_PIDS:-}; do
    if echo "$la" | awk -v p="$p" '$1 == p { f = 1 } END { exit !f }'; then
        echo "gpu_free: not counting pid $p as linear algebra (GPU_FREE_IGNORE_PIDS)" >&2
        la=$(echo "$la" | awk -v p="$p" '$1 != p')
    fi
done
if [ -n "$la" ]; then
    echo "gpu_free: CUDA linear algebra is running; not starting GPU work:"
    echo "$la" | cut -c1-120
    exit 1
fi
exec sh "$(dirname "$0")/gpu_idle.sh"

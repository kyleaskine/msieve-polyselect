#!/bin/sh
# Gate for ad hoc GPU work: refuse while CUDA linear algebra may run (msieve -nc, -nc2,
# -nc3 or -ncr, or a CADO bwc), then apply tests/gpu_idle.sh's utilization and memory
# limits. msieve -nc1 alone (filtering) is CPU work and passes.
# FORCE_GPU=1 skips the idle check but never the linear-algebra one (CLAUDE.md: never
# run polyselect alongside CUDA linear algebra).
#
#   sh tests/gpu_free.sh && build/polyselect ...
la=$(ps -eo pid=,args= | grep -E '(msieve[^ ]* (.* )?-nc[23r]?( |$)|[ ]-nc[23r]( |$)|bwc)' |
    grep -v -E 'grep|gpu_free' || true)
if [ -n "$la" ]; then
    echo "gpu_free: CUDA linear algebra is running; not starting GPU work:"
    echo "$la" | cut -c1-120
    exit 1
fi
exec sh "$(dirname "$0")/gpu_idle.sh"

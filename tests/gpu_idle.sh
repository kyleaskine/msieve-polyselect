#!/bin/sh
# Refuse to start GPU work while the GPU is busy. The user's ecm_client.py runs
# `ecm -gpu` unannounced, and a live polyselect, siever or CUDA linear algebra may hold
# the GPU (CLAUDE.md). Fails closed: any reading that isn't a number counts as busy.
#
#   GPU_IDLE_MAX   utilization limit, percent (default 10)
#   GPU_MEM_MAX    memory limit, MiB (default 3072; the Windows desktop alone holds
#                  about 2.2 GiB on this machine)
#   FORCE_GPU=1    skip the check
[ "${FORCE_GPU:-}" = 1 ] && exit 0
q=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null) ||
    { echo "gpu_idle: nvidia-smi failed; treating the GPU as busy"; exit 1; }
line=$(echo "$q" | head -n 1)
util=$(echo "$line" | cut -d, -f1 | tr -d ' ')
used=$(echo "$line" | cut -d, -f2 | tr -d ' ')
case "$util$used" in
    '' | *[!0-9]*)
        echo "gpu_idle: unreadable utilization '$util' or memory '$used'; treating the GPU as busy"
        exit 1 ;;
esac
echo "gpu: ${util}% utilization, ${used} MiB used"
if [ "$util" -gt "${GPU_IDLE_MAX:-10}" ] || [ "$used" -gt "${GPU_MEM_MAX:-3072}" ]; then
    echo "gpu_idle: GPU busy (limits ${GPU_IDLE_MAX:-10}%, ${GPU_MEM_MAX:-3072} MiB); rerun later, or set FORCE_GPU=1"
    exit 1
fi

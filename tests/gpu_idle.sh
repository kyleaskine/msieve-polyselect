#!/bin/sh
# Refuse to start GPU work while the GPU is busy. The user's ecm_client.py runs
# `ecm -gpu` unannounced, and a live polyselect, siever or CUDA linear algebra may hold
# the GPU (CLAUDE.md). Fails closed: any reading that isn't a number counts as busy.
#
#   GPU_IDLE_MAX   utilization limit, percent (default 10)
#   GPU_MEM_MAX    memory limit, MiB (default 4096). The limit is a floor set by the
#                  Windows desktop, not a judgement about compute: dwm.exe, VS Code and
#                  Firefox together held about 3.0 GiB on this machine on 2026-12-25, up
#                  from the 2.2 GiB the old 3072 default was set against, which made every
#                  gated command refuse while those apps were open. 4096 keeps the same
#                  ~1 GiB of headroom over the desktop, and a real compute job (an
#                  `ecm -gpu`, a siever, linear algebra) adds far more than that. Raise it
#                  again if the desktop baseline grows; do not use FORCE_GPU=1 for this,
#                  which skips the utilization check too. **On a box with no desktop**, a
#                  rented one for tools/bench_box.sh among them, this default is far too
#                  loose: there the floor is near zero, so 4 GiB of someone else's VRAM
#                  reads as idle. Set GPU_MEM_MAX to a few hundred MiB there. The
#                  utilization limit is the primary check in either case; this one is a
#                  secondary signal whose threshold is a property of the machine.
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
if [ "$util" -gt "${GPU_IDLE_MAX:-10}" ] || [ "$used" -gt "${GPU_MEM_MAX:-4096}" ]; then
    echo "gpu_idle: GPU busy (limits ${GPU_IDLE_MAX:-10}%, ${GPU_MEM_MAX:-4096} MiB); rerun later, or set FORCE_GPU=1"
    exit 1
fi

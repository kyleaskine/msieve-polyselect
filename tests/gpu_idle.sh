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
#                  The baseline is a range, not a floor: 2137 MiB measured 2027-01-01 with
#                  64 browser-engine processes live -- 45 firefox.exe, 12
#                  msedgewebview2.exe and 7 msedge.exe -- against the 3.0 GiB above. Only
#                  Firefox was open: WebView2 is the runtime other apps embed (Widgets,
#                  Teams, Outlook), and the msedge.exe are Edge's startup-boost preload,
#                  resident with no window. So counting processes overstates what the user
#                  has running, and a grep for "msedge" counts WebView2 as a browser.
#                  Observed the same day, minutes apart and with nothing of this project's
#                  running: 2137 -> 4408 -> 2050 MiB. The 4408 refused this gate, and the
#                  card was idle again 30 s later, so **the refusal is real but transient**
#                  and a retry clears it. Nothing appeared in --query-compute-apps for it.
#                  Which of nvidia-smi's numbers to trust from WSL was settled by
#                  measurement on 2027-01-01: --query-gpu=memory.used reported **2172 MiB
#                  with --query-compute-apps listing zero processes**, nothing of this
#                  project's running. So the **aggregate does see Windows-side allocations**
#                  and is a valid instrument for them; it is the **process list that is
#                  blind**, since it enumerates only WSL clients and is usually empty even
#                  for those. Do not conclude from an empty process list that the memory is
#                  unaccounted for or that the figure is wrong -- and note this applies to
#                  cudaMemGetInfo too, which reads the same driver total, so a guard that
#                  samples free VRAM at start-up is reading the desktop along with
#                  everything else. (The cuda-sieve session read it the other way, that WSL
#                  cannot see Windows allocations at all; the distinction is aggregate
#                  versus attribution.) It was **another
#                  agent session's GPU work** (the user identified it; this session had
#                  guessed ecm_client.py from the processes it could see, and guessed
#                  wrong). The peer had said it was on CPU-only work and that was true
#                  when written -- its user cleared it minutes later -- so the lesson is
#                  not that such a report is unreliable but that it is a snapshot, stale
#                  on arrival, exactly like one nvidia-smi sample. Neither an agent's
#                  account nor a single reading tells you what the card is doing now. Do not
#                  read a refusal here as "someone else has a long job" without sampling
#                  again, do not read a pass as "the card is mine", and do not raise
#                  GPU_MEM_MAX to stop the refusals: a threshold above 4.4 GiB would no
#                  longer catch a real second worker, which is the thing it exists for. So ~2.0-3.0 GiB is the desktop's span, and which end you get
#                  depends on what the open tabs are doing, not on how many there are.
#                  4096 is still right *for a gate*, where a false refusal costs one retry,
#                  but it is the wrong number to reserve VRAM against: a job sized against
#                  4096 refuses configurations that run, and one sized against 2.0 GiB
#                  fails when the desktop takes 3.0. Budget against the top of the range,
#                  gate against 4096. (The span matters to anyone fitting a job into the
#                  last gigabyte; raised by the cuda-sieve session, whose 16-slab geometry
#                  runs with 0.74 GB spare, and verified here independently.)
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

#!/bin/sh
# 2026-12-31 afternoon queue, items 1-3. Item 4 was done on the CPU (out/skew_branches.txt)
# and item 6 is the stretch goal, not scripted here.
#
# Writes its own pid to out/run_all.pid: the harness wrapper's pid is NOT this script's, and
# killing the wrapper twice last night left the real script running all night.
echo $$ > /home/kylea/msieve-polyselect/build/adtest2/out/run_all.pid
. /home/kylea/msieve-polyselect/build/adtest2/common.sh

say "=== queue start (items 1-3); card gating: nvidia-smi + gpu_free.sh + 45s dmon + windows-side"
say "    phase 1 rate sweep, then phase 2 tail arms; each phase resumes if rerun"

if sh "$WORK/rate.sh"; then
    say "=== phase 1 ok"
else
    say "=== phase 1 FAILED (rc $?) -- not starting phase 2; see $LOG"
    exit 1
fi

if sh "$WORK/arms.sh"; then
    say "=== phase 2 ok"
else
    say "=== phase 2 stopped early (rc $?) -- partial arms are still usable; see $LOG"
fi

say "=== queue done"

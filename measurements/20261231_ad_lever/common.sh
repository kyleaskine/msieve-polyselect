# Shared setup and card gating for the 2026-12-31 afternoon queue.
# Sourced, not run. Every GPU command in these scripts goes through run_gated().

PS=/home/kylea/msieve-polyselect
cd "$PS"
N=$(cat "$PS/build/adtest2/N.txt")

# Below 1637.8*m0^0.7 for every a_d up to 3243240 (m0 = (N/a_d)^(1/5)), so coeff_bounds()
# never caps it and every arm runs at the SAME effective stage-1 norm. The published
# 2026-12-31 sweep did not do this: its 720720 arm was capped to 9.4562e29, 0.0601 nats
# tighter than the other three, which is why this experiment is self-contained rather
# than an extension of those arms.
NORM=7.6e29

WORK=$PS/build/adtest2
LOG=$WORK/queue.log
mkdir -p "$WORK/rate" "$WORK/arms" "$WORK/out"

say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

# --- card gating -------------------------------------------------------------------
# Four independent checks, because each misses what the others catch:
#
#  1. nvidia-smi's compute-app list, with THIS TREE filtered out first. WSL's nvidia-smi
#     lists our own process, and this tree's path contains "msieve", so without the
#     filter a sweep matches its own earlier arms and waits forever.
#  2. tests/gpu_free.sh, the project's own gate (refuses during CUDA linear algebra,
#     then applies utilization and memory limits).
#  3. A CONTINUOUS 45 s observation, max not mean. A point sample cannot see a cycling
#     job: an earlier neighbour ran 60 s bursts with 20 s waits, and on 2026-12-31 a
#     7-second Windows probe landed wholly inside one of the cuda-sieve suite's host-work
#     gaps and returned a confident "quiet" while samples two minutes later read 96-100%.
#     --query-gpu is rejected outright with any loop flag on this box; dmon is the form
#     that works. -i 0 because dmon otherwise reports only the first device.
#  4. A Windows-side check, because WSL's nvidia-smi cannot see Windows GPU users AT ALL
#     -- not "reports them idle", invisible. Excludes vmwp (the WSL2 VM, i.e. our own
#     side, which nvidia-smi already covers). Exit 2 is "probe failed", never "quiet".
#
# These measure hits/s, so a neighbour costs validity, not just wall time.

others_on_card() {
    nvidia-smi --query-compute-apps=name --format=csv,noheader 2>/dev/null \
        | grep -v 'msieve-polyselect' | grep -qE 'cuda-sieve|/bench|msieve|ecm'
}

quiet_window() {
    m=$(nvidia-smi dmon -i 0 -s u -d 1 -c 45 2>/dev/null \
        | awk '$1 ~ /^[0-9]+$/ {if ($2+0 > m) m = $2+0} END {print m+0}')
    [ -n "$m" ] && [ "$m" -le 10 ]
}

windows_quiet() {
    [ -f /mnt/c/Users/Public/win_gpu_foreign.ps1 ] || return 0   # absent: fall back to 1-3
    o=$(powershell.exe -NoProfile -ExecutionPolicy Bypass \
            -File 'C:\Users\Public\win_gpu_foreign.ps1' 2>/dev/null)
    rc=$?
    case $rc in
        0) return 0 ;;
        1) say "  windows-side GPU user: $o"; return 1 ;;
        *) say "  windows probe failed ($o) -- treating as busy"; return 1 ;;
    esac
}

card_clear() {
    ! others_on_card && sh tests/gpu_free.sh > /dev/null 2>&1 && quiet_window && windows_quiet
}

# Wait however long it takes. An earlier sweep exited here instead, and a neighbour that
# came back between arms ended the whole run.
wait_for_card() {
    i=0
    until card_clear; do
        i=$((i + 1))
        [ "$i" -gt 400 ] && { say "== gave up waiting for the card after about 8 h"; return 1; }
        [ $((i % 10)) -eq 1 ] && say "   still waiting for the card (check $i)"
        sleep 30
    done
    return 0
}

# Log, don't abort, on a neighbour arriving mid-run: stage 1's hits are deterministic, so
# the hit set stays valid and only the timing is suspect. Which minutes overlapped is
# exactly what a rate measurement needs to know.
watch_during() {
    while sleep 60; do
        if others_on_card; then
            echo "$(date -u +%H:%M:%S) $1: foreign GPU process while this ran" >> "$WORK/contention.log"
        fi
    done
}

# Every GPU invocation goes through this: gate, start the watcher, run, stop the watcher.
run_gated() {
    label=$1; shift
    wait_for_card || return 1
    watch_during "$label" & _w=$!
    "$@"; _rc=$?
    kill "$_w" 2>/dev/null || true
    return $_rc
}

hits_of() { grep -c '^Y1:' "$1/stage1/hits.ms" 2>/dev/null || echo 0; }

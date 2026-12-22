#!/bin/sh
# 2x2 interleaved A/B on the cooperative Bloom's pass 2:
#   hash source : surv_h (pass 1 stores h, pass 2 reads it sequentially)
#                 gather (the pre-surv_h code: random gather into root_array, recompute h)
#   slices P    : 2 (the cap of 3,000,000 against C217's 3,160,247-entry records)
#                 1 (cap raised to 4,000,000, so one slice covers a record)
# Both hash sources compute the same h, so every arm must give the same hit hash; a difference
# would mean a bug, not a tuning result. Arm order rotates each round against drift.
# The P = 2 arms name cap=3000000 explicitly. They used to encode it by omission, which
# broke the day kBloomMaxSliceEntries was raised to 4,000,000: an empty cap falls back to
# the compiled default, so every "P = 2" arm silently became a second P = 1 arm.
cd /home/kylea/msieve-polyselect || exit 1
rep=build/collision-replay/replay
rounds=${ROUNDS:-5}
win=${WIN:-c217}
out=${OUT:-build/pass2_ab.txt}
# START lets a long sweep run as several foreground batches without restarting the rotation.
case $win in
    c217) n=$(tr -d ' \n' < measurements/20261208_stage1_collision_replay/as4788-n.txt)
          ad=332640; norm=9.796855987424675e32; qmin=4294967296; qmax=4295967296 ;;
    c194) n=$(python3 -I -c "
import json;d=json.load(open('fixtures/stage1/c194_60060_q1e8.json'))
print(d.get('n') or d.get('N') or [v for k,v in d.items() if isinstance(v,str) and len(str(v))>100][0])")
          ad=60060; norm=0; qmin=100000000; qmax=102000000 ;;
esac
[ -n "${APPEND:-}" ] || : > "$out"
r=${START:-1}
last=$((r + rounds - 1))
while [ "$r" -le "$last" ]; do
    case $((r % 4)) in
        1) order="survP2 gathP2 survP1 gathP1" ;;
        2) order="gathP2 survP1 gathP1 survP2" ;;
        3) order="survP1 gathP1 survP2 gathP2" ;;
        *) order="gathP1 survP2 gathP2 survP1" ;;
    esac
    for arm in $order; do
        case $arm in
            survP2) g=""; cap=3000000 ;;
            gathP2) g=1;  cap=3000000 ;;
            survP1) g=""; cap=4000000 ;;
            gathP1) g=1;  cap=4000000 ;;
        esac
        t=0
        until sh tests/gpu_free.sh > /dev/null 2>&1; do
            t=$((t + 1)); [ "$t" -lt 36 ] || { echo "gpu busy; stopping"; exit 1; }; sleep 5
        done
        load=$(cut -d' ' -f1 /proc/loadavg)
        o=$(REPLAY_BLOOM_GATHER=$g REPLAY_BLOOM_SLICE_ENTRIES=$cap \
            timeout 1800 "$rep" count-bloom 2 "$n" "$ad" "$norm" "$qmin" "$qmax" 2>&1)
        # awk's END runs even with no input, so an unconditional printf turned a crashed arm
        # into "0.0" and ${eng:-FAIL} could never fire. Emit nothing when nothing matched.
        eng=$(echo "$o" | sed -n 's/.*engine_ms=\([0-9.]*\).*/\1/p' | awk '{s+=$1; n++} END {if (n) printf "%.1f", s}')
        surv=$(echo "$o" | sed -n 's/.*bloom_survivors=\([0-9]*\).*/\1/p' | awk '{s+=$1} END {print s}')
        peak=$(echo "$o" | sed -n 's/.*bloom_peak_survivors=\([0-9]*\).*/\1/p' | sort -n | tail -1)
        wall=$(echo "$o" | sed -n 's/.*wall=\([0-9.]*\).*/\1/p')
        sha=$(echo "$o" | sed -n 's/.*hit_sha256=\([0-9a-f]\{12\}\).*/\1/p')
        polys=$(echo "$o" | sed -n 's/.*polys=\([0-9]*\).*/\1/p')
        echo "$r $arm ${eng:-FAIL} ${wall:-FAIL} ${surv:-0} ${peak:-0} ${polys:-0} load=$load ${sha:-none}" | tee -a "$out"
    done
    r=$((r + 1))
done

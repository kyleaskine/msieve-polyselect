#!/bin/sh
# Device-side kernel time for the four pass-2 arms, traced with nsys. engine_ms and wall both
# proved useless here: they span host waits, and the box runs the user's ecm clients at load
# 9-12, which doubled engine_ms between two otherwise identical rounds. nsys reads the kernel's
# own start and end on the device, so host contention cannot leak in.
# One lane, so no second lane's launches interleave and only one core spins on a blocking sync.
# The P = 2 arms name cap=3000000 explicitly. They used to encode it by omission, which
# broke the day kBloomMaxSliceEntries was raised to 4,000,000: an empty cap falls back to
# the compiled default, so every "P = 2" arm silently became a second P = 1 arm.
cd /home/kylea/msieve-polyselect || exit 1
rep=build/collision-replay/replay
dir=${DIR:-build/nsys_pass2}
rounds=${ROUNDS:-3}
start=${START:-1}
mkdir -p "$dir"
n=$(tr -d ' \n' < measurements/20261208_stage1_collision_replay/as4788-n.txt)
ad=332640; norm=9.796855987424675e32; qmin=4294967296; qmax=$((4294967296 + 200000))
r=$start
last=$((r + rounds - 1))
while [ "$r" -le "$last" ]; do
    # ARMS=all adds the two engines the Bloom has to beat, on the same ruler.
    case $((r % 4)) in
        1) order="survP2 gathP2 survP1 gathP1" ;;
        2) order="gathP2 survP1 gathP1 survP2" ;;
        3) order="survP1 gathP1 survP2 gathP2" ;;
        *) order="gathP1 survP2 gathP2 survP1" ;;
    esac
    case ${ARMS:-bloom} in
        all) case $((r % 2)) in
                 1) order="packed countfull $order" ;;
                 *) order="$order countfull packed" ;;
             esac ;;
        seen) case $((r % 2)) in
                  1) order="survP1 survP1s28 survP2 survP2s28" ;;
                  *) order="survP2s28 survP2 survP1s28 survP1" ;;
              esac ;;
    esac
    for arm in $order; do
        mode=count-bloom
        bits=""
        case $arm in
            survP1s28) g=""; cap=4000000; bits=28 ;;
            survP2s28) g=""; cap=3000000; bits=28 ;;
            survP2) g=""; cap=3000000 ;;
            gathP2) g=1;  cap=3000000 ;;
            survP1) g=""; cap=4000000 ;;
            gathP1) g=1;  cap=4000000 ;;
            packed)    g=""; cap=""; mode=packed ;;
            countfull) g=""; cap=""; mode=count-full ;;
        esac
        t=0
        until sh tests/gpu_free.sh > /dev/null 2>&1; do
            t=$((t + 1)); [ "$t" -lt 36 ] || { echo "gpu busy; stopping"; exit 1; }; sleep 5
        done
        rm -f "$dir/$arm-$r.nsys-rep" "$dir/$arm-$r.sqlite"
        REPLAY_BLOOM_GATHER=$g REPLAY_BLOOM_SLICE_ENTRIES=$cap REPLAY_BLOOM_SEEN_BITS=$bits \
            nsys profile -t cuda --force-overwrite true -o "$dir/$arm-$r" \
            "$rep" "$mode" 1 "$n" "$ad" "$norm" "$qmin" "$qmax" \
            > "$dir/$arm-$r.log" 2>&1
        echo "$r $arm $(cut -d' ' -f1 /proc/loadavg) $(sed -n 's/.*hit_sha256=\([0-9a-f]\{12\}\).*/\1/p' "$dir/$arm-$r.log")"
    done
    r=$((r + 1))
done

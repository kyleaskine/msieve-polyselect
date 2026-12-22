#!/bin/sh
cd /home/kylea/msieve-polyselect || exit 1
rep=build/collision-replay/replay
n=$(tr -d ' \n' < measurements/20261208_stage1_collision_replay/as4788-n.txt)
out=build/grid_ab.txt
# The PID exemption comes from the caller, never from the file: CLAUDE.md allows
# GPU_FREE_IGNORE_PIDS only for a process the user has said will not reach the GPU, and a
# baked-in PID would exempt whatever later inherits that number -- an msieve -nc2, say.
: > "$out"
r=1
while [ "$r" -le 6 ]; do
    case $((r % 3)) in
        1) order="packed bloom288 bloom144" ;;
        2) order="bloom288 bloom144 packed" ;;
        *) order="bloom144 packed bloom288" ;;
    esac
    for arm in $order; do
        case $arm in
            packed)   m=packed;      blocks="" ;;
            bloom288) m=count-bloom; blocks=288 ;;
            bloom144) m=count-bloom; blocks=144 ;;
        esac
        t=0
        until GPU_FREE_IGNORE_PIDS=${GPU_FREE_IGNORE_PIDS:-} sh tests/gpu_free.sh > /dev/null 2>&1; do
            t=$((t + 1)); [ "$t" -lt 36 ] || { echo "gpu busy"; exit 1; }; sleep 5
        done
        load=$(cut -d' ' -f1 /proc/loadavg)
        o=$(REPLAY_BLOOM_BLOCKS=$blocks timeout 1800 "$rep" "$m" 2 "$n" 332640 9.796855987424675e32 4294967296 4295967296 2>&1)
        echo "$r $arm $(echo "$o" | sed -n 's/.*wall=\([0-9.]*\).*/\1/p') load=$load $(echo "$o" | sed -n 's/.*hit_sha256=\([0-9a-f]\{12\}\).*/\1/p')" >> "$out"
    done
    r=$((r + 1))
done
echo done

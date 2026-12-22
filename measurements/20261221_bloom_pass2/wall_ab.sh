#!/bin/sh
# Two-lane wall clock, which is the number that decides whether any of this ships: the
# filter is one phase of the engine, the engine is one part of the run, and at two lanes
# one lane's transform overlaps the other's filter. Device time cannot answer this.
#
# packed    - the engine in production today
# countfull - the two-bit table, kept as the method control: it lost 0.80x on C194 and 0.87x
#             on C217 when this was last measured, so reproducing that says the method works
# bloom     - the cooperative filter, with P = 1, surv_h, uint4 clears and record chunking
#
# Arm order rotates each round so a drift cannot favour one arm.
cd /home/kylea/msieve-polyselect || exit 1
rep=build/collision-replay/replay
rounds=${ROUNDS:-5}
start=${START:-1}
out=${OUT:-build/wall_ab.txt}
wins=${WINS:-"c172 c194 c217"}
[ -n "${APPEND:-}" ] || : > "$out"
c194=$(python3 -I -c "
import json;d=json.load(open('fixtures/stage1/c194_60060_q1e8.json'))
print(d.get('n') or d.get('N') or [v for k,v in d.items() if isinstance(v,str) and len(str(v))>100][0])")
c217=$(tr -d ' \n' < measurements/20261208_stage1_collision_replay/as4788-n.txt)
c172=$(sed -n 's/^n_c172=//p' tools/bench_box.sh)
r=$start
last=$((r + rounds - 1))
while [ "$r" -le "$last" ]; do
    case $((r % 3)) in
        1) order="packed countfull bloom" ;;
        2) order="countfull bloom packed" ;;
        *) order="bloom packed countfull" ;;
    esac
    for w in $wins; do
        case $w in
            c172) n=$c172; ad=2520;   norm=0; qmin=150000000;  qmax=152000000 ;;
            c194) n=$c194; ad=60060;  norm=0; qmin=100000000;  qmax=102000000 ;;
            c217) n=$c217; ad=332640; norm=9.796855987424675e32; qmin=4294967296; qmax=4295967296 ;;
        esac
        for arm in $order; do
            case $arm in
                packed)    m=packed ;;
                countfull) m=count-full ;;
                bloom)     m=count-bloom ;;
            esac
            t=0
            until GPU_MEM_MAX=${GPU_MEM_MAX:-3400} sh tests/gpu_free.sh > /dev/null 2>&1; do
                t=$((t + 1)); [ "$t" -lt 36 ] || { echo "gpu busy; stopping"; exit 1; }; sleep 5
            done
            o=$(timeout 1800 "$rep" "$m" 2 "$n" "$ad" "$norm" "$qmin" "$qmax" 2>&1)
            echo "$r $w $arm $(echo "$o" | sed -n 's/.*wall=\([0-9.]*\).*/\1/p')" \
                 "$(echo "$o" | sed -n 's/.*polys=\([0-9]*\).*/\1/p')" \
                 "$(echo "$o" | sed -n 's/.*hit_sha256=\([0-9a-f]\{12\}\).*/\1/p')" \
                 "load=$(cut -d' ' -f1 /proc/loadavg)" | tee -a "$out"
        done
    done
    r=$((r + 1))
done

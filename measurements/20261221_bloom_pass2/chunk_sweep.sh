#!/bin/sh
# Filter cost against records per table fill. Unlike the cap, this one is predicted to have an
# interior optimum: the clear saved goes as (1 - 1/R) while pass-1 false positives go as the
# dup Bloom's fill squared, hence as R squared. The model in this measurement's README puts
# C194's best R at 2 to 3 and calls R = 5 a net loss; this is the test of that.
cd /home/kylea/msieve-polyselect || exit 1
rep=build/collision-replay/replay
dir=${DIR:-build/nsys_chunk}
rounds=${ROUNDS:-3}
start=${START:-1}
win=${WIN:-c194}
Rs=${RS:-"1 2 3 4 5"}
mkdir -p "$dir"
case $win in
    c194) n=$(python3 -I -c "
import json;d=json.load(open('fixtures/stage1/c194_60060_q1e8.json'))
print(d.get('n') or d.get('N') or [v for k,v in d.items() if isinstance(v,str) and len(str(v))>100][0])")
          ad=60060; norm=0; qmin=100000000; qmax=100400000 ;;
    c217) n=$(tr -d ' \n' < measurements/20261208_stage1_collision_replay/as4788-n.txt)
          ad=332640; norm=9.796855987424675e32; qmin=4294967296; qmax=$((4294967296 + 200000)) ;;
    c172) n=$(sed -n 's/^n_c172=//p' tools/bench_box.sh)
          ad=2520; norm=0; qmin=150000000; qmax=150400000 ;;
esac
r=$start
last=$((r + rounds - 1))
while [ "$r" -le "$last" ]; do
    case $((r % 2)) in
        1) order=$Rs ;;
        *) order=$(for c in $Rs; do echo "$c"; done | tac | tr '\n' ' ') ;;
    esac
    for R in $order; do
        t=0
        until GPU_MEM_MAX=${GPU_MEM_MAX:-3400} sh tests/gpu_free.sh > /dev/null 2>&1; do
            t=$((t + 1)); [ "$t" -lt 36 ] || { echo "gpu busy; stopping"; exit 1; }; sleep 5
        done
        REPLAY_BLOOM_CHUNK_RECORDS=$R \
        # --force-overwrite replaces only the .nsys-rep. A stale .sqlite beside it makes the
        # summariser skip the export and read the previous run, so delete both.
        rm -f "$dir/cap$R-$r.nsys-rep" "$dir/cap$R-$r.sqlite"
            nsys profile -t cuda --force-overwrite true -o "$dir/cap$R-$r" \
            "$rep" count-bloom 1 "$n" "$ad" "$norm" "$qmin" "$qmax" > "$dir/cap$R-$r.log" 2>&1
        echo "$r R=$R $(sed -n 's/.*bloom_pass1_survivors=\([0-9]*\) bloom_pass1_peak=\([0-9]*\).*/p1=\1 peak=\2/p' "$dir/cap$R-$r.log")" \
             "$(sed -n 's/.*hit_sha256=\([0-9a-f]\{12\}\).*/\1/p' "$dir/cap$R-$r.log")"
    done
    r=$((r + 1))
done

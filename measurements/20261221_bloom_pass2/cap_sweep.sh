#!/bin/sh
# The cost of the filter against entries a slice, by sweeping the one number that sets it.
# The cap does not scale a slice smoothly: bloom_slice_bits doubles P until a slice fits, so
# a record of R entries gives slices of R, R/2, R/4, ... and the caps below are chosen to land
# on each. Sweeping downward is all this window can do - P = 1 already puts the whole record
# in one slice, so slices larger than R need a job with larger records.
#   C217 record_size = 3,160,247   C194 record_size = 680,825
cd /home/kylea/msieve-polyselect || exit 1
rep=build/collision-replay/replay
dir=${DIR:-build/nsys_cap}
rounds=${ROUNDS:-5}
start=${START:-1}
win=${WIN:-c217}
mkdir -p "$dir"
case $win in
    c217) n=$(tr -d ' \n' < measurements/20261208_stage1_collision_replay/as4788-n.txt)
          ad=332640; norm=9.796855987424675e32; qmin=4294967296; qmax=$((4294967296 + 200000))
          caps="4000000 3000000 1500000 700000 350000" ;;
    c194) n=$(python3 -I -c "
import json;d=json.load(open('fixtures/stage1/c194_60060_q1e8.json'))
print(d.get('n') or d.get('N') or [v for k,v in d.items() if isinstance(v,str) and len(str(v))>100][0])")
          ad=60060; norm=0; qmin=100000000; qmax=100400000
          caps="1000000 600000 300000 150000" ;;
esac
r=$start
last=$((r + rounds - 1))
while [ "$r" -le "$last" ]; do
    # Reverse the sweep on alternate rounds so a drift cannot masquerade as a trend in P.
    case $((r % 2)) in
        1) order=$caps ;;
        *) order=$(for c in $caps; do echo "$c"; done | tac | tr '\n' ' ') ;;
    esac
    for cap in $order; do
        t=0
        until sh tests/gpu_free.sh > /dev/null 2>&1; do
            t=$((t + 1)); [ "$t" -lt 36 ] || { echo "gpu busy; stopping"; exit 1; }; sleep 5
        done
        REPLAY_BLOOM_SLICE_ENTRIES=$cap REPLAY_BLOOM_DEBUG=1 \
        # --force-overwrite replaces only the .nsys-rep. A stale .sqlite beside it makes the
        # summariser skip the export and read the previous run, so delete both.
        rm -f "$dir/cap$cap-$r.nsys-rep" "$dir/cap$cap-$r.sqlite"
            nsys profile -t cuda --force-overwrite true -o "$dir/cap$cap-$r" \
            "$rep" count-bloom 1 "$n" "$ad" "$norm" "$qmin" "$qmax" \
            > "$dir/cap$cap-$r.log" 2>&1
        echo "$r cap=$cap $(sed -n 's/.*slice_bits=\([0-9]*\) P=\([0-9]*\).*/P=\2/p' "$dir/cap$cap-$r.log" | head -1)" \
             "$(sed -n 's/.*bloom_pass1_survivors=\([0-9]*\) bloom_pass1_peak=\([0-9]*\).*/p1=\1 peak=\2/p' "$dir/cap$cap-$r.log")" \
             "$(sed -n 's/.*hit_sha256=\([0-9a-f]\{12\}\).*/\1/p' "$dir/cap$cap-$r.log")"
    done
    r=$((r + 1))
done

#!/bin/sh
# The band comparison alone (README.md here), for each a_d given, in turn, once its unit
# is in runs/as3366_c208_q2/stage1/hits.log: its hits above 2^32 and below 2^32 (from
# runs/as3366_c208/import/hits.poly) at effort 0 on the CPU port, then band_e0.py into
# band_e0_<a_d>.txt. 3 threads, nice 19, no GPU. The scratch goes once each is done.
#
#   sh measurements/20261115_as3366/band_units.sh A_D [A_D ...]
cd /home/kylea/msieve-polyselect || exit 1
d=measurements/20261115_as3366
log=runs/as3366_c208_q2/stage1/hits.log
n=$(grep -m1 '^n: ' runs/as3366_c208/results/best.poly | cut -c4-)
say() { echo "band_units: $* ($(date '+%F %T'))"; }
for ad in "$@"; do
    w=build/band_u$ad
    mkdir -p $w
    until python3 $d/unit_hits.py $log $ad > $w/new.poly 2> /dev/null; do sleep 300; done
    awk -v n="$n" 'BEGIN { RS = ""; ORS = "\n\n" } { print "n: " n "\n" $0 }' $w/new.poly > $w/new.ms
    awk -v ad="$ad" 'BEGIN { RS = ""; ORS = "\n\n" } $0 ~ ("(^|\n)c5: " ad "(\n|$)")' \
        runs/as3366_c208/import/hits.poly > $w/old.ms
    say "a_d $ad: $(grep -c '^n: ' $w/new.ms) hits above 2^32, $(grep -c '^n: ' $w/old.ms) below"
    nice -n 19 build/polyselect sopt -cpu -sopteffort 0 -t 3 $w/new.ms > $w/new.e0 2> $w/new.err &&
        nice -n 19 build/polyselect sopt -cpu -sopteffort 0 -t 3 $w/old.ms > $w/old.e0 2> $w/old.err &&
        nice -n 19 python3 $d/band_e0.py $w/old.e0 $w/new.e0 "below 2^32" "2^32..2^33" > $d/band_e0_$ad.txt ||
        { say "a_d $ad: failed; see $w"; continue; }
    say "a_d $ad: $(grep -E 'pooled best (1000|10000) ' $d/band_e0_$ad.txt | tr '\n' ';')"
    rm -rf "${w:?}"
done
say "done"

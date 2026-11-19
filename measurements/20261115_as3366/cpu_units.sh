#!/bin/sh
# Root optimization on the CPU of each finished coefficient above 2^32, while stage 1
# has the GPU (README.md here; the user's suggestion, 2026-11-16). For each a_d given,
# in turn: wait for its unit in runs/as3366_c208_q2/stage1/hits.log; take its hits
# (unit_hits.py, with n); polyselect import --cpu into runs/as3366_q2_u<a_d>; then
# polyselect ropt --cpu with the C207's job parameters and a funnel the CPU can do (the
# CPU sieve is about 365 times slower than the GPU's: 9e7 cells/s on 3 threads):
# the best 1000 by e0 resoptimized at effort 50, 12 seeds, breadth only
# (--depth-seeds 0) and one murphy family. With --old, also the coefficient's hits
# below 2^32 at effort 0 on the CPU port, and band_e0.py's comparison of the two. Every
# step at 3 threads and nice 19, so stage 1's host thread keeps its core. No GPU.
#
#   sh measurements/20261115_as3366/cpu_units.sh [--old] A_D [A_D ...]
cd /home/kylea/msieve-polyselect || exit 1
d=measurements/20261115_as3366
log=runs/as3366_c208_q2/stage1/hits.log
n=$(grep -m1 '^n: ' runs/as3366_c208/results/best.poly | cut -c4-)
say() { echo "cpu_units: $* ($(date '+%F %T'))"; }
for ad in "$@"; do
    old=0
    case $ad in --old) continue ;; esac
    for a in "$@"; do [ "$a" = --old ] && old=1; done
    w=build/cpu_u$ad
    mkdir -p $w
    until python3 $d/unit_hits.py $log $ad > $w/hits.poly 2> /dev/null; do sleep 300; done
    python3 - "$n" $w/hits.poly $w/hits.ms <<'PY'
import sys
n, src, dst = sys.argv[1:]
recs = [r for r in open(src).read().split('\n\n') if r.strip()]
with open(dst, 'w') as f:
    for r in recs:
        f.write('n: %s\n%s\n\n' % (n, r.strip('\n')))
print('%d hits' % len(recs))
PY
    say "a_d $ad: unit committed; $(grep -c '^n: ' $w/hits.ms) hits"
    run=runs/as3366_q2_u$ad
    nice -n 19 build/polyselect import --run-dir $run --input $w/hits.ms --sopt-threads 3 --cpu > $run.import.out 2>&1 ||
        { say "a_d $ad: import failed; see $run.import.out"; continue; }
    say "a_d $ad: import done"
    nice -n 19 build/polyselect ropt --run-dir $run --params job:33,34,16,80000000 --lattice 16,32768 \
        --qband 80000000,500000000,7 --seeds 12 --depth-seeds 0 --murphy-seeds 1 --cpu \
        --workers 1 --ropt-threads 3 --sopt-threads 3 --score-threads 3 > $run.ropt.out 2>&1 ||
        { say "a_d $ad: ropt failed; see $run.ropt.out"; continue; }
    say "a_d $ad: ropt done: $(grep -E '^Score:' $run.ropt.out)"
    if [ $old -eq 1 ]; then
        awk -v ad="$ad" 'BEGIN { RS = ""; ORS = "\n\n" } $0 ~ ("(^|\n)c5: " ad "(\n|$)")' \
            runs/as3366_c208/import/hits.poly > $w/old.ms
        nice -n 19 build/polyselect sopt -cpu -sopteffort 0 -t 3 $w/old.ms > $w/old.e0 2> $w/old.err &&
            nice -n 19 python3 $d/band_e0.py $w/old.e0 $run/import/e0.txt "below 2^32" "2^32..2^33" > $d/band_e0_$ad.txt
        say "a_d $ad: band comparison: $(tail -n 1 $d/band_e0_$ad.txt)"
    fi
done
say "done"

#!/bin/sh
# Stage 2/3 of AS3366's C208 on the hits of its last two coefficients above 2^32 alone
# (a_d 2882880 and 3243240, special-q 2^32..2^33; README.md here; the user, 2026-11-17:
# "only run stage 2 and 3 on the new polys ... with fewer polys going in than default
# given it's a subset"), into runs/as3366_c208_last2. Run after stage1_hi.sh has exited.
# Both units must be committed in runs/as3366_c208_q2/stage1/hits.log (union_ms.py
# with A_D arguments refuses otherwise). Then, each after two quiet minutes and the GPU
# check, polyselect import and polyselect ropt with the union's job parameters, so the
# scores compare with its winner (1.804737e9).
#
# The funnel, smaller than the default (1000 / 300 / 16 / 4): in the union run
# (union_funnel.txt) the 7 new bands held 399 of the best 1000 by e0 and 146 of the 313
# searches, about 57 and 21 a band. Two bands would get about 115 and 42 in an 18-band
# union run. These give twice that, 250 extracted and 75 seeds, and 8 depth searches
# (about a tenth of the searches, where the union deepened a twentieth: its winner was
# 6th at breadth). Murphy keeps its 4.
cd /home/kylea/msieve-polyselect || exit 1
d=measurements/20261115_as3366
log=runs/as3366_c208_q2/stage1/hits.log
run=runs/as3366_c208_last2
w=build/as3366_last2
say() { echo "last2: $* ($(date '+%F %T'))"; }
n=$(grep -m1 '^n: ' runs/as3366_c208/results/best.poly | cut -c4-)
[ -n "$n" ] || { say "no N"; exit 1; }
mkdir -p $w
nice -n 19 python3 $d/union_ms.py $log "$n" 2882880 3243240 > $w/last2.ms 2> $w/union_ms.err ||
    { say "union_ms.py failed"; cat $w/union_ms.err; exit 1; }
cat $w/union_ms.err
say "input: $(grep -c '^n: ' $w/last2.ms) hits, $(du -h $w/last2.ms | cut -f1)"
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
sh tests/gpu_free.sh || { say "GPU not free"; exit 1; }
start=$(date +%s)
nice -n 19 build/polyselect import --run-dir $run --input $w/last2.ms --sopt-threads 8 > $run.import.out 2>&1
rc=$?
say "import exit $rc, $(( $(date +%s) - start )) s wall"
[ $rc -eq 0 ] || { tail -n 5 $run.import.out; exit 1; }
cat $run/import/raw.json
rm -rf "${w:?}"
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
sh tests/gpu_free.sh || { say "GPU not free"; exit 1; }
start=$(date +%s)
nice -n 19 build/polyselect ropt --run-dir $run --params job:33,34,16,80000000 \
    --lattice 16,32768 --qband 80000000,500000000,7 --extract 250 --seeds 75 --depth-seeds 8 \
    --workers 2 --ropt-threads 2 --sopt-threads 8 --score-threads 8 > $run.ropt.out 2>&1
rc=$?
say "ropt exit $rc, $(( $(date +%s) - start )) s wall"
tail -n 6 $run.ropt.out
say "done; the GPU is free for the user"
exit $rc

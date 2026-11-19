#!/bin/sh
# Stage 2/3 of AS3366's C208 on both corpora (README.md here; the user, 2026-11-17):
# the msieve-s corpus below 2^32 (msieve.dat.ms, 1,363,534 hits) and every unit stage 1
# committed above 2^32 in runs/as3366_c208_q2, into runs/as3366_c208_union. It waits
# for stage 1 to exit (one SIGINT at 09:18 asked it to stop after 2522520), builds the
# input in build/as3366_union (union_ms.py: an interrupted stage 1 exports no hits.ms),
# then, each after two quiet minutes and the GPU check, polyselect import and
# polyselect ropt with the C207's job parameters (as import.sh and ropt.sh did). The
# input goes once the import is done: the run keeps the deduplicated corpus.
# Afterwards the GPU is the user's; nothing restarts stage 1.
cd /home/kylea/msieve-polyselect || exit 1
d=measurements/20261115_as3366
old=/home/kylea/code/polyselect-distributed/polylocal-work/f85839f8-94c3-4f06-a9c0-a81c82e670bb/msieve.dat.ms
log=runs/as3366_c208_q2/stage1/hits.log
run=runs/as3366_c208_union
w=build/as3366_union
say() { echo "union: $* ($(date '+%F %T'))"; }
while pgrep -f "^[^ ]*polyselect[^ ]* stage1 --run-dir runs/as3366_c208_q2 " > /dev/null; do sleep 60; done
say "stage 1 has exited: $(tail -n 1 runs/as3366_c208_q2.out)"
n=$(grep -m1 '^n: ' runs/as3366_c208/results/best.poly | cut -c4-)
[ -n "$n" ] || { say "no N"; exit 1; }
mkdir -p $w
cp $old $w/union.ms || { say "copy failed"; exit 1; }
nice -n 19 python3 $d/union_ms.py $log "$n" >> $w/union.ms 2> $w/union_ms.err || { say "union_ms.py failed"; cat $w/union_ms.err; exit 1; }
cat $w/union_ms.err
say "input: $(grep -c '^n: ' $w/union.ms) hits, $(du -h $w/union.ms | cut -f1)"
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
sh tests/gpu_free.sh || { say "GPU not free"; exit 1; }
start=$(date +%s)
nice -n 19 build/polyselect import --run-dir $run --input $w/union.ms --sopt-threads 8 > $run.import.out 2>&1
rc=$?
say "import exit $rc, $(( $(date +%s) - start )) s wall"
[ $rc -eq 0 ] || { tail -n 5 $run.import.out; exit 1; }
cat $run/import/raw.json
rm -rf "${w:?}"
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
sh tests/gpu_free.sh || { say "GPU not free"; exit 1; }
start=$(date +%s)
nice -n 19 build/polyselect ropt --run-dir $run --params job:33,34,16,80000000 \
    --lattice 16,32768 --qband 80000000,500000000,7 \
    --workers 2 --ropt-threads 2 --sopt-threads 8 --score-threads 8 > $run.ropt.out 2>&1
rc=$?
say "ropt exit $rc, $(( $(date +%s) - start )) s wall"
tail -n 6 $run.ropt.out
say "done; the GPU is free for the user"
exit $rc

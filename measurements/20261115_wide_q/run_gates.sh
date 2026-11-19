#!/bin/sh
# 64-bit special-q's GPU checks (README.md here), once the GPU has been quiet for 2
# minutes: make test-gpu, make gate-stage1 (its five steps, wide included), then the C194
# slice (a_d 60060, special-q 1e8..1.1e8, the q1e8 golden's window) timed in five
# interleaved pairs, the committed tree (build/base_src, git archive of HEAD) against
# this one, each pair's hits compared. Each GPU run checks tests/gpu_free.sh first.
cd /home/kylea/msieve-polyselect || exit 1
d=measurements/20261115_wide_q
w=build/wide_q_ab
# the GPU check, retried for up to 3 minutes: the last step's own utilization takes a
# while to fade from nvidia-smi's reading (as tests/gate_stage1.sh's gpu_wait); the
# linear-algebra check is never skipped
gpu_ready() {
    tries=0
    until sh tests/gpu_free.sh > /dev/null; do
        tries=$((tries + 1))
        [ "$tries" -lt 36 ] || { sh tests/gpu_free.sh; return 1; }
        sleep 5
    done
}
# first the wide-funnel ropt must have exited: its CPU-only steps can look idle to the GPU check
while pgrep -f "^build/polyselect ropt --run-dir runs/as3366_c208_wide" > /dev/null; do sleep 60; done
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
echo "== make test-gpu $(date '+%F %T')"
gpu_ready && nice -n 19 make test-gpu > $d/test_gpu.txt 2>&1; echo "test-gpu exit $?"
tail -n 3 $d/test_gpu.txt
echo "== make gate-stage1 $(date '+%F %T')"
gpu_ready && nice -n 19 make gate-stage1 > $d/gate_stage1.txt 2>&1; echo "gate-stage1 exit $?"
grep '^gate_stage1:' $d/gate_stage1.txt
echo "== A/B $(date '+%F %T')"
n=$(sed -n 's/^  "n": "\([0-9]*\)",$/\1/p' fixtures/stage1/c194_60060_q1e8.json)
mkdir -p $w
printf 'round\tbuild\twall\tuser\tsys\tpolys\n' > $d/ab.tsv
for r in 1 2 3 4 5; do
    for b in base new; do
        bin=build/polyselect
        [ $b = base ] && bin=build/base_src/build/polyselect
        out=$w/${b}_$r
        rm -rf "${out:?}"
        gpu_ready || { echo "GPU not free"; exit 1; }
        t=$( { /usr/bin/time -f '%e\t%U\t%S' nice -n 19 $bin stage1 --run-dir $out --n "$n" --min-coeff 60060 \
                 --max-coeff 60060 --qmin 100000000 --qmax 110000000 > $out.out 2>&1; } 2>&1 )
        printf '%s\t%s\t%s\t%s\n' $r $b "$t" "$(grep -c '^n: ' $out/stage1/hits.ms)" >> $d/ab.tsv
    done
    if cmp -s $w/base_$r/stage1/hits.ms $w/new_$r/stage1/hits.ms; then echo "round $r: hits identical"; else echo "round $r: hits DIFFER"; fi
done
cat $d/ab.tsv
echo "== done $(date '+%F %T')"

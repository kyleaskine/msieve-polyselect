#!/bin/sh
# The third review's GPU checks (README.md here, "Third review"), once the GPU has been
# quiet for 2 minutes: make test-gpu, make gate-stage1 (its five steps), then the C194
# slice (a_d 60060, special-q 1e8..1.1e8) timed in five interleaved rounds of two
# builds: the split layout as the second review left it (build/review3/polyselect_split,
# copied before this change) and this one, whose narrow transforms call msieve's gcd32
# with no q >> 32 test. Each round's hits are compared. Each GPU run checks
# tests/gpu_free.sh first; times go through /usr/bin/time -o.
cd /home/kylea/msieve-polyselect || exit 1
d=measurements/20261115_wide_q
w=build/review3/ab
gpu_ready() {
    tries=0
    until sh tests/gpu_free.sh > /dev/null; do
        tries=$((tries + 1))
        [ "$tries" -lt 36 ] || { sh tests/gpu_free.sh; return 1; }
        sleep 5
    done
}
# first until tests/gpu_free.sh passes (queued 2026-11-18 behind the user's msieve -nc2
# -nc3), a minute at a time for up to 24 h, then two quiet minutes
i=0
until sh tests/gpu_free.sh > /dev/null 2>&1; do
    i=$((i + 1))
    [ "$i" -lt 1440 ] || { echo "the GPU wasn't free for 24 h"; exit 1; }
    sleep 60
done
echo "gpu_free passed $(date '+%F %T')"
sh measurements/20261115_backups/wait_quiet.sh 2 1440 || exit 1
echo "== make test-gpu $(date '+%F %T')"
gpu_ready && nice -n 19 make test-gpu > $d/review3_test_gpu.txt 2>&1; echo "test-gpu exit $?"
tail -n 3 $d/review3_test_gpu.txt
echo "== make gate-stage1 $(date '+%F %T')"
gpu_ready && nice -n 19 make gate-stage1 > $d/review3_gate_stage1.txt 2>&1; echo "gate-stage1 exit $?"
grep '^gate_stage1:' $d/review3_gate_stage1.txt
echo "== A/B $(date '+%F %T')"
n=$(sed -n 's/^  "n": "\([0-9]*\)",$/\1/p' fixtures/stage1/c194_60060_q1e8.json)
[ -n "$n" ] || { echo "no N"; exit 1; }
mkdir -p $w
printf 'round\tbuild\twall\tuser\tsys\tpolys\n' > $d/review3_ab.tsv
for r in 1 2 3 4 5; do
    order="split new"
    [ $((r % 2)) -eq 0 ] && order="new split"
    for b in $order; do
        case $b in
            split) bin=build/review3/polyselect_split ;;
            new) bin=build/polyselect ;;
        esac
        out=$w/${b}_$r
        rm -rf "${out:?}"
        gpu_ready || { echo "GPU not free"; exit 1; }
        /usr/bin/time -o $out.time -f '%e\t%U\t%S' nice -n 19 $bin stage1 --run-dir $out --n "$n" --min-coeff 60060 \
            --max-coeff 60060 --qmin 100000000 --qmax 110000000 > $out.out 2>&1
        printf '%s\t%s\t%s\t%s\n' $r $b "$(cat $out.time)" "$(grep -c '^n: ' $out/stage1/hits.ms)" >> $d/review3_ab.tsv
    done
    if cmp -s $w/split_$r/stage1/hits.ms $w/new_$r/stage1/hits.ms; then
        echo "round $r: hits identical"
    else
        echo "round $r: hits DIFFER"
    fi
done
cat $d/review3_ab.tsv
awk -F'\t' 'NR > 1 { s[$2] += $3; c[$2]++ } END { for (b in s) printf "%s: mean %.2f s over %d\n", b, s[b] / c[b], c[b] }' \
    $d/review3_ab.tsv
echo "== done $(date '+%F %T')"

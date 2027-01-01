#!/bin/sh
# Queue item 4 / code-review finding 8: exercise the realizable-skew note's ABOVE-ceiling
# branches in a real results/report.txt, end to end.
#
# No GPU and no large fixtures: this reuses tests/crash_driver.sh's trick of feeding the
# committed C188 e0 sample (fixtures/numeric/c188_e0_sample.txt) through a cut-down CPU
# pipeline, which completes in seconds. Each case gets its OWN run directory because
# check_pipeline_signature refuses a run whose scoring settings changed -- --lattice and
# --qband reach the scorer (score_args, -lattice/-qband), so a different ceiling is a
# different run by construction, which is why re-exporting an existing run cannot do this.
#
# The ceiling is (2^logI / J) * qmin, a function of the flags alone, so each branch is
# selected by choosing logI, J and qmin against the pool's measured skews.
set -e
cd /home/kylea/msieve-polyselect
work=build/adtest2/skew
bin=build/polyselect
rm -rf "$work"; mkdir -p "$work"

awk '/^### Input raw/ { inb = 1; nb++; if (nb > 200) exit; next }
     /^### Size-optimized/ { inb = 0; print ""; next }
     inb && /^# / { sub(/^# /, ""); print }' fixtures/numeric/c188_e0_sample.txt > "$work/raw.poly"
awk 'BEGIN { RS = ""; ORS = "\n\n" } NR <= 10' "$work/raw.poly" > "$work/repeat.poly"
cat "$work/repeat.poly" >> "$work/raw.poly"

# one case: name, lattice, qband -> prints the report line it produced
case_run() {
    name=$1; lat=$2; qb=$3; qmin=${3%%,*}
    run=$work/$name
    rm -rf "$run"
    $bin import --run-dir "$run" --input "$work/raw.poly" --cpu --sopt-threads 4 \
        >> "$work/$name.out" 2>&1
    $bin ropt --run-dir "$run" --cpu --workers 2 --sopt-threads 4 --score-threads 4 \
        --params "job:32,33,15,$qmin" --lattice "$lat" --qband "$qb" \
        --extract 6 --resopt-effort 5 --seeds 2 --budget 0.5 --maxlines 100 \
        --maxcells 1e7 --depth-maxcells 3e7 --depth-seeds 2 --murphy-seeds 1 \
        --rerank 4 --keep 4 --score-top 3 --finalists 3 >> "$work/$name.out" 2>&1
    printf "%-16s lattice %-12s qmin %-10s -> " "$name" "$lat" "$qmin"
    grep -i "Realizable skew" "$run/results/report.txt" || echo "(NO LINE)"
}

# Pool skews first, so the later ceilings are chosen against real numbers rather than guessed.
case_run probe 15,16384 50000000,230000000,7
echo
echo "--- pool skews from the probe ---"
python3 -I -c "
import json
s = json.load(open('$work/probe/results/summary.json'))
f = s['finalists']
sk = sorted(abs(r['poly']['skew']) for r in f if r['score'] > 0)
print('  finalists with a positive score:', len(sk))
print('  skews:', ' '.join('%.4g' % x for x in sk))
print('  winner skew: %.4g' % abs(f[0]['poly']['skew']))
"

echo
echo "--- branch cases, each in its own run directory ---"
# ceiling = (2^logI / J) * qmin, against a winner at 9.399e+06 and a pool spanning
# 7.446e+06 .. 1.847e+08.
#   flat     factor 2, qmin 3.0e6  -> ceiling 6.0e6,  ratio 1.57  (1 < r <= 2)
#   nothing  factor 2, qmin 1.5e6  -> ceiling 3.0e6,  ratio 3.13, and 3.0e6 is below the
#                                     whole pool, so no finalist is under it
#   lead     a high qmin to pull a high-skew polynomial to the top, with J widened so the
#            ceiling stays far below it and the low-skew finalists remain under it.
#            THIS ONE DOES NOT WORK: the winner stays at 9.399e+06, inside the ceiling, so
#            the case lands on the "within it" branch and exercises nothing `probe` did not.
#            The band does not change which polynomial wins, only how it is scored, and this
#            fixture has no finalist that a band makes both top-scoring and high-skew: its
#            pool spans 7.446e6-1.847e8, the low cluster within 1.26x of the winner and the
#            high cluster never leading. Three other bands were tried with the same result
#            (3,230000000,7; 10000000,50000000,7; 100000,1000000,7). Kept as a recorded
#            negative; the lead branch stays unit-tested only. See skew_branches.txt.
case_run flat    15,16384  3000000,230000000,7
case_run nothing 15,16384  1500000,230000000,7
case_run lead    15,819200 500000000,2000000000,7

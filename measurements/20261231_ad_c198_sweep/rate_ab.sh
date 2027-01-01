#!/bin/sh
# Does stage 1's hit rate depend on a_d, or did it rise overnight because the CPU quieted?
# The four arms ran in chronological order and their rates rose monotonically with time, so
# a_d and time are confounded. Five interleaved pairs over one narrow window separate them
# (CLAUDE.md: A/B timing means at least five interleaved pairs; wall clock, not steady_clock).
set -e
cd /home/kylea/msieve-polyselect
N=$(cat build/adtest_c198/N.txt)
NORM=1.0041708600864063e+30
mkdir -p build/adtest_c198/rate
out=build/adtest_c198/rate_ab.tsv
printf "pair\ta_d\thits\tseconds\thits_per_s\n" > "$out"
for i in 1 2 3 4 5; do
    for a in 55440 720720; do
        d=build/adtest_c198/rate/p${i}_$a
        rm -rf "$d"
        # The previous run's VRAM is not always released by the time the next gate
        # check reads it, and gpu_free.sh fails on memory as well as utilization. Let it
        # settle, and retry a few times, so a transient does not end a 15-minute test.
        sleep 10
        g=0
        until sh tests/gpu_free.sh > /dev/null 2>&1; do
            g=$((g + 1))
            [ "$g" -gt 20 ] && { echo "card busy for 5 min, stopping at pair $i"; exit 1; }
            sleep 15
        done
        t0=$(date +%s)
        build/polyselect stage1 --run-dir "$d" --n "$N" \
            --coeff-list "build/adtest_c198/coeff_$a.txt" \
            --stage1-norm "$NORM" --qmin 1000000000 --qmax 1050000000 \
            > "$d.out" 2>&1 || true
        t1=$(date +%s)
        h=$(grep -c '^Y1:' "$d/stage1/hits.ms" 2>/dev/null || echo 0)
        s=$((t1 - t0))
        printf "%d\t%d\t%d\t%d\t%.2f\n" "$i" "$a" "$h" "$s" \
            "$(echo "$h $s" | awk '{print ($2>0)?$1/$2:0}')" >> "$out"
        [ "$h" -gt 100 ] || { echo "pair $i a_d $a produced $h hits: stopping"; exit 1; }
        echo "pair $i  a_d $a  $h hits in ${s}s"
        rm -rf "$d"   # only the rate matters here; the arms hold the exp_E data
    done
done
echo "== rate A/B complete $(date -u +%H:%M:%S)"

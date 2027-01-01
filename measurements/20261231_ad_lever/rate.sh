#!/bin/sh
# Phase 1 (queue items 1 and 2): does stage 1's hit rate depend on a_d, and does the
# dependence saturate above 720720?
#
# The published sweep's r = 0.115 came from ONE interleaved pair (55440 vs 720720), giving
# r = 0.115 +/- 0.05, which puts the rule's threshold anywhere from 11 to 20 -- exactly the
# range where p = 11 and p = 13 sit, so the choice among 27720, 180180, 360360 and 720720
# is not settled. Five coefficients over a 1143x range fix the slope far better than three
# more pairs would: the spread in ln(a_d) rises from sxx 4.32 to 28.9, which is 2.59x
# better on the slope's standard error at the same per-point noise.
#
# Every arm at the SAME effective norm (see common.sh). Serpentine order within each round
# (forward, then reverse) so a linear drift in ambient load cancels inside the round rather
# than loading onto whichever coefficient always ran last.
set -e
. /home/kylea/msieve-polyselect/build/adtest2/common.sh

ADS="2520 55440 180180 720720 2882880"
QLO=1000000000
QHI=1050000000
OUT=$WORK/out/rate.tsv

[ -s "$OUT" ] || printf "round\ta_d\thits\tseconds\thits_per_s\n" > "$OUT"
say "== phase 1: rate sweep, 5 coefficients x 5 rounds, q in [$QLO,$QHI), norm $NORM"

for r in 1 2 3 4 5; do
    # serpentine: odd rounds forward, even rounds reversed
    if [ $((r % 2)) -eq 1 ]; then order=$ADS; else order=$(echo $ADS | tr ' ' '\n' | tac | tr '\n' ' '); fi
    for a in $order; do
        if awk -F'\t' -v r="$r" -v a="$a" 'NR>1 && $1==r && $2==a {f=1} END {exit !f}' "$OUT"; then
            say "  round $r a_d $a: already done"; continue
        fi
        d=$WORK/rate/r${r}_$a
        rm -rf "$d"
        sleep 10          # let the previous run's VRAM be released before the gate reads it
        # The timer must start AFTER the gate and stop immediately after the command: the
        # gate can wait minutes for the card, and this measurement IS the elapsed seconds,
        # so run_gated's own wait would be charged to the arm. Hence the gate is called
        # explicitly here rather than through run_gated().
        wait_for_card || exit 1
        watch_during "rate r$r a_d $a" & w=$!
        t0=$(date +%s)
        build/polyselect stage1 --run-dir "$d" --n "$N" \
            --coeff-list "$WORK/coeff_$a.txt" --stage1-norm "$NORM" \
            --qmin "$QLO" --qmax "$QHI" >> "$d.out" 2>&1 || true
        t1=$(date +%s)
        kill "$w" 2>/dev/null || true
        h=$(hits_of "$d"); s=$((t1 - t0))
        printf "%d\t%d\t%d\t%d\t%.3f\n" "$r" "$a" "$h" "$s" \
            "$(echo "$h $s" | awk '{print ($2>0)?$1/$2:0}')" >> "$OUT"
        say "  round $r a_d $a: $h hits in ${s}s ($(echo "$h $s" | awk '{printf "%.2f", ($2>0)?$1/$2:0}')/s)"
        [ "$h" -gt 100 ] || { say "  round $r a_d $a produced only $h hits -- stopping phase 1"; exit 1; }
        rm -rf "$d"       # only the rate matters here; phase 2 holds the exp_E data
    done
done
say "== phase 1 complete"

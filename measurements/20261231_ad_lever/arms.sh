#!/bin/sh
# Phase 2 (queue item 3, and the per-hit half of items 1-2): the exp_E tail law over a
# 1143x range of a_d, all at one effective stage-1 norm.
#
# Why this is not just two more arms bolted onto the published sweep:
#   - That sweep's 720720 arm ran at an effective norm of 9.4562e29 against 1.0042e30 for
#     the other three, because coeff_bounds() caps the norm at 1637.8*m0^0.7 and m0 scales
#     as a_d^(-1/5). The cap binds above a_d ~467000 at this N. At f0.002 the published
#     slope survives it (0.1185 -> 0.1142 with 720720 dropped), but 2882880 would have run
#     0.28 nats tighter than 55440, which is a confound of the same size as the effect.
#   - The published law's slope depends on which tail depth you read: 0.0984 at f0.001,
#     0.1185 at f0.002, 0.1305 at f0.005, 0.1327 at f0.01. The +/-0.004 residuals quoted
#     at f0.002 understate the real uncertainty, so this reports every depth.
#
# Same q window for every arm, as the published sweep did: stage 1's cost is set by the q
# range and the p range (which narrows with a_d), so n varies with the rate -- which is
# the quantity phase 1 measures, and which rank FRACTIONS normalise away.
#
# Arm order front-loads the lever arm: 2520 and 2882880 are the extremes, so if this is
# stopped partway the widest baseline is already in hand, and 180180 then tests curvature.
set -e
. /home/kylea/msieve-polyselect/build/adtest2/common.sh

QLO=1000000000
QHI=1400000000
# 4e8 of q, 8x phase 1's window. Sized from phase 1's first point rather than copied from
# the published sweep: a_d 2520 measured 4,463 hits in 335 s over 5e7 of q at this norm, so
# the published [1e9,2.1e9] would cost 2 h on that arm alone (small a_d has a much wider p
# range -- 14.78M-35.46M against 2882880's 5.78M-13.87M at this script's 7.6e29 -- which is
# the rate effect itself; the 12.27M-29.45M and 5.68M-13.64M first written here are the
# ranges at the uncapped default 1.004e30, not at the norm these arms ran)
# At 4e8 the slowest arm is about 45 min and yields about 36,000 hits, inside the published
# arms' 31,749-78,673, so f0.002 rests on a comparable number of polynomials.
# Equal q for every arm, not equal hits: the q range is held fixed so that any variation of
# quality with q cannot load onto one coefficient, and unequal n is what rank FRACTIONS
# normalise away.

say "== phase 2: tail arms, q in [$QLO,$QHI), norm $NORM"

for a in 2520 2882880 180180 55440 720720; do
    out=$WORK/out/expE_$a.txt
    [ -s "$out" ] && { say "  a_d $a: done already ($(wc -l < "$out") values)"; continue; }
    d=$WORK/arms/s1_$a
    say "  a_d $a: stage 1 start"
    sleep 10
    run_gated "arm $a stage1" \
        build/polyselect stage1 --run-dir "$d" --n "$N" \
            --coeff-list "$WORK/coeff_$a.txt" --stage1-norm "$NORM" \
            --qmin "$QLO" --qmax "$QHI" >> "$d.out" 2>&1 || true
    h=$(hits_of "$d")
    say "  a_d $a: stage 1 done, $h hits"
    [ "$h" -gt 1000 ] || { say "  a_d $a: only $h hits, too few for a 0.2% tail -- stopping"; exit 1; }
    say "  a_d $a: effort-0 sopt"
    sleep 10
    run_gated "arm $a sopt" \
        build/polyselect sopt -sopteffort 0 "$d/stage1/hits.ms" > "$d.e0" 2>> "$d.out" || true
    grep -oE 'exp_E [0-9.]+' "$d.e0" | awk -v a="$a" '{print a, $2}' > "$out"
    say "  a_d $a: $(wc -l < "$out") exp_E values"
    # the run directory is large and regenerable; the exp_E list is the result
    rm -rf "$d" "$d.e0"
done
say "== phase 2 complete"

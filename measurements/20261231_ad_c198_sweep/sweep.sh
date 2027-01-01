#!/bin/sh
# C198 a_d sweep: stage 1 over one fixed special-q window per coefficient, then effort-0
# sopt for exp_E. No ropt -- the probe showed Stage 3 breadth took 31 of its 33 minutes and
# a tail measurement needs none of it.
#   60060 -> 180180 -> 720720  the size trend over 12x
#   55440 vs 60060             matched size (1.08x), alpha_proj 0.055 nats apart, opposite sign
# Window [1e9, 2.1e9] for every arm, sized from the probe's measured 2,297 hits per 50 M of q
# at a_d 60060, so each arm lands near 50,000 hits.
set -e
cd /home/kylea/msieve-polyselect
N=$(cat build/adtest_c198/N.txt)
NORM=1.0041708600864063e+30
QMIN=1000000000
QMAX=2100000000
LOG=build/adtest_c198/contention.log

# A bursty neighbour defeats a point sample (cuda-sieve bench/STATUS.md row 83: 60 s bursts
# with 20 s waits beat a 20 s-spaced sampler). Watch the card continuously instead.
quiet_window() {
    m=$(nvidia-smi dmon -s u -d 1 -c 45 2>/dev/null \
        | awk '$1 ~ /^[0-9]+$/ {if ($2+0 > m) m = $2+0} END {print m+0}')
    [ -n "$m" ] && [ "$m" -le 10 ]
}

# WSL's nvidia-smi lists this process too, and this tree's path contains "msieve", so the
# sweep would match its own earlier arms. Filter this tree out before matching.
others_on_card() {
    nvidia-smi --query-compute-apps=name --format=csv,noheader 2>/dev/null \
        | grep -v 'msieve-polyselect' | grep -qE 'cuda-sieve|/bench|msieve'
}

card_clear() {
    ! others_on_card && sh tests/gpu_free.sh > /dev/null 2>&1 && quiet_window
}

# Wait for the card, however long it takes. An earlier version exited here instead, and a
# neighbour that came back between arms ended the whole sweep.
wait_for_card() {
    i=0
    until card_clear; do
        i=$((i + 1))
        [ "$i" -gt 400 ] && { echo "== gave up waiting after about 8 h"; return 1; }
        [ $((i % 20)) -eq 1 ] && echo "== $(date -u +%H:%M:%S) still waiting for the card"
        sleep 30
    done
    return 0
}

# Pre-run gating says nothing about minute 20 of an arm. This logs rather than aborts:
# stage 1's hits are deterministic, so a neighbour costs wall time, not validity -- but a
# neighbour's own timings would be suspect, so record which minutes overlapped.
watch_during() {
    while sleep 60; do
        if others_on_card; then
            echo "$(date -u +%H:%M:%S) $1: foreign GPU process while this arm ran" >> "$LOG"
        fi
    done
}

for a in 60060 55440 180180 720720; do
    d=build/adtest_c198/s1_$a
    out=build/adtest_c198/expE_$a.txt
    [ -s "$out" ] && { echo "== $a: done already ($(wc -l < "$out") values)"; continue; }
    echo "== $a: waiting $(date -u +%H:%M:%S)"
    wait_for_card || exit 1
    echo "== $a: stage 1 start $(date -u +%H:%M:%S)"
    watch_during "$a" & w=$!
    build/polyselect stage1 --run-dir "$d" --n "$N" \
        --coeff-list "build/adtest_c198/coeff_$a.txt" \
        --stage1-norm "$NORM" --qmin "$QMIN" --qmax "$QMAX" >> "$d.out" 2>&1 || true
    kill "$w" 2>/dev/null || true
    h=$(grep -c '^Y1:' "$d/stage1/hits.ms" 2>/dev/null || echo 0)
    echo "== $a: stage 1 done $(date -u +%H:%M:%S), $h hits"
    [ "$h" -gt 100 ] || { echo "== $a: too few hits, stopping"; exit 1; }
    echo "== $a: effort-0 sopt $(date -u +%H:%M:%S)"
    wait_for_card || exit 1
    build/polyselect sopt -sopteffort 0 "$d/stage1/hits.ms" > "$d.e0" 2>> "$d.out" || true
    grep -oE 'exp_E [0-9.]+' "$d.e0" | awk -v a="$a" '{print a, $2}' > "$out"
    echo "== $a: $(wc -l < "$out") exp_E values $(date -u +%H:%M:%S)"
done
echo "== sweep complete $(date -u +%H:%M:%S)"

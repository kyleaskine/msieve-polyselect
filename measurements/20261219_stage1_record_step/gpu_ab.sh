#!/bin/sh
# Paired stage 1 timing A/B for the pp64 record step and the narrow-q short instances:
# the working tree against f186ec0, interleaved, on tools/bench_box.sh's three fixed
# workloads (c172 narrow q, c193 half above 2^32, c217 40% above 2^32). Each pair runs
# old then new on the same workload back to back, so a drift in clocks, desktop load or
# CPU contention lands on both arms (CLAUDE.md: A/B timing means at least five
# interleaved pairs, timed on the wall clock).
#
# bench_box.sh gates every run with tests/gpu_free.sh itself, retried for two minutes,
# and checks each hit set's sha256 against the 5070's reference: a differing hit set
# fails the run, so this is a GPU equality check as well as a timing one.
#
#   sh measurements/20261219_stage1_record_step/gpu_ab.sh [PAIRS] [WORKLOAD...]
#
# Defaults: 5 pairs, c172 c193 c217. The old binary comes from
#   rm -rf build/ab_old && mkdir -p build/ab_old &&
#   git archive f186ec0 | tar -x -C build/ab_old && make -C build/ab_old -j6
# Results land in build/gpu_ab/pairs.txt; the per-run trees are replaced each pair.
cd "$(dirname "$0")/../.." || exit 1
pairs=${1:-5}
[ $# -gt 0 ] && shift
workloads=${*:-c172 c193 c217}
new=${NEW:-build/polyselect}
old=${OLD:-build/ab_old/build/polyselect}
work=${WORK:-build/gpu_ab}

for b in "$new" "$old"; do
    [ -x "$b" ] || { echo "gpu_ab: no $b; build it first (see the header)"; exit 1; }
done
mkdir -p "$work" || exit 1
out=$work/pairs.txt
echo "stage 1 paired A/B, $(date -u '+%Y-%m-%d %H:%M UTC'): new=$new old=$old, $pairs pairs of $workloads" > "$out"

# bench_box.sh reports the coefficient's own wall-clock time from logs/stage1.log, which
# leaves CUDA start-up out; it is the number this A/B compares. Its rows are read from
# the summary file it writes, not its stdout, where each row also appears as progress.

fail=0
i=1
while [ "$i" -le "$pairs" ]; do
    # Counterbalanced order: odd pairs run old then new, even pairs new then old, so a
    # load or clock drift across a pair cancels instead of always favouring one arm
    # (the CPU carries the user's sievers and ecm clients, and stage 1's host thread is
    # contention sensitive: CLAUDE.md).
    if [ $((i % 2)) = 1 ]; then order="old new"; else order="new old"; fi
    for arm in $order; do
        case $arm in
            old) bin=$old ;;
            new) bin=$new ;;
        esac
        load0=$(cut -d" " -f1 /proc/loadavg)
        echo "pair $i, $arm ($bin), load $load0 ..."
        BIN=$bin WORK=$work/$arm sh tools/bench_box.sh $workloads > "$work/$arm.log" 2>&1
        status=$?
        if [ "$status" != 0 ]; then
            echo "gpu_ab: pair $i $arm failed (exit $status); see $work/$arm.log"
            tail -n 12 "$work/$arm.log"
            fail=1
        fi
        # the summary's rows: work a_d width roots secs rate K vs gpu... hits...
        load1=$(cut -d" " -f1 /proc/loadavg)
        awk -v pair="$i" -v arm="$arm" -v ld="$load0/$load1" '
            $1 ~ /^c[0-9]+$/ && NF > 8 {
                hits = ($0 ~ /ok \(/) ? "ok" : "DIFFER"
                printf "%d %s %s %s %s %s\n", pair, arm, $1, $5, hits, ld }' "$work/$arm/summary.txt" | tee -a "$out"
    done
    i=$((i + 1))
done

echo "" | tee -a "$out"
# Medians over the pairs, and the median of each pair's own old/new ratio: the pairs ran
# back to back, so the paired ratio cancels a drift that the separate medians would keep.
awk '$1 ~ /^[0-9]+$/ {
        key = $3 " " $2
        n[key]++
        t[key, n[key]] = $4 + 0
        secs[$3 " " $2 " " $1] = $4 + 0
        work[$3] = 1
        pair[$1] = 1
        if ($5 != "ok") bad[$3]++ }
    END {
        printf "%-6s %8s %8s %8s %9s %9s  %s\n", "work", "old med", "new med", "new best", "med ratio", "paired", "hits"
        for (w in work) {
            c = n[w " old"]
            d = n[w " new"]
            om = med(w " old", c)
            nm = med(w " new", d)
            nb = min(w " new", d)
            r = (nm > 0) ? om / nm : 0
            # the ratio of each pair, then their median
            np = 0
            for (i in pair) {
                a = secs[w " old " i]
                b = secs[w " new " i]
                if (a > 0 && b > 0) { np++; pr[np] = a / b }
            }
            pm = medarr(pr, np)
            printf "%-6s %8.1f %8.1f %8.1f %8.3fx %8.3fx  %s\n", w, om, nm, nb, r, pm,
                (bad[w]) ? "DIFFER -- values changed, timing void" : "ok (both arms match the 5070 reference)"
            for (i = 1; i <= np; i++) delete pr[i]
        }
    }
    function med(k, c,   i, a) {
        for (i = 1; i <= c; i++) a[i] = t[k, i]
        return medarr(a, c)
    }
    function min(k, c,   i, m) {
        if (c < 1) return 0
        m = t[k, 1]
        for (i = 2; i <= c; i++) if (t[k, i] < m) m = t[k, i]
        return m
    }
    function medarr(a, c,   i, j, x) {
        if (c < 1) return 0
        for (i = 2; i <= c; i++) { x = a[i]; for (j = i - 1; j >= 1 && a[j] > x; j--) a[j+1] = a[j]; a[j+1] = x }
        return (c % 2) ? a[(c + 1) / 2] : (a[int(c/2)] + a[int(c/2) + 1]) / 2
    }
    ' "$out" | tee -a "$out"
[ "$fail" = 0 ] || echo "gpu_ab: $fail arm(s) failed" | tee -a "$out"
echo "(also in $out)"
exit "$fail"

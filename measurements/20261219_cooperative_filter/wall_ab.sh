#!/bin/sh
# Paired two-lane wall clock: packed against the two-bit table against the cooperative Bloom,
# on the two windows measurements/20261208_stage1_collision_replay/README.md recorded. Wall
# time is what closed that experiment (packed won all six pairs), so it is the verdict here.
# The arm order rotates each round so a drift does not always favour one arm.
cd "$(dirname "$0")/../.." || exit 1
rounds=${1:-5}
rep=build/collision-replay/replay
c194=$(python3 -I -c "
import json;d=json.load(open('fixtures/stage1/c194_60060_q1e8.json'))
print(d.get('n') or d.get('N') or [v for k,v in d.items() if isinstance(v,str) and len(str(v))>100][0])")
c217=$(tr -d ' \n' < measurements/20261208_stage1_collision_replay/as4788-n.txt)
out=${OUT:-build/wall_ab.txt}
: > "$out"
gate() {
    t=0
    until GPU_FREE_IGNORE_PIDS=${GPU_FREE_IGNORE_PIDS:-} sh tests/gpu_free.sh > /dev/null 2>&1; do
        t=$((t + 1)); [ "$t" -lt 24 ] || return 1; sleep 5
    done
}
r=1
while [ "$r" -le "$rounds" ]; do
    case $((r % 3)) in
        1) order="packed count-full count-bloom" ;;
        2) order="count-full count-bloom packed" ;;
        *) order="count-bloom packed count-full" ;;
    esac
    for w in c194 c217; do
        case $w in
            c194) n=$c194; ad=60060; norm=0; qmin=100000000; qmax=102000000 ;;
            c217) n=$c217; ad=332640; norm=9.796855987424675e32; qmin=4294967296; qmax=4295967296 ;;
        esac
        for m in $order; do
            gate || { echo "gpu busy; stopping"; exit 1; }
            o=$(timeout 1800 "$rep" "$m" 2 "$n" "$ad" "$norm" "$qmin" "$qmax" 2>&1)
            wall=$(echo "$o" | sed -n 's/.*wall=\([0-9.]*\).*/\1/p')
            sha=$(echo "$o" | sed -n 's/.*hit_sha256=\([0-9a-f]\{12\}\).*/\1/p')
            polys=$(echo "$o" | sed -n 's/.*polys=\([0-9]*\).*/\1/p')
            echo "$r $w $m ${wall:-FAIL} ${polys:-0} ${sha:-none}" | tee -a "$out"
        done
    done
    r=$((r + 1))
done
echo "" | tee -a "$out"
awk '$1 ~ /^[0-9]+$/ { k = $2 " " $3; n[k]++; t[k, n[k]] = $4 + 0; p[k] = $5
                       # Compare before storing. The old form assigned, so if one round of an
                       # arm emitted a different collision multiset the summary printed
                       # whichever hash happened to run last and read as agreement.
                       if ($6 != "" && sha[k] != "" && sha[k] != $6) bad[k] = 1
                       if ($6 != "") sha[k] = $6 }
    END {
        printf "%-6s %-12s %8s %8s %8s %6s %s\n", "work", "engine", "median", "best", "worst", "polys", "hit hash"
        for (k in n) {
            c = n[k]
            for (i = 1; i <= c; i++) a[i] = t[k, i]
            for (i = 2; i <= c; i++) { x = a[i]; for (j = i-1; j >= 1 && a[j] > x; j--) a[j+1] = a[j]; a[j+1] = x }
            split(k, f, " ")
            printf "%-6s %-12s %8.2f %8.2f %8.2f %6s %s\n", f[1], f[2],
                (c % 2) ? a[int((c+1)/2)] : (a[int(c/2)] + a[int(c/2)+1]) / 2, a[1], a[c], p[k],
                bad[k] ? "ROUNDS DISAGREE: " sha[k] : sha[k]
        }
    }' "$out" | sort | tee -a "$out"

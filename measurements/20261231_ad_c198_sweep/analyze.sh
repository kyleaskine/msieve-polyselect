#!/bin/sh
# Build a per_ad table from the arms and run the tail law over it. One command, once the
# arms have landed; works with however many are finished.
set -e
cd /home/kylea/msieve-polyselect/measurements/20261230_ad_tail_law
out=../../build/adtest_c198/per_ad_c198.tsv
python3 -I summarize_e0.py --extract x /dev/null | head -1 > "$out"
for a in 55440 60060 180180 720720; do
    f=../../build/adtest_c198/expE_$a.txt
    [ -s "$f" ] && python3 -I summarize_e0.py --extract c198 "$f" | tail -n +2 >> "$out"
done
echo "=== arms ==="
awk -F'\t' 'NR>1 {printf "  a_d %-8s n %-7s mean %-9s f0.002 %s\n", $2, $3, $4, $(NF-2)}' "$out"
echo
python3 -I tail_law.py "$out"

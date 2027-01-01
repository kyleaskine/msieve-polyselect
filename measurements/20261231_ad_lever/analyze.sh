#!/bin/sh
# Combine phase 1 (rate) and phase 2 (tail) into the net cost of a_d and the rule it implies.
# Safe to run at any time: it uses whatever arms have landed.
set -e
cd /home/kylea/msieve-polyselect
W=build/adtest2
T=$W/out/per_ad.tsv

if ls $W/out/expE_*.txt >/dev/null 2>&1; then
    ( cd measurements/20261230_ad_tail_law
      python3 -I summarize_e0.py --extract x /dev/null | head -1 > ../../$T
      for f in ../../$W/out/expE_*.txt; do
          [ -s "$f" ] && python3 -I summarize_e0.py --extract c198 "$f" | tail -n +2 >> ../../$T
      done )
fi
python3 -I $W/analyze.py

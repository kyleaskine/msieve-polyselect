#!/bin/sh
# score_both.py again for every job whose ropt is done (README.md here).
cd "$(dirname "$0")/../.." || exit 1
d=measurements/20261115_backups
while read name b params lattice qband; do
    grep -q "^$name: ropt exit 0" runs/backups/ropt_all.log || continue
    nice -n 19 python3 $d/score_both.py "$name" /home/kylea/msieve-s/backup_$b runs/backups/$name \
        "$params" "$lattice" "$qband" --threads 6 || echo "$name: score_both failed"
done <<LIST
c156 20261114_173057 job:29,30,14,10000000 14,8192 10000000,25000000,7
c207 20261114_203410 job:33,34,16,80000000 16,32768 80000000,500000000,7
c166 20261113_094831 job:30,31,14,25000000 14,8192 25000000,85000000,7
c170 20261112_215440 job:30,31,14,25000000 14,8192 25000000,105000000,7
c188 20261113_145302 job:32,33,15,50000000 15,16384 50000000,240000000,7
LIST

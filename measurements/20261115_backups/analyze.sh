#!/bin/sh
# One backup's checks (README.md here), once import_all.sh and ropt_all.sh (here)
# have logged it done:
#   after its import: the deduplicated input against the backup's msieve.dat.deduped.ms
#   (byte for byte) and the e0 pairs against its cado_sopt_unsorted.txt (cmp_sopt.py);
#   after its ropt: both sides scored the same way (score_both.py).
#
#   sh measurements/20261115_backups/analyze.sh NAME BACKUP PARAMS LATTICE QBAND
cd "$(dirname "$0")/../.." || exit 1
name=$1 backup=$2 params=$3 lattice=$4 qband=$5
d=measurements/20261115_backups
run=runs/backups/$name
until grep -q "^$name: import exit" runs/backups/import_all.log 2>/dev/null; do sleep 60; done
grep -q "^$name: import exit 0" runs/backups/import_all.log || { echo "$name: import failed"; exit 1; }
{
    if cmp -s "$run/import/hits.poly" "$backup/msieve.dat.deduped.ms"; then
        echo "dedupe: identical to msieve.dat.deduped.ms ($(grep -c '^n:' "$run/import/hits.poly") polynomials)"
    else
        echo "dedupe: differs: ours $(grep -c '^n:' "$run/import/hits.poly"), the backup's $(grep -c '^n:' "$backup/msieve.dat.deduped.ms") polynomials"
    fi
    echo "sopt e0: $(nice -n 19 python3 $d/cmp_sopt.py "$run/import/e0.txt" "$backup/cado_sopt_unsorted.txt" | tail -n 6 | tr '\n' ' ')"
} > "$d/${name}_import.txt" 2>&1
cat "$d/${name}_import.txt"
until grep -q "^$name: ropt exit" runs/backups/ropt_all.log 2>/dev/null; do sleep 60; done
grep -q "^$name: ropt exit 0" runs/backups/ropt_all.log || { echo "$name: ropt failed"; exit 1; }
nice -n 19 python3 $d/score_both.py "$name" "$backup" "$run" "$params" "$lattice" "$qband" --threads 6

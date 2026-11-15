#!/bin/sh
# The import checks again, without the two format differences analyze.sh's first pass
# counted (README.md here): hits.poly against msieve.dat.deduped.ms record by record
# whatever each record's line order (cmp_polys.py), and the e0 pairs against
# cado_sopt_unsorted.txt without the raw polynomial's statistics line, which CADO's sopt
# prints and polyselect import doesn't (cmp_sopt.py --skip-raw-stats). Writes
# <job>_parity.txt here.
cd "$(dirname "$0")/../.." || exit 1
d=measurements/20261115_backups
for b in 20261114_173057:c156 20261114_203410:c207 20261113_094831:c166 \
         20261112_215440:c170 20261113_145302:c188 20261112_202152:c210; do
    backup=/home/kylea/msieve-s/backup_${b%%:*} name=${b##*:} run=runs/backups/${b##*:}
    {
        echo "dedupe: $(nice -n 19 python3 $d/cmp_polys.py "$run/import/hits.poly" "$backup/msieve.dat.deduped.ms" | tail -n 6 | tr '\n' ' ')"
        echo "sopt e0: $(nice -n 19 python3 $d/cmp_sopt.py --skip-raw-stats "$run/import/e0.txt" "$backup/cado_sopt_unsorted.txt" | tail -n 8 | tr '\n' ' ')"
    } > "$d/${name}_parity.txt" 2>&1
    echo "== $name"; cat "$d/${name}_parity.txt"
done

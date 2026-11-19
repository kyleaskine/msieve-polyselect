#!/bin/sh
# Score each job's polyselect winner (runs/backups/<job>/results/best.poly) on the
# aliquot tracker's scale: its bundled skewopt (msieve's MurphyE at the best skew, msieve
# SVN 839's routines), as the tracker grades submissions (README.md here).
cd "$(dirname "$0")/../.." || exit 1
S=${SKEWOPT:-$HOME/code/aliquot-tracker/vendor/skewopt/bin/skewopt}
for j in c156 c166 c170 c188 c207 c210; do
    set -- $(python3 - runs/backups/$j/results/best.poly <<'PY'
import sys
kv = {}
for line in open(sys.argv[1]):
    if ':' in line and not line.startswith('#'):
        k, v = line.split(':', 1)
        kv[k.strip()] = v.strip()
print(kv['n'][:8], kv['Y0'], kv['Y1'], *[kv.get('c%d' % i, '0') for i in range(9)])
PY
)
    pre=$1; shift
    echo "$j (n $pre...): $("$S" "$@" | grep -E '^(Best Skew|MurphyE):' | tr '\n' ' ')"
done

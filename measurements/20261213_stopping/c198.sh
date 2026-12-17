#!/usr/bin/env bash
# Run from the repository root. Each coefficient gets its own full search and export.
set -euo pipefail
if [[ ${1:-} != 360360 && ${1:-} != 720720 ]] ||
   [[ $# != 1 && ( $# != 2 || ${2:-} != --show-settings ) ]]; then
    echo "Usage: bash $0 {360360|720720} [--show-settings]" >&2
    exit 2
fi

# Keep this file usable on a fresh rental without the original run directory.
n=102573779419249626305673755876133294937137530817367023421732290299765547994409560138205062866964101235729941126012364772693092185301987789158182978095415670485978664419156548025882741936196481692931
ad=$1
run="runs/as933436-$ad"
args=("$n" --run-dir "$run" --coeff-mult "$ad" --max-coeff "$ad" --num-polys 0
      --qmax 8589934592 --params "job:32,33,15.5,80000000"
      --lattice "16,16384" --qband "80000000,450000000,7")
if (( $# == 2 )); then
    exec nice -n 19 build/polyselect "${args[@]}" --show-settings
fi

sh tests/gpu_free.sh && nice -n 19 build/polyselect "${args[@]}" || exit $?

# Save the replay inputs and scoring output together. Leave the live run intact.
nice -n 19 tar -czf "$run.tar.gz.tmp" "$run"/{config.json,selection.json,logs/stage1.log} \
    "$run"/stage1/{settings.json,summary.json,hits.ms} "$run/results"
mv "$run.tar.gz.tmp" "$run.tar.gz"
printf '\nSave %s.tar.gz before releasing the host.\n' "$run"
awk '/^# C198 window / {printf "Lattice score %s (%+.2f%% versus 1.115071e9)\n", $4, 100*($4/1.115071e9-1)}' "$run/results/best.poly"

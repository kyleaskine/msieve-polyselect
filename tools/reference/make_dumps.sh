#!/bin/sh
# Regenerate fixtures/numeric/ with ref_dump (CADO-linked). Tooling only.
#
#   sh tools/reference/make_dumps.sh build/reference/ref_dump
#
# Inputs come from fixtures/large/ (frozen run directories) and fixtures/sopt_fallback/.
# MurphyE uses each run's job bounds, as its scores/ step did (checkpoints/score_*.json).
set -e
dump=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
root=$(cd "$(dirname "$0")/../.." && pwd)
out="$root/fixtures/numeric"
large="$root/fixtures/large"
mkdir -p "$out"

# C188 effort-0 sample: every 1563rd pair of the 1,563,110 in s23_sopt's output (1,001
# pairs). The pair text includes the printed stats line, the M1 text gate.
awk -v stride=1563 '
    /^### Input raw polynomial \(/ { idx = substr($0, 27) + 0; keep = (idx % stride == 0) }
    keep { print }' "$large/c188/preprocess/cado_sopt_unsorted.txt" > "$out/c188_e0_sample.txt"
"$dump" "$out/c188_e0_sample.txt" > "$out/c188_e0_sample.dump.tsv"

"$dump" "$root"/fixtures/sopt_fallback/*.sopt_e0.txt > "$out/sopt_fallback.dump.tsv"

# Final-validation rows with their declared skews, and MurphyE at K = 1000, 4000, 16000
# and 256000 (the last checked against scores/final.tsv by verify_dumps.py).
# Job bounds: C188 job:32,33,15,50000000; C194 job:32,33,16.5,80000000.
# The fixtures/large sources are read-only, so copy with an explicit mode.
install -m 644 "$large/c188/scores/final.poly" "$out/c188_final.poly"
"$dump" -keep-skew -Bf 8589934592.0 -Bg 4294967296.0 -area 2.68435456e+16 -K 1000,4000,16000,256000 \
    "$out/c188_final.poly" > "$out/c188_final.dump.tsv"
install -m 644 "$large/c194/scores/final.poly" "$out/c194_final.poly"
"$dump" -keep-skew -Bf 8589934592.0 -Bg 4294967296.0 -area 3.4359738368e+17 -K 1000,4000,16000,256000 \
    "$out/c194_final.poly" > "$out/c194_final.dump.tsv"

"$dump" -dpoly-mul "$out/c188_e0_sample.txt" > "$out/dpoly_mul.dump.tsv"
"$dump" -rho > "$out/dickman_rho.dump.tsv"
"$dump" -expected-alpha > "$out/expected_alpha.dump.tsv"
install -m 644 "$large/c188/scores/final.tsv" "$out/c188_final.scores.tsv"
install -m 644 "$large/c194/scores/final.tsv" "$out/c194_final.scores.tsv"
python3 -I "$(dirname "$0")/verify_dumps.py" "$out"
ls -la "$out"

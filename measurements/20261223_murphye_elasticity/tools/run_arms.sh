#!/bin/sh
# Test-sieve every arm job in a directory under ONE set of siever parameters.
#
#   sh run_arms.sh <arm-dir> [bench-dir]
#
# Each arm is sieved by ~/code/cuda-sieve/bench/testsieve.sh over the same q
# band, at the same geometry, with the same factor-base and large-prime bounds
# (those ride in each arm.job, written identical by pick_arms.py), so the only
# thing that differs between arms is the polynomial.  --auto is deliberately
# NOT used: letting the siever retune per polynomial is what we are trying to
# hold still, since it can spend a better polynomial on different parameters
# instead of on less time.
#
# The GPU is checked in the same command as every run and a refusal stops the
# sweep (CLAUDE.md).  Output of arm N goes to <arm-dir>/armN.out; an arm whose
# output already exists is skipped, so an interrupted sweep resumes.
#
# SETTLE first.  The first version checked the card the instant the previous
# arm's process exited and read 52%, 16%, 51% -- its own run still draining --
# so three of seven arms were refused in a sweep that had the GPU to itself.
# Waiting is not a way around the gate: the gate still runs, still refuses a
# card that is busy with someone else's work, and a refusal now stops the
# sweep instead of being skipped past.
set -eu
ARMS=${1:?usage: run_arms.sh <arm-dir> [bench-dir]}
BENCH=${2:-$HOME/code/cuda-sieve/bench}
GATE=/home/kylea/msieve-polyselect/tests/gpu_free.sh

# The production band and geometry of the C130 job these arms came from
# (runs/cuda_factor_jobs_20261222/c130-*/sieve.log, "selected parameters").
# QMIN/QMAX/TARGET are in millions, as testsieve.sh takes them; WIDTH is
# absolute.  Override from the environment to widen the band: a weak arm needs
# more q than the winner's band holds to reach the same relation target, and
# "not within band" is a missing measurement, not a result.
QMIN=${QMIN:-2}
QMAX=${QMAX:-6}
POINTS=${POINTS:-5}
WIDTH=${WIDTH:-50000}
TARGET=${TARGET:-20}
GEOM=${GEOM:-13,4096}
EXTRA=${EXTRA:---region 13}
SETTLE=25   # seconds for the previous arm to drain off the card before the gate

ARMS=$(cd "$ARMS" && pwd)
cd "$BENCH"
for job in "$ARMS"/arm*.job; do
    out=${job%.job}.out
    [ -s "$out" ] && { echo "== $(basename "$job"): $(basename "$out") exists, skipping"; continue; }
    echo "== $(basename "$job") -> $(basename "$out")  $(date +%H:%M:%S)"
    sleep "$SETTLE"
    if ! sh "$GATE"; then echo "gate refused before $(basename "$job"); stopping" >&2; exit 1; fi
    nice -n 19 ./testsieve.sh --poly "$job" \
        --qmin "$QMIN" --qmax "$QMAX" --points "$POINTS" --width "$WIDTH" \
        --target-rels "$TARGET" --geom "$GEOM" --extra "$EXTRA" > "$out" 2>&1
    tail -4 "$out" | head -2
done
echo "== done $(date +%H:%M:%S)"

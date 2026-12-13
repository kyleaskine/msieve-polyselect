# When is another search worth its cost?

December 12, 2026. Compare the expected time saved sieving to a **fixed target** with the incremental cost of continuing. Include any additional optimization and validation. Express both in the same units. On one GPU searching and then sieving, a 24-hour search breaks even on a 100-day sieve at 1% less sieve time, equivalent to 1.0101% more sustained throughput at a fixed workload. Count unsuccessful searches as zero gain if the incumbent remains available. At a 25% chance of improving, the average improvement on wins must exceed four days. Include losses if validation sometimes picks the slower candidate.

For elapsed time with several sievers, use the actual wall time to the target and the delay to starting them. For GPU cost, convert every device's hours to equivalent cost on the reference card. Past search costs are sunk. A tracker record fit gives context on the incumbent. The probability of beating it in the next block needs observations of *all* search extensions, including misses.

## What the saved comparisons say

* [C208](../20261120_as3366_testsieve/target.txt), 1.35 billion raw relations, qmax/qmin ≤ 6.5. The original analysis gave 42.12 vs 41.62 days with independently chosen tight bands. The extra search cost 55.7 GPU-hours for about 12 projected hours saved. At a common start of 115.4M, the calculator reproduces 42.1190 vs 41.6905 days. The faster candidate has lower tracker E (0.904 vs 0.966 of the local record fit).
* [C214](../20261126_lambda_replays/README.md), repeated windows only. An **illustrative** target of 900 million raw relations from q = 95M is reachable within the measured range for both. s0003 reaches it around 546.0M in 67.0759 days. s0008 reaches it around 537.0M in 66.1788 days. That is 21.5 projected GPU-hours saved by a finalist already in hand. Its lattice score was lower (1.805077e9 vs 1.905621e9). The model winner's tracker E is 1.055 times the extrapolated record fit. The earlier set of windows gives a larger difference. Timing uncertainty matters at this scale.
* Projections interpolate yield and complete milliseconds per pair between window centers and integrate against 1/log(q), using the [C208 method](../20261120_as3366_testsieve/target.py) within the sampled band. This varies slightly from integrating normalized densities or using whole-band averages. A production decision needs the job's own relation target and admissible q range. Raw counts do not measure duplicate removal or filtering success.

## Save a test

Run from the polyselect root. [record.py](record.py) stores compact snapshots under `runs/sieve_history/`, indexed by content hashes. This is opt-in. Neither external project nor the production selector needs to change.

```sh
d=measurements/20261212_sieve_history
# After a GGNFS test, before the next test replaces result.job and its summary
python3 -B "$d/record.py" ggnfs
# Existing matched GPU tests
for r in runs/as3366_testsieve runs/c214_root_testsieve runs/c214_lambda_sieve
do
    python3 -B "$d/record.py" paired "$r"
done
```

The snapshots above were created and checked on December 12. GGNFS matches the job hash after the same normalization as test_sieve.sh. Paired imports verify source and job hashes, retain manifests and results from each pass, and avoid copying large relation files.

For a **new GPU test**, supply a complete sieve job and the usual noninteractive arguments. This example runs one of the C214 polynomials. The external script takes q bounds and target in millions. Choose the job's actual settings. Run on an available host with the normal GPU gate and no concurrent replay.

```sh
python3 -B "$d/record.py" cuda runs/c214_lambda_sieve/pass1/jobs/s0003.job \
  --geom 17,32768 --qmin 95 --qmax 555 --target-rels 900 --points 7 --width 5000
```

The wrapper checks the GPU before launching `~/code/cuda-sieve/bench/testsieve.sh` from its bench directory. It uses that script's normal factor-base cache. It stores the exact job, options, binary hashes, GPU and driver, console projection, duration and normalized rows. Raw relations and temporary benchmark logs are discarded. A failed run, missing sample or flagged width survey gets an invalid snapshot. For repeated close comparisons, use matched windows and reverse the run order. Keep raw relations separately when verification or uncertainty estimates need them. The wrapper was exercised with the real shell script and a simulated CPU benchmark, without launching a new GPU test.

## Evaluate

Use the projected days **at the target crossing** in the CUDA console. The full-band GPU days can represent different amounts of work. For paired runs, give absolute counts and q values. An unreachable target is reported without extending the band.

```sh
python3 -B "$d/budget.py" --days 100 --hours 24 --probability 0.25 \
  --poly runs/c214_root_recovery/results/best.poly
python3 -B "$d/budget.py" --paired runs/c214_lambda_sieve --target 900000000
python3 -B "$d/budget.py" --paired runs/as3366_testsieve --target 1350000000 --qmin 115400000 --hours 55.7
```

[budget.py](budget.py) reports the required average percentage time saving and the necessary saving conditional on a win at the assumed probability. Its optional reference uses the [November degree-five fit](../20261115_as3366/tracker_fit.py) on the annotated skewopt scale. The residual factor describes scatter among records. It is not a probability of improving.

For each future decision, keep the exact incumbent and challenger, the elapsed and incremental search budget, proposed next block, hardware, tracker placement, model settings, target and measured estimates. Record unchanged winners as well. Save actual production time, usable relations and q range when available. This separates the chance of finding a better candidate from how much time it actually saves.

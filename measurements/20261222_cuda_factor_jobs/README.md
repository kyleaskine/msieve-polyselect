# Twelve production runs from cuda-factor, C104-C151

What the pipeline actually does when it is driven by the user's job runner, and
whether the lattice band model picks the same polynomial under the parameters the
siever really uses. This is the first look at production data from outside this
tree: real sieve times and relation counts sit next to each polyselect run, which
is as close to the test-sieve judge as a finished job can get.

## Conditions

- The user runs `build/polyselect "$N" --run-dir .../polysel` from
  `~/code/cuda-factor` (a job runner: polyselect, then `cuda-sieve/bench --auto`,
  then msieve post-processing). Jobs ran 2026-12-21 and 2026-12-22 on the one
  RTX 5070, CUDA 13.5, with the user's other work on the CPU.
- Settings came from `polyselect-defaults.json` vendored at
  `~/code/cuda-factor/deps/msieve-polyselect/`, byte-identical to this tree's copy.
  Two tiers appear: `through_digits 144` (30,000 hits, funnel 200/40/4/2, qmax 8e7)
  for C104-C141, and `through_digits 158` (400,000 hits, funnel 1000/300/16/4,
  qmax 2^32-1) for C149-C151.
- C126, C130 and C136 ran with the cooperative Bloom filter; the rest with the
  packed filter (their headers say which).
- The user was about to delete the data for space, so the small files of all 14 job
  directories were copied to `runs/cuda_factor_jobs_20261222/` (39 MB, git-ignored;
  `msieve.dat*`, `stage1/hits.ms`, `stage1/hits.log`, `stream/e0.log` and the ropt
  `*.pool` files were left behind). Twelve jobs have `polyselect.log`,
  `chosen.poly`, `state.json` and the siever's logs; five (C104, C125, C126, C130,
  C136) still had the whole `polysel/` run directory, pools excepted.
- These are twelve single runs of twelve different N, not an A/B. Timings are
  production timings on a shared box.

## Method

All three tools read the harvested copy, so they still run after the originals are
culled. `polyselect score` is CPU-only; everything ran at `nice 19` while the
user's `msieve -nc3` had the GPU.

    python3 -I tools/summarize.py  ../../runs/cuda_factor_jobs_20261222 [summary|phases|params|relq]
    python3 -I tools/rescore_ab.py ../../runs/cuda_factor_jobs_20261222
    python3 -I tools/calibrate.py  ../../runs/cuda_factor_jobs_20261222

Outputs: `summary.tsv`, `phases.tsv`, `params.tsv`, `relq.tsv`, `rescore_ab.txt`,
`calibrate.tsv`.

`rescore_ab.py` is the central experiment. The pipeline ranks with the `sieve`
table of `polyselect-defaults.json` (from Gimarel's ggnfs parameters); cuda-sieve's
`--auto` then picks its own lpb, geometry and q band, and the two disagree. It
rescores the saved candidates of a finished run under both parameter sets, at each
record's own skew, and compares the orderings at the two places where the band
model decides anything: the breadth screen that promotes depth families
(`scores/breadth.json`, 1280-1408 rows, 40-44 seeds) and the final ranking that
picks the winner (`results/finalists.poly`, 190-204 records).

## Results

### 1. The parameter mismatch does not change what is picked

`params.tsv`: below about C145 the scored lpb is 2-3 bits above what cuda-sieve
chose, and the q band differs too.

| job | scored | actual |
|---|---|---|
| C104 | lpb 27/27, logI 12,2048, q 0.47-2.40M | lpb 25/26, logI 12,2048, q 0.60-1.00M |
| C125 | lpb 29/29, logI 12,2048, q 0.80-4.00M | lpb 26/27, logI 13,2048, q 1.40-3.70M |
| C126 | lpb 29/29, logI 12,2048, q 0.80-4.00M | lpb 27/28, logI 13,4096, q 1.80-3.70M |
| C130 | lpb 30/30, logI 13,4096, q 1.90-9.50M | lpb 27/28, logI 13,4096, q 2.00-5.20M |
| C136 | lpb 30/30, logI 13,4096, q 2.50-12.50M | lpb 28/29, logI 13,2048, q 3.50-14.80M |
| C149, C150 | lpb 29/30, q 10.0-27.0M | lpb 29/30, q 5.5-13.7M and 6.0-17.3M |

It costs nothing in selection (`rescore_ab.txt`). In all five runs with saved
candidates the breadth screen promotes **the same four seeds** under both
parameter sets -- only their order inside the top four moves (C130: s0019 ahead of
s0001; C136: s0001 ahead of s0012) -- and the winning polynomial is the same
record in four of five. At C130 the argmax moves to a different Murphy seed and
the polynomial actually chosen is **0.13% below** the best finalist under the real
parameters; everywhere else the shortfall is 0.00%. The rescore also reproduces
each recorded screen's top four exactly, so the saved artifacts reproduce the
pipeline's own ranking.

What the mismatch does change is the absolute numbers: the band score at the
scored parameters is 2.0x (C126), 3.7x (C136), 5.0x (C125), 10.5x (C104) and 10.9x
(C130) the score at the parameters that were sieved.

### 2. The band model tracks the real siever to a near-constant factor

`calibrate.tsv`: the chosen polynomial scored at the parameters cuda-sieve used,
against the relations per special-q the siever reported.

| job | model mean rel/q | realized rel/q | ratio |
|---|---|---|---|
| C130 | 144.2 | 98.9 | 1.46 |
| C136 | 90.8 | 61.3 | 1.48 |
| C139 | 116.2 | 76.6 | 1.52 |
| C141 | 89.7 | 59.9 | 1.50 |
| C149 | 227.6 | 132.6 | 1.72 |
| C150 | 158.4 | 98.1 | 1.62 |
| C151 | 127.0 | 78.5 | 1.62 |

The model over-predicts by 1.46-1.72x, drifting up with lpb; a near-constant bias
cannot reorder candidates, which is consistent with result 1. (C104-C126 are
missing: their bands finished inside the siever's first 300 s log mark, so there
is no realized rel/q to compare. `relq.tsv` has the per-mark detail.)

### 3. Where the time goes, and what it buys

`summary.tsv`, `phases.tsv`. Polyselect and the sieve run on the same card, so the
ratio is apples to apples.

| job | polyselect | sieve | polyselect/sieve |
|---|---|---|---|
| C104 | 121.8 s | 38.1 s | **3.20** |
| C116 | 143.7 s | 102 s | 1.41 |
| C125 | 137.1 s | 214.4 s | 0.64 |
| C126 | 160.8 s | 272.7 s | 0.59 |
| C130 | 199.7 s | 457.9 s | 0.44 |
| C136 | 221.2 s | 1109.7 s | 0.20 |
| C137 | 207.0 s | 949 s | 0.22 |
| C139 | 201.1 s | 1103 s | 0.18 |
| C141 | 165.8 s | 1455.4 s | 0.11 |
| C149 | 1896.6 s | 3072 s | 0.62 |
| C150 | 2066.7 s | 2544.5 s | 0.81 |
| C151 | 2067.3 s | 3034.7 s | 0.68 |

Sieve seconds come from `state.json` where the job runner recorded them (the whole
sieve stage) and otherwise from the last mark of `sieve.runlog` (C116, C137, C139,
C149: the band only, so 30-60 s short of the stage).

Two things make the ends of that column expensive. At the small end the pipeline
has a floor that does not shrink with N: the Murphy stage refines a fixed 4096
cells (`K=16000, Keval=64000, maxeval=384`), which is 52-57 s of wall whatever the
size of N, plus 6-8 s of resopt, 6-10 s of final scoring and the 18-40 s e0 tail
after stage 1 ends. At C104 stage 1 itself is 3.0 s of a 121.8 s run and the
Murphy stage alone is 43% of it. At the C149 tier the funnel is 25x wider (1000
inputs, 300 parents, 16 depth families) and polyselect costs 0.62-0.81 of its own
sieve: 32-35 min of search for a 42-51 min sieve on the same GPU.

### 4. Stage 1 stops on whole coefficients, and can overshoot 2.5x

`summary.tsv`, column `overshoot`. The hit target is reached mid-coefficient but
the run finishes the coefficient: C130 published 74,094 hits against a target of
30,000 (2.47x) and C126 56,968 from its very first coefficient (1.90x). The large
tier is tighter (1.07-1.23x) because 400,000 hits take 14 coefficients. The cost
is stage 1 time and a longer e0 drain; the gain is a wider input set for the same
funnel, so it is not pure waste.

### 5. No drops, no fallbacks

Across the five runs that kept their logs -- 10 stage-1 coefficient lines and 250
refinement/MurphyE logs -- every GPU path stayed on the GPU: `0 host fallbacks` in
all 250, `0 bucket, 0 candidate, 0 found` replays in nine of ten coefficients and
`0 bucket, 2 candidate, 0 found` in the tenth (the replay path doing its job),
`hash caps 0, hash cuts 0` throughout, and `max integral relative error 0; max
alpha error 0` on every Murphy search. Stage 1's accounted rejections over the ten
coefficients: 0 failed Kleinjung's check, 0 not coprime, 1 over the norm, 10
expansions failed. C141's log shows a resume: a second run picked up the finished
stage 1 in 0.2 s and went on to best.poly.

## What it means

- **Model ranking survives contact with the real siever.** The pipeline prints
  "Model ranking; no test sieving performed", and these five runs say that the
  polynomial it names is the one the real parameters would also name, to 0.13% of
  band score at worst. The scoring table being 2-3 bits off on lpb is a reporting
  problem, not a selection problem.
- **The window score in best.poly's comment is a model unit, not a relation
  count.** Below C145 it is 2-11x what the same model gives at the parameters that
  get sieved, and the model is a further ~1.55x above the siever. Anyone reading
  that number as predicted yield will be out by an order of magnitude; comparing
  two polynomials with it is sound.
- **Small jobs pay a fixed ~100 s floor.** Below about C130, cutting
  `murphy_seeds` to 1 or the Murphy cell count would take real time off a job
  whose whole sieve is 38-460 s. Whether that is worth a slightly worse polynomial
  is the user's call: nothing here measures what the floor buys, because no run
  was done without it.
- **The C145-C158 tier was calibrated for standalone searches, not for a pipeline
  on one card.** 400,000 hits and a 1000/300/16/4 funnel cost about as much as the
  sieve they serve. For record-chasing that is the point; for throughput it is the
  one number in this set worth revisiting.
- Nothing here needs a code change. The two candidates for a future measurement
  are a small-N tier with a cheaper funnel, and stopping stage 1 inside a
  coefficient once the target is met.

## Files

- `summary.tsv` per job: digits, hit target and overshoot, coefficients, inputs,
  polyselect/sieve/post seconds, realized relations per q, score, MurphyE, the
  tracker's msieve E, and the winning search.
- `phases.tsv` polyselect wall seconds per phase.
- `params.tsv` scored parameters against the siever's.
- `relq.tsv` realized relations per special-q at each of the siever's log marks.
- `rescore_ab.txt` the ranking A/B, both funnel stages.
- `calibrate.tsv` modeled against realized relations per q.
- `tools/` the three scripts; all take the harvested root as their first argument.
- Source data: `runs/cuda_factor_jobs_20261222/` (git-ignored). Regenerate nothing
  from `~/code/cuda-factor/jobs/`: the user culls it.

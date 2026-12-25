# What 10% more MurphyE buys: a seven-arm test sieve at C130

Does a 10% better MurphyE really mean about 10% less sieving? The question has
been answered here only by proxy -- the band model's own score, or `--auto`'s
projection -- and never by sieving the alternatives. This sieves seven
polynomials from one finished C130 job under one fixed set of siever
parameters and measures relations per special-q, time per special-q, and time
to the job's real relation target.

**Headline: yes, almost exactly.** Over the five arms that reach the target,
d(log sieve seconds) / d(log MurphyE) = **-1.08 +/- 0.22**, so 10% more MurphyE
predicts **9.8% less sieve time**. The mechanism decomposes cleanly: yield per
special-q rises with elasticity **+1.15 +/- 0.06** (r2 0.985 over all seven
arms) while cost per special-q rises only **+0.15 +/- 0.04**, and 1.15 - 0.15 =
1.00. A better polynomial finds more relations per q and the siever spends
almost nothing extra to find them.

**But the ranking does not resolve its own top two.** arm1 has 2.5% *less*
MurphyE and a 1.3% lower window score than the polynomial the pipeline chose,
and it sieves **2.2% faster** -- 4.0% more relations per special-q, at every one
of the five q sampled. Inside the top few percent, neither metric orders the
candidates correctly. See "What it means".

## Conditions

- One RTX 5070, CUDA 13.5, WSL2, 2026-12-23 15:47-15:55 EST, at `nice 19`, with
  the user's other work on the CPU. The GPU was checked in the same command as
  every run (`tests/gpu_free.sh`) and was idle for all seven.
- Siever: `~/code/cuda-sieve/bench/testsieve.sh` over `bench`, built 2026-12-23
  15:03 -- **newer than the 2026-12-22 binary that produced the production
  numbers quoted below**. All seven arms ran on the one binary, so the
  comparison between arms is unaffected; the agreement with production
  (next bullet) says the two binaries also agree closely in absolute terms.
- Arms came from the C130 job in `runs/cuda_factor_jobs_20261222/c130-9d63420c8e296763`
  (measurements/20261222_cuda_factor_jobs). arm0 is byte-identical to that
  job's `chosen.poly`.
- Parameters, all seven arms identical, from that job's `sieve.log` "selected
  parameters" (what `--auto` chose for the winner): sq-side 1, rlim 13000000,
  alim 19000000, lpbr/lpba 27/28, mfbr/mfba 52/55, logI 13, J 4096, region 13,
  derived lambdas. `--auto` is deliberately NOT used per arm: letting the siever
  retune for each polynomial is the confound this experiment removes, since a
  better polynomial can come back as different parameters rather than as less
  time (at C136 `--auto` took J=2048).
- Band [2e6, 6e6), 5 points, 50000-wide q intervals (~3200-3450 (q, rho) pairs
  a point, ~330k relations, so Poisson error on a point is under 0.2%), target
  20000000 relations -- the job's own target.
- Each arm's own skew rides in its job file, so the siever shapes its region
  for each polynomial separately. The algebraic factor base is rebuilt per
  polynomial by testsieve.sh's managed cache.

## Method

    python3 -I tools/pick_arms.py  <job-dir> <arm-dir>      # write armN.job + arms.tsv
    sh         tools/run_arms.sh   <arm-dir>                # sieve each arm, armN.out
    python3 -I tools/arms_table.py <arm-dir> 2 6 50000 20   # points + projection + fits

`pick_arms.py` deduplicates the run's scored records on the coefficients (keeping
each coefficient set's best-scoring skew, the one the pipeline would export) and
picks the arm nearest each requested MurphyE ratio, drawing from the
murphy/final pool first and the breadth pool for ratios below it -- breadth is
pre-depth, so its weak tail is the kind of polynomial the funnel exists to
reject, and it gives the fit a long lever arm (down to 0.65 of the winner).

`arms_table.py` re-integrates testsieve.sh's own normalized per-point densities
with the same trapezoid rule rather than reading its projection line, because
that line reports GPU days to two decimals and a C130 band is 0.005 d -- every
arm would print 0.01. The re-integration reproduces the script's `n-relations`
column and its target-crossing q exactly (`projection.tsv`, last two columns).

**The method validates against reality.** arm0 is the polynomial the job
actually sieved. Projected here: 444.2 s and ~210,300 special-q to 20 M
relations. The production run actually took 454 s over 211,418 special-q
(`sieve.log`, "band of 211418 special-q", 2.15 ms/q). That is 2.2% in time and
0.5% in special-q, from 17,000 sampled q against a 211,000-q run.

## Results

### 1. Sieve time moves one-for-one with MurphyE

`projection.tsv`. Time is seconds to 20 M relations at fixed parameters.

| arm | source | MurphyE | E ratio | window | rel/q | ms/q | target q | minutes | vs arm0 |
|---|---|---|---|---|---|---|---|---|---|
| arm0 | s0001 murphy r0 | 3.520e-06 | 1.000 | 3.360e+08 | 92.19 | 2.112 | 5.17 M | 7.40 | 1.000 |
| arm1 | s0019 murphy r1 | 3.432e-06 | 0.975 | 3.318e+08 | 95.86 | 2.144 | 5.02 M | 7.24 | **0.978** |
| arm2 | s0032 breadth r4 | 3.309e-06 | 0.940 | 3.143e+08 | 87.25 | 2.139 | 5.38 M | 8.03 | 1.085 |
| arm3 | s0019 murphy r31 | 3.170e-06 | 0.901 | 3.084e+08 | 85.21 | 2.108 | 5.47 M | 8.10 | 1.094 |
| arm4 | s0006 breadth r16 | 2.991e-06 | 0.850 | 2.853e+08 | 79.60 | 2.091 | 5.77 M | 8.69 | 1.174 |
| arm5 | s0021 breadth r18 | 2.640e-06 | 0.750 | 2.540e+08 | 69.01 | 2.107 | - | - | - |
| arm6 | s0025 breadth r29 | 2.277e-06 | 0.647 | 2.208e+08 | 57.03 | 1.971 | - | - | - |

arm5 and arm6 produce only 18.2 M and 15.1 M relations in the whole
[2e6, 6e6) band, so their target crossing is outside it and is **not measured**.
Measuring them needs the band out to q ~ 1e7; that sweep was written and
launched (`QMAX=12 POINTS=7`) and stopped at the gate when the card went to
100% on the user's work. Their yield and cost per q are measured and are in
every fit that does not need a crossing.

### 2. The decomposition: all yield, almost no extra cost

`elasticity.txt`, log-log least squares against MurphyE.

| quantity | arms | slope | stderr | r2 | per +10% MurphyE |
|---|---|---|---|---|---|
| relations per special-q | 7 | **+1.154** | 0.063 | 0.985 | +11.6% |
| ms per special-q | 7 | **+0.154** | 0.042 | 0.732 | +1.5% |
| seconds to 20 M relations | 5 | **-1.077** | 0.219 | 0.890 | **-9.8%** |

The first two sum to the third: 1.154 - 0.154 = 1.000. Time per special-q is
nearly polynomial-independent at fixed geometry -- 2.09 to 2.14 ms across six of
the seven arms, a 2% spread against a 62% spread in yield -- and the small
positive slope is the better polynomials' extra survivors going through
cofactorization. The weakest arm is actually the *fastest* per q (1.971 ms)
for the same reason, and it is still much the slowest overall.

### 3. The top of the ranking is inside the metrics' error

arm1 beats arm0 at every sampled q, by 4.0% in relations per special-q:

| q | arm0 rel/pair | arm1 rel/pair | arm1 / arm0 |
|---|---|---|---|
| 2.000 M | 112.59 | 117.26 | 1.041 |
| 2.988 M | 98.75 | 102.37 | 1.037 |
| 3.975 M | 89.99 | 93.69 | 1.041 |
| 4.963 M | 83.71 | 87.27 | 1.043 |
| 5.950 M | 79.50 | 82.45 | 1.037 |

Both of the pipeline's metrics rank arm0 first: MurphyE 3.520e-06 against
3.432e-06 (+2.6%) and window score 3.360e+08 against 3.318e+08 (+1.3%). The
sieve says arm1, by 2.2% of the job's sieve time. Five independent q, all in
the same direction, each from ~3,400 (q, rho) pairs, put this far outside
sampling noise.

The mechanism is visible in the two labels: arm0 is lognorm 38.62, alpha
-5.981; arm1 is lognorm 39.46, alpha **-6.438**. arm1 trades size for root
properties, and this siever -- at lpb 27/28, mfb 52/55 -- values that trade
more than MurphyE does. That is consistent with measurement
20261222_cuda_factor_jobs result 1: below about C145 the scored lpb is 2-3 bits
above what `--auto` actually chooses, so the MurphyE and the window score that
order the finalists are both computed at bounds the job does not use, and alpha
matters relatively more at the smaller bounds.

### 4. What the band model does and does not get right

The band model's job is the *ranking*, and over the full range it is good: the
yield elasticity of 1.15 with r2 0.985 means MurphyE predicts realized yield
tightly across a 35% quality range. It is only at the top, where differences are
a few percent, that the ordering is unreliable -- and that is precisely where
the pipeline spends its time.

## What it means

1. **The user's rule of thumb is right.** 10% more MurphyE is 9.8% less sieve
   time on this job, measured, at fixed parameters. Use MurphyE ratios directly
   as predicted sieve-minute ratios when deciding how much more search to buy.
2. **It is not right about linear algebra.** Nothing here measures LA, and
   nothing suggests a gain: matrix size tracks the relation target and N, not
   polynomial quality (C130 1.066 M square at 16.66 M unique; C149 3.109 M at
   56.7 M). A better polynomial reaches the same relation target sooner; it does
   not reach it with fewer relations. Expect the gain in sieving only.
3. **Chasing the last 2-3% of MurphyE is not worth much.** Inside the top few
   percent the metric does not order candidates correctly -- here the second
   choice was the better polynomial. The funnel's late, expensive phases are
   refining a quantity whose ranking error at that scale is as large as the
   differences they produce. This is independent support for yesterday's floor
   measurement (20261223_small_n_floor), which found the Murphy phase's best
   candidate in the first 16 cells of every pool.
4. **For the early-stop rule, the currency converts.** A stop rule can be
   written in predicted sieve minutes: a candidate's MurphyE ratio against the
   tier's expectation is, to within the measured slope, its sieve-time ratio.
   What is still missing is the other half -- the marginal MurphyE from more
   stage 1 -- which the prefix curve on the five harvested `hits.ms` sets would
   give.
5. **A cheap accuracy win may be available.** Scoring the finalists at the lpb
   and mfb `--auto` will actually choose, rather than at the `sieve` table's
   2-3-bit-high values, costs nothing at run time and is what result 3's
   mechanism points at. Whether it fixes the arm0/arm1 inversion is one
   `polyselect score` away and has not been tested.

## Files

- `arms/armN.job` -- the seven polynomials as sieved, with the identical
  parameter block. `arms/arms.tsv` -- what each arm is and why it was picked.
- `arms/armN.out` -- testsieve.sh output per arm, verbatim.
- `points.tsv` -- 35 sampled q intervals: pairs, normalized yield, rel/pair,
  ms/pair, board watts.
- `projection.tsv` -- per-arm band integral, mean rel/q and ms/q, target
  crossing, and the script's own two columns for cross-checking.
- `elasticity.txt`, `results.txt` -- the three fits; `results.txt` is the whole
  tool output in one piece.
- `tools/` -- `pick_arms.py`, `run_arms.sh`, `arms_table.py`.

Nothing was left in `build/`: the arm jobs and outputs are the whole artefact
and are copied here, so the tables rebuild with no GPU at all --

    python3 -I tools/arms_table.py arms 2 6 50000 20   # == results.txt, verified

-- and `arms/` is also a valid `<arm-dir>` for `run_arms.sh`, which skips an arm
whose output already exists, so re-sieving an arm means deleting its `.out`. The
arms themselves are reproducible from the harvested job directory with
`pick_arms.py`.

## Scope

One N, one siever, one geometry, seven polynomials, five of them with a measured
target crossing. The fits are within-job: they say how this job's sieve time
responds to choosing a different polynomial for it, which is the question the
stop rule asks. They do not say how MurphyE compares across different N, and the
cost-per-q slope in particular is a property of this (lpb, mfb, geometry) and
would differ where cofactorization is a larger share.

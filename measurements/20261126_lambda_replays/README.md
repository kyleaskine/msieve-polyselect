# Seed ranking, C214 test sieves, and stage 1 allocation

All three experiments finished on the RTX 5070 overnight on November 26–27.
The frozen λ weight left both winners unchanged. C214's s0008 led s0003 by
1.09% in projected relation throughput on fresh matched windows. The
allocation controls split between the two composites. The separate AS2664
run completed all three stages. [Queue log](../../runs/20261126_overnight.log)

## 1. C214 seed ranking and test sieves

The replay ranked the saved 1,000 effort-50 outputs by
`e50 + 0.1 log2(|λ|)`, where λ is the ratio of the optimized to raw
leading coefficients. It kept 300 parents, 16 depth families, and the
original lattice-model settings. The reference pool came from the
add-only root-recovery replay. The 80 replacements included 56 parents
whose exact seed files matched completed searches in the earlier two q
bands. The GPU ran the remaining 24 breadth searches, alongside 282 reused
searches that include the unchanged content-derived seeds.

All 16 depth families and four Murphy refinement families were reused.
The best replacement scored 1.627203e9 in breadth, 2.10% below the depth
cutoff of 1.662183e9. The best of the 24 newly computed searches scored
1.482778e9, 10.79% below the cutoff. The final list contained the same 376
polynomials at their declared skews, with labels that reflect the new
seed ranks. The exported winner was byte-identical, s0003 with lattice
score 1.905621e9 and MurphyE 1.985029e-09. The replay took 2m 31s wall.
[Trial summary](../../runs/c214_lambda/results/summary.json) · [Cache provenance](../../runs/c214_lambda/replay/cache.json)

The follow-up compared s0008 with the model winner s0003. The λ replay
introduced no new finalists to sieve. Both polynomials ran twice over
the same seven fresh 5,000-wide algebraic q windows in the 95M–555M
band, with the candidate order reversed inside each window on the
second pass. The geometry was logI 17 and J 32,768. The rational and
algebraic limits were 200M and 300M, lpb 33 and 34, and mfb 64 and 96.
Both passes used declared skews and the frozen binaries from the earlier
matched test sieves. The siever reported `334e4819-dirty`.

| Metric across 95M–555M | s0003 | s0008 | s0008 change |
|---|---:|---:|---:|
| Projected relations, millions | 915.00 | 930.51 | +1.69% |
| Projected GPU days to sieve the band | 68.40 | 68.81 | +0.60% |
| Projected relations/s | 154.84 | 156.52 | +1.09% |

The 95% interval for the yield difference was **+0.61% to +2.79%**.
The two passes independently gave throughput leads of +1.07% and
+1.10%. s0008 led on throughput in five of seven windows. It was 2.26%
slower around 325M and 0.92% slower around 402M, and led by 3.52% in the
highest window. Each candidate's relation file matched byte for byte
between passes in every window. The tools verified 141,977 relations
per pass, including repeated work across passes.

The yield interval clusters by special-q prime and treats repeated
measurements on the same q as dependent. Throughput is a band projection
from two timings per window, with no throughput confidence interval.
The repeats favor s0008 for C214 production at this geometry and q band.
The lead is smaller than the 2.89% measured in the earlier set of windows.
[Combined result and window timings](../../runs/c214_lambda_sieve/results.json) · [Earlier sieves](../../runs/c214_root_testsieve/results.json)

## 2. AS1464 independent seed-ranking check

The same frozen weight replaced 72 of 300 parents on the saved AS1464
420-only effort-50 pool. The earlier run's breadth pools had been
trimmed, so the replay reused the checkpoint-verified breadth scores
for 233 searches, including content derivatives, and ran 72 new
breadth searches. All 16 depth families and four Murphy refinement
families were reused. The best replacement scored 7.179553e7, 2.74%
below the depth cutoff of 7.381826e7.

The same 338 finalist polynomials and declared skews survived. The
winner's seed rank shifted from s0017 to s0015. Its exported polynomial
was byte-identical, with lattice score 7.953996e7, MurphyE 6.396194e-08,
and tracker E 2.46138670e-12. The replay took 3m 50s wall. Across the
two pools, the frozen weight changed breadth allocation without
improving the final results. [Trial summary](../../runs/as1464_lambda/results/summary.json) · [Cache provenance](../../runs/as1464_lambda/replay/cache.json)

## 3. AS1464 and AS3270 allocation controls

The controls searched the polylocal tier's multiples of 420 under the
default per-coefficient special-q bound, targeting 400,000 written hits.
They used the same finish settings as the earlier a_d=420-only extended-q
runs: `job:29,30,14,10000000`, lattice `14,8192`, and q band
`10000000,25000000,7`. The controls ran on the same RTX 5070 on November 27.
The original extended-q arms ran on November 25 with source build
`684ef70b…`, and the controls used `367876ae…`.
[Earlier method and calibration](../20261125_as1464_as3270_420/README.md)

| Composite | Stage 1 allocation | Written hits | Stage 1 wall | Winner lattice score | MurphyE | Tracker E |
|---|---|---:|---:|---:|---:|---:|
| AS1464 | 420 only, extended q | 395,375 | 28m 41s | 7.953996e7 | 6.396194e-08 | 2.461387e-12 |
| AS1464 | Multiples of 420, bounded q | 437,522 | 24m 20s | **8.221661e7** | 6.670758e-08 | 2.619076e-12 |
| AS3270 | 420 only, extended q | 396,945 | 26m 41s | **9.385861e7** | 7.631908e-08 | 3.187895e-12 |
| AS3270 | Multiples of 420, bounded q | 495,842 | 23m 38s | 9.014482e7 | 7.299366e-08 | 2.984973e-12 |

The bounded multiple-coefficient run scored **3.37% higher** for
AS1464 and **3.96% lower** for AS3270, both relative to the corresponding
420-only arm. MurphyE and tracker E rank the two arms in the same
direction as the lattice model on each composite. The controls finished
at a_d=2,940 and 3,780, respectively. They overshot the target because
stage 1 commits only complete coefficients, leaving them with about 11%
and 25% more hits than the corresponding extended-q arms. These single
runs used different hit counts and ran on different nights. The score
comparisons are model results. Equal-budget and test-sieve comparisons
remain open, so the two results do not establish a general allocation
advantage. [AS1464 control](../../runs/as1464_control/results/summary.json) · [AS3270 control](../../runs/as3270_control/results/summary.json)

## Separate AS2664 run

AS2664 uses polylocal's C178 tier, multiples of 27,720 and a
1.2 million-polynomial target. Its sieve model was chosen between the
saved C170 and C188 settings (`job:31,32,14.5,35000000`, lattice
`15,8192`, q band 35M–160M). It ran from 02:17:44 to 08:56:30 EST
on November 27. Stage 1 took just under six hours and stopped after
eight coefficients with 1,572,958 hits. The last coefficient,
a_d=249,480, wrote 512,085 of those hits. The effort-0 rank contained
1,479,539 unique polynomials, and stage 3 ran 316 breadth searches,
16 depth searches, and four Murphy refinements.

The model selected Murphy refinement s0198 at its declared skew,
with lattice score 5.474186e8 and MurphyE 3.197497e-08. Its tracker E
was 1.57959677e-13 at skew 61,122,172.53. The total wall time was about
6 h 39 min. [AS2664 polynomial](../../runs/as2664/results/best.poly) · [AS2664 run log](../../runs/as2664.out)

## Reproduction and retained data

`build_replay.py` builds the measurement-only ranking variant from the
repository's compiled objects. The pinned binaries and their hashes are
under `build/20261126-overnight/`. After building the base driver, the two
replay preparations are:

```sh
mkdir -p build/20261126-overnight
cp build/polyselect build/20261126-overnight/polyselect
python3 measurements/20261126_lambda_replays/build_replay.py
python3 measurements/20261126_lambda_replays/prepare_replay.py \
  runs/c214_lambda runs/c214_root_recovery runs/c214 runs/c214_band --expected 24
python3 measurements/20261126_lambda_replays/prepare_replay.py \
  runs/as1464_lambda runs/as1464_420 --saved-breadth --expected 72
bash measurements/20261126_lambda_replays/run.sh launch
```

The queue uses the base driver for all full runs and the ranking variant
for the two trials. A `STOP` file beside this README pauses the launcher.
The launch command reuses completed checkpoints. All new outputs were
retained at this snapshot, including the test-sieve relation files and
the pinned binaries used by the AS2664 run. The three experiments
occupy about 3.0 GiB under `runs/` including their work products.

On December 2 `runs/as2664`, `runs/as1464_control` and `runs/as3270_control` were
trimmed to save disk (each has a `DELETED.txt`). Their effort-0 logs, stage 1 resume
records and breadth pools were deleted, and their hits are kept as `stage1/hits.ms.xz`,
checked against `summary.json`. Every file linked above is still there.

```text
$ du -sh build runs
441M    build
13G     runs
```

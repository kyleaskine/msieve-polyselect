# Stage 1 single-offset centering pilots

## AS2484 C185

Compare the centered half-open window with the quarter-shifted window on the
same coefficient and special-q window. Both arms use two lanes and one offset
per progression. The input is AS2484 (C185), with the saved stage 1 norm
9.243606057930772e27, leading coefficient 27,720 and q from 100,000,000 through
110,000,000 inclusive. The stage 1 selector keeps its existing norm and
collision checks. This pilot uses the local RTX 5070. [Input N](n.txt)

The corrected baseline build was `f0014c085fd6`. Its initial run took 26.54 s
and found 727 valid collisions from 437,790 special-q roots. The exported hit
file contains 717 unique polynomials. The common e0 threshold for this pilot
is printed exp_E ≤ 53.12, the top decile of those 717 control hits, including
ties. Effort-zero size optimization of the control set selected 72 hits at
this threshold.

Candidate build `1f2375ce5e58c` reproduced the 727-hit baseline file byte for
byte in its centered warm-up. The quarter window emitted 695 valid
collisions and 687 unique hits. Exact reconstruction checked membership
for the union of 888 distinct hits. Both windows found 516, the centered
window alone found 201, and the quarter window alone found 171.
At the common cutoff of 53.12, the centered window found 72 and the quarter
window found 94. All 72 control qualifiers also appeared in the quarter
window. The other 22 came from the newly covered region. The best e0 score
was 51.11 in both pools. The best exclusive scores were 53.33 for the
centered window and 52.16 for the quarter window. Using the times below,
the observed cut-passing rates were about 10,185 and 13,229 per stage 1 hour
respectively, an increase of 29.9% on this slice.

## Paired timing

The centered and quarter-window medians were 25.45 s and 25.58 s. The
within-pair median change was +1.14%, with a range of −0.86% to +2.28%.
The timing differences were small and changed sign across pairs. All five
runs of each arm reproduced its warm-up file byte for byte. [Times and hit hashes](timings.tsv)

## Equal-time selection

Both replays received 20.000 s from process launch to the hard-stop signal.
The centered checkpoint retained 545 hits from 325,606 q roots and the
quarter-window checkpoint retained 520 hits from 321,275 roots. Each
checkpoint's CRCs and commit hashes were checked before adding the input N
and sorting the records for import. The exported pools were checked as
multiset subsets of their corresponding full runs. [Checkpoint counts and hashes](timed-pools.tsv)

The timed centered pool had 538 unique hits, of which 54 reached the e0
cutoff. The timed quarter-window pool had 513 unique hits, of which 70
reached it. Both replay pools retained the full-window best e0 score of
51.11.

Both arms used effort 50 for size optimization after e0, with 96 input
polynomials, 24 breadth seeds capped at 2e10 cells, four depth seeds capped
at 2e11 cells, and eight seeds requested for Murphy refinement. The
lattice and q-band scoring parameters are AS2484's saved settings.
Six of the quarter window's 24 breadth seeds came from the newly
admitted region, and one of those six advanced to depth.

| Window | Winning family | Lattice score | MurphyE |
| --- | --- | ---: | ---: |
| Centered | Shared, Y1 = 8940123521514947658727 | 335,756,900 | 7.367288e−9 |
| Quarter | Newly covered, Y1 = 3576497885388390202837 | 339,299,900 | 7.293769e−9 |

The newly covered family raised the winning lattice score by 1.06%. Its
MurphyE was 1.00% lower. These model scores come from one coefficient and
one q window. Test sieving was outside this pilot. [All finalist scores](finalists.tsv)

## Implementation

The experimental build accepts `--offset-alpha 0.25` with `--aprog 1`. For
each p, residues at or above `p² − floor(p²/4)` subtract p². The positive
bound grows monotonically with p, so search setup checks at p_max and
selects the 64-bit key path whenever the signed 32-bit limit is exceeded.
The first boundary test exposed an unsigned wrap in the 32-bit-modulus,
64-bit-key single-offset path. Subtracting in the result width gives the
negative key its correct 64-bit representation. The centered control uses
`--offset-alpha 0.50`.

All 11 host test programs passed. The new boundary case verifies the
modular equation and interval with exact integers, including repeat
special-q roots, a skipped noncoprime q, a wide q and the 32-bit-modulus
case that now needs a signed 64-bit result.

## Resume checks after independent review

Build `96aacea96db9` writes `aprog_quarter: 1` in place of the required
`aprog` key for quarter-window runs. The corrected baseline binary
`f0014c085fd6` rejected an interrupted quarter-window run with
`--allow-other-build` before modifying its hit log. Resuming with the
current binary reproduced all 16 hits and the uninterrupted hit log byte
for byte. All 47 stage 1 crash trials and all 11 host test programs passed.
The current build rejects the original pilot's additive settings because
past cross-build resumes could have mixed windows. Existing pilot hit
exports remain usable for scoring.

Each new time capture writes its requested budget and journal hash beside
the checkpoint. Reuse validates both arms before scoring and rejects
missing metadata, an explicit budget mismatch, differing saved budgets,
or a different checkpoint. The C185 archive's budgets were recovered
from the recorded command and timed-pool table after checking the
checkpoint hit hashes and q-root counts. Reusing it with `--seconds 5`
now fails before any GPU work.

## Reproduction

From the repository root, keep the corrected baseline binary and build the
candidate in a separate directory. The timing script checks the GPU before
each trial, warms up both arms, requires a byte-for-byte match against the
baseline and alternates the run order for five timed pairs. Every timed run
must reproduce its arm's warm-up file.

```sh
make -j8 BUILD=build/offset-window all test
BIN=build/offset-window/polyselect OLD_BIN=build/polyselect WORK=build/offset-window-crash \
  sh tests/crash_stage1.sh
python3 measurements/20261208_stage1_offset_window/test_score_pools.py
sh measurements/20261208_stage1_offset_window/run_stage1.sh \
  build/polyselect build/offset-window/polyselect runs/offset-window-pilot
python3 measurements/20261208_stage1_offset_window/audit.py \
  runs/offset-window-pilot/warmup-0.50/stage1/hits.ms \
  runs/offset-window-pilot/warmup-0.25/stage1/hits.ms
python3 measurements/20261208_stage1_offset_window/score_pools.py \
  build/offset-window/polyselect runs/offset-window-pilot runs/offset-window-scores
```

The audit recovers each hit's signed offset from exact integers after
factoring Y1. It checks possible coprime q, p1 and p2 decompositions within
the observed bounds and checks window membership against the emitted pools.
The score script runs effort-zero size optimization on each full pool. It
also stops fresh runs after 20 seconds, validates the committed stage 1
checkpoint frames, and takes those pools through the same optimization and
lattice scoring. It uses the saved AS2484 lattice, q band and scoring
parameters with a reduced optimization budget suitable for the pilot.

## AS1134 C193

The independent run uses AS1134's first saved leading coefficient, 138,600,
and its stage 1 norm, 1.833129007423602e29. Both arms cover q from 100,000,000
through 110,000,000 with two lanes and `--aprog 1`. The p bounds are
6,094,400 and 14,626,560. The corrected baseline and the centered arm of
build `96aacea96db9` matched byte for byte. [Input N](as1134-n.txt)

The centered and quarter windows emitted 506 and 509 hits from the
same 353,720 q roots. Exact reconstruction accounted for every hit in the
union. The arms shared 388 unique hits, while 114 appeared only in the
centered arm and 117 only in the quarter arm.

All five timing pairs reproduced the warm-up hit files. Median elapsed
times were 25.98 s centered and 26.05 s quarter-window. The median
within-pair change was −0.12%, ranging from −9.80% to +0.27%.
The large fourth-pair difference and slower fifth pair limit what this
slice says about throughput. [Times and hit hashes](as1134-timings.tsv)

The common e0 cutoff was exp_E ≤ 55.99, the centered pool's top decile
including ties. The centered window found 53 qualifiers, of which 51
were shared. The quarter window added ten qualifiers for 61 total.
The best e0 score was 53.01 in both pools. The best scores unique to
each window were 53.67 centered and 55.09 quarter-window. The observed
rates were 7,344 and 8,430 qualifying hits per stage 1 hour, a gain of
14.8% on this slice.

The 20-second replays retained 393 centered hits from 273,486 roots and
391 quarter-window hits from 272,346 roots. Of the 389 and 387 unique
hits, 44 and 51 reached the e0 cutoff. Root optimization used the C185
pilot's seed and cell budgets with AS1134's saved lattice and q band.
[Checkpoint counts and hashes](as1134-timed-pools.tsv)

Both centered-only qualifiers advanced to the four-seed depth round in
the centered arm. Their offsets were −0.39985 and −0.25700 of the
smaller p². The quarter arm sent six newly admitted families to
breadth. Its four depth seeds all came from the shared region.

| Window | Winning family | Lattice score | MurphyE |
| --- | --- | ---: | ---: |
| Centered | Centered only, Y1 = 10343059684837042799891 | 502,038,100 | 9.868561e−9 |
| Quarter | Shared, Y1 = 16417280822433698817931 | 440,927,800 | 8.622288e−9 |

The quarter window's winner scored 12.17% lower on the lattice model and
12.63% lower in MurphyE. The centered winner was the exclusive family
at −0.39985 of the smaller p². The best newly covered finalist scored
365,855,800. The additional e0 qualifiers improved the intake on both
pilots. On C193 the center retained the highest-scoring family, which
supports keeping the quarter window opt-in. Both pilots measured model
scores. [All C193 finalist scores](as1134-finalists.tsv)

```sh
sh measurements/20261208_stage1_offset_window/run_stage1.sh \
  build/polyselect build/offset-window/polyselect runs/offset-window-as1134 as1134
python3 measurements/20261208_stage1_offset_window/audit.py --p-range 6094400 14626560 \
  runs/offset-window-as1134/warmup-0.50/stage1/hits.ms \
  runs/offset-window-as1134/warmup-0.25/stage1/hits.ms
python3 measurements/20261208_stage1_offset_window/score_pools.py \
  --params job:32,33,15,50000000 --qband 50000000,240000000,7 --seconds 20 \
  build/offset-window/polyselect runs/offset-window-as1134 runs/offset-window-as1134-scores
```

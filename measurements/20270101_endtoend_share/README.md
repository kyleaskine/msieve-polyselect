# Where polyselect sits in end-to-end factoring time

2027-01-01. Conditions: 24 finished `cuda-factor` jobs in `~/code/cuda-factor/jobs`, C104 to
C151, each a complete factorization (poly, sieve, post) on this box. No new runs: the
per-stage seconds come from each job's own `state.json`, and the within-polyselect split
from file mtimes in its `polysel/` tree, which the pipeline writes one checkpoint a step.

The question was the user's: a small job where "50% of the time was still in polyselect".
That job is `AS3764160-1128`, a C109, and it is **60.4%**.

## Polyselect's share of the whole factorization

| digits | job | poly s | sieve s | post s | total s | poly share |
|---|---|---|---|---|---|---|
| 104 | c104-2a1585753b4fe7f5 | 121.9 | 38.1 | 51.4 | 211.4 | **57.7%** |
| 109 | AS3764160-1128 | 151.5 | 61.5 | 37.9 | 250.9 | **60.4%** |
| 109 | c109-732c5818ef8d7391 | 163.3 | 71.5 | 97.7 | 332.5 | 49.1% |
| 118 | c118-dfaa9b0659abedb8 | 170.4 | 133.3 | 108.4 | 412.1 | 41.3% |
| 122 | c122-e891a39810c00be2 | 171.3 | 216.0 | 147.8 | 535.1 | 32.0% |
| 125 | c125-56a35c5a586dc019 | 137.2 | 214.4 | 137.7 | 489.3 | 28.0% |
| 126 | c126-a881c5437344ff62 | 160.6 | 358.8 | 173.6 | 693.0 | 23.2% |
| 128 | c128-5859acb875eb303e | 217.5 | 455.3 | 175.5 | 848.3 | 25.6% |
| 131 | c131-e6495d6e50f028ce | 207.7 | 616.2 | 235.1 | 1059.0 | 19.6% |
| 133 | AS3764160-1125 | 180.4 | 618.7 | 200.0 | 999.1 | 18.1% |
| 135 | AS100651008-1176 | 210.6 | 788.2 | 258.8 | 1257.6 | 16.7% |
| 138 | c138-6e0eabcfcb408c44 | 210.7 | 1306.2 | 367.1 | 1884.0 | 11.2% |
| 141 | c141 | 165.9 | 1455.4 | 542.1 | 2163.4 | **7.7%** |
| 142 | c142-eb008f1137aca793 | 234.1 | 1929.5 | 424.5 | 2588.1 | 9.0% |
| 147 | c147-91aba5c6b2d410b4 | **1799.1** | 2418.5 | 757.2 | 4974.8 | **36.2%** |
| 149 | AS3373380-2799 | 2039.3 | 3132.5 | 799.2 | 5971.0 | 34.2% |
| 150 | c150-d0d6e3c6c172807b | 2066.8 | 2544.5 | 1142.8 | 5754.1 | 35.9% |
| 151 | c151-3916c0312492d300 | 2067.4 | 3034.7 | 1008.5 | 6110.6 | 33.8% |

(Eighteen of the 24 shown; the rest interpolate.)

Two things stand out.

**Polyselect time is flat at about 120-235 s from C104 to C142** while sieve time grows 50x,
so its share falls monotonically from 58% to 8%. Below about C120 it is the largest single
phase of the factorization -- bigger than sieving and post-processing together.

**Then it steps by 8x at C147** and goes back to being a third of the job. The cause is a
tier boundary in `polyselect-defaults.json`, not anything gradual. In the defaults these jobs
actually ran (477f02f), at `through_digits` 144 -> 158 `num_polys` goes 30,000 -> 400,000
(13x), `extract` 200 -> 1000 (5x), `seeds` 40 -> 300 (7.5x) and `depth_seeds` 4 -> 16, all in
one digit. Stage 1 alone goes 36 s (C142) to 606 s (C149). HEAD has softened the step but not
removed it: 50,000 -> 300,000 (6x), 200 -> 800 (4x), 40 -> 160 (4x), with depth off on both
sides. **The cliff is still real on HEAD**, and it is still the thing to fix at this size.

## Inside polyselect: where that build's time went

Per-step, from the checkpoint mtimes. **Read this table as what 477f02f did, not as current**
-- the correction below retracts the conclusion this section originally drew from it:

| job | total | stage 1 | e0 stream | resopt | breadth | depth | **murphy** | export |
|---|---|---|---|---|---|---|---|---|
| C104 | 122 s | 3 (2%) | 34 (28%) | 6 (5%) | 11 (9%) | 8 (6%) | **54 (44%)** | 6 (5%) |
| C109 | 151 s | 25 (16%) | 41 (27%) | 6 (4%) | 10 (7%) | 9 (6%) | **54 (36%)** | 7 (4%) |
| C122 | 171 s | 26 (15%) | 32 (18%) | 7 (4%) | 29 (17%) | 13 (8%) | **57 (33%)** | 8 (5%) |
| C142 | 234 s | 36 (15%) | 24 (10%) | 8 (3%) | 67 (29%) | 40 (17%) | 53 (23%) | 6 (3%) |
| C149 | 2039 s | **606 (30%)** | 200 (10%) | 37 (2%) | 477 (23%) | **594 (29%)** | 113 (6%) | 12 (1%) |

On that build the MurphyE stage cost **53-57 seconds at every size from C104 to C142**, and
depth another 8-40 s. At C104 that 54 s was 44% of polyselect and therefore 25% of the whole
factorization.

**Correction (same day, before this was acted on): that is not a standing fixed cost, and
HEAD had already fixed it.** See "The MurphyE finding, retracted" below. The 53-57 s is the cost of
a setting commit 085029a changed two days before this analysis was written.

Stage 1, by contrast, is **2% of polyselect at C104 and 16% at C109** on this build -- and
that is the one number the staleness below makes uncertain, so treat it as "small", not as
exactly 2%.

## How stale these jobs are, and which way that cuts

*(The second half of this section retracts the finding above. It is kept, not deleted: the
measurement was real, the inference from it was not.)*

The user flagged it: `cuda-factor/deps/msieve-polyselect` is at **477f02f (2026-12-27)**,
five commits behind, and two of those commits are "Greatly increased Stage1 hits per second"
and "minor changes to lower the time of polyselect". So these are not today's timings. Two
specific differences, read off the deps copy's own `polyselect-defaults.json`:

- It carries **no `p_max_mult`/`p_scale` keys**, so every job above ran stage 1 at the
  compiled msieve defaults, **m64_s2.4**; current defaults are **m48_s6.0** on every tier.
- Its first tier's `num_polys` is **30,000**; current is **50,000**.

Those pull in opposite directions -- the retune made stage 1 faster per hit, the target asks
for 67% more hits -- so **today's stage-1 share cannot be predicted from these jobs**, and
the stage-1 rows here should be read as "what that build did", not as current.

### The MurphyE finding, retracted

This section first claimed the central finding was not exposed to the staleness, on the
grounds that `git diff --name-only 477f02f..HEAD` touches no `src/ropt` or murphy source. That
reasoning was wrong, and so was the conclusion. The setting lives in a **data** file, not a
source path, and the diff I ran could not see it. Gemini caught it.

Two settings, both changed by commit **085029a (2026-12-30)**, two days before this analysis:

| setting | 477f02f (these jobs) | HEAD | effect |
|---|---|---|---|
| `murphy_rerank` | **key absent** -> follows `rerank` = **4096** cells | **256** | 25.95 s -> 1.63 s a family |
| `depth_seeds` (<= C164) | **4** (16 on the C149 tier) | **0** | depth stage removed |

The per-family murphy costs are measured, not modelled: `measurements/20261223_small_n_floor`
timed the stage rerun from saved pools at 4096, 1024 and 256 cells over ten of these same
jobs -- **25.7-27.5 s (median 25.95) at 4096, 1.9-2.4 s (median 1.63) at 256**. That
measurement is why the user set `murphy_rerank: 256`, and this write-up then reported the
problem it had already solved.

It checks out against the table three ways. Tier 1 is `murphy_seeds` 2, so 2 x 25.95 = 51.9 s
against the observed 53-57 s. The C149 tier was `murphy_seeds` 4, so 4 x 25.95 = 103.8 s
against the observed 113 s. And **not one of the 24 jobs' `settings.json` records a
`murphy_rerank` field** -- which is exactly what the driver does when the key is absent
(`src/driver/pipeline.h:22`, "0 ... is left out of settings.json"), so every one of them ran
the 4096-cell path.

### What the same jobs would cost on HEAD

Murphy and depth only, holding stage 1 at the old build's time, since that part genuinely
cannot be predicted from these jobs:

| job | poly s as run | murphy | depth | poly s on HEAD | share as run | share on HEAD |
|---|---|---|---|---|---|---|
| C104 | 121.9 | 54 -> 3.3 | 8 -> 0 | **~63** | 57.7% | **~41%** |
| C109 `AS3764160-1128` | 151.5 | 54 -> 3.3 | 9 -> 0 | **~92** | 60.4% | **~48%** |
| C122 | 171.3 | 57 -> 3.3 | 13 -> 0 | **~105** | 32.0% | **~22%** |
| C142 | 234.1 | 53 -> 3.3 | 40 -> 0 | **~144** | 9.0% | **~6%** |
| C149 `AS3373380-2799` | 2039.3 | 113 -> 3.3 | 594 -> 0 | **~1336** | 34.2% | **~25%** |

So **updating `cuda-factor/deps/msieve-polyselect` to HEAD is itself the fix** for most of
what this measurement found: about 50-60 s off every job from C104 to C142, and about 700 s
off the C149. No experiment is needed to earn it.

### What survives

- The **shape** of the first table: polyselect's share falls from 58% to 8% across C104-C142
  and steps back up at the tier boundary. Both hold on HEAD, at lower absolute numbers.
- The **tier cliff** at `through_digits` 144, softened but not removed (above).
- **Stage 1 is not the lever below about C125**: 2% of polyselect at C104, 16% at C109. On
  HEAD, with the stage cut to ~63 s at C104, what is left is the **e0 stream** (34-41 s for
  about 30,000 polys, now the single largest step at the small end) plus fixed pipeline
  overhead. Why e0 costs that much on a pool that small is the open question this leaves.


## What this says about M8

`STANDALONE_PLAN.md` records the direction as "stage 1 time dominates (50:1:1)", and M8 is
scoped around sub-coefficient stopping and interleaving stages 2 and 3. That is right for the
sizes those measurements came from -- at C149 stage 1 is 30% and at C188+ it is the
overwhelming majority -- but **it does not hold below about C125, and the M8 levers as scoped
would barely touch those jobs**: sub-coefficient stopping applies to a stage that is 2-16% of
polyselect there.

The lever at the small end **was** the MurphyE stage; on HEAD it is already gone, and what is
left is the **e0 stream** (34-41 s, 27-28% as run and the largest step once murphy and depth
are removed) plus fixed pipeline overhead.

This section originally proposed re-running a C104 and a C109 at `murphy_rerank` 64 and 128
"instead of 256". **That experiment is withdrawn**: these jobs ran 4096, not 256, and at
HEAD's 256 the whole stage is 1.63 s a family, so cutting it to 64 could save at most about
two seconds. The measurement it would have duplicated, `20261223_small_n_floor`, also already
answered the quality half -- at the 30,000-hit tier the best candidate was in the first 16
cells of every pool it checked.

Worth saying plainly: this is wall-clock accounting, not a quality claim. It says where the
seconds went, not whether a cheaper pipeline picks a worse polynomial -- that is a test-sieve
question, and for `murphy_rerank` 256 specifically it is `20261223_small_n_floor` that
answers it, not this.

## Reproducing

    python3 -I measurements/20270101_endtoend_share/shares.py    # both tables

Reads `~/code/cuda-factor/jobs/*/state.json` and `*/polysel/` mtimes. Nothing is written and
no job is re-run. Disk after this write-up: `build` 286M, `runs` 26G.

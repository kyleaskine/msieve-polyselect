# Replay prefixes: how early was the answer already there?

2027-01-01. The M8 stopping study from `STANDALONE_PLAN.md` line 1150 ("replay prefixes...
compare the best family available at each prefix"), done offline against finished runs.

Conditions: 11 complete runs in `runs/`, C134 to C217, each with `stream/e0.log`,
`seeds.json` and `scores/`. **No GPU and no new search** -- every number comes from files the
runs already wrote. Total compute about 20 seconds over 5.0 GB of e0 logs.

## Method, and the one thing that made it cheap

A seed has to be traced back to the stage-1 unit whose hit produced it, and the obvious keys
do not survive the pipeline:

- **`c5` is not the a_d.** Only 32 of 321 seeds on the C164 have a `|c5|` that is one of its
  15 unit a_d values; the rest include values outside the searched range entirely.
- **`Y0` does not survive either** -- translation `x -> x + t` sends `Y0` to `Y0 - t*Y1`.
- **`Y1` does survive.** Rotation is by multiples of `(Y1*x - Y0)` and translation leaves the
  leading linear coefficient alone, so `Y1` is untouched by both sopt and ropt. Checked: **300
  of 300** distinct seed `Y1` values on the C164 appear in `pipeline/top_input.ms`.

So the chain is `seeds.json` -> `Y1` -> the E block of `stream/e0.log` it sits in, and
`e0.log`'s per-unit headers (`E <idx> <a_d> <count> <first> recovered`) give the unit. The
headers sit inside framelog frames, so they are found by position, not at line starts; with
`mmap` plus one ordered regex pass the attribution costs **under a second per 780 MB**.

    python3 -I measurements/20270101_replay_prefix/origin.py runs/<run>   # seed -> unit
    python3 -I measurements/20270101_replay_prefix/curve.py  runs/<run>   # score by prefix

## Phase A: where the eventual winner came from

| run | digits | units | winner's unit | stage-1 hits through it |
|---|---|---|---|---|
| c164 | 164 | 15 | 0 | **2.9%** |
| c152 | 152 | 12 | 0 | **5.4%** |
| c134 | 134 | 2 | 0 | 16.6% |
| c168 | 168 | 15 | 9 | 22.7% |
| c154 | 154 | 11 | 4 | 35.0% |
| c144 | 144 | 2 | 0 | 50.5% |
| c149 | 149 | 12 | 8 | 56.8% |
| c172 | 172 | 15 | 11 | 82.5% |
| c137 | 137 | 2 | 1 | 100% |
| as4788_local | 217 | 3 | 2 | 100% |
| as933436 | 198 | 1 | 0 | 100% (single unit) |

Median on the runs with 11+ units: about **29%**, range **2.9% to 82.5%**. So the winner's
own hit often arrives very early -- but not dependably, and a rule keyed to "have I got the
eventual winner yet" would have been wrong on the C172.

A second pattern: seeds come disproportionately from **late** units (C164's unit 14 gives 52
of 321; C168's units 12-14 give 51, 55 and 37). Larger a_d yields more hits per second --
measured as `hits/s ~ a_d^0.139` on 2026-12-31 -- so later units fill more of the pool.
Truncating loses pool faster than it loses time.

## Phase B: what stopping early would actually have cost

Winner identity is the wrong question, because a run stopped early declares its own winner.
The right one is the score gap. For each prefix, the best score reachable from seeds
originating in units 0..k, as a percentage of the full run's best:

| run | units | best score reachable by prefix (% of full run) |
|---|---|---|
| as4788_local (C217) | 3 | 94 · 99 · 100 &nbsp;&nbsp; *(hits 21 · 61 · 100%)* |
| c149 | 12 | 92 · 96 · 96 · 96 · 96 · 96 · 96 · 96 · 100 ... |
| c152 | 12 | 100 at every prefix |
| c154 | 11 | 93 · 93 · 93 · 98 · 100 ... |
| c164 | 15 | 100 at every prefix |
| c168 | 15 | 90 · 90 · 97 · 97 · 97 · 97 · 97 · 97 · 97 · 100 ... |
| c172 | 15 | 86 · 94 · 94 · 94 · 94 · 94 · 98 · 98 · 98 · 98 · 98 · 100 ... |

Collected by hit fraction:

| stopped by | best reachable | median | worst |
|---|---|---|---|
| 10% of hits | 93, 94, 96, 97, 100, 100 | **96%** | 93% |
| 25% of hits | 93, 94, 94, 96, 100, 100, 100 | **96%** | 93% |
| 33% of hits | 94, 96, 98, 98, 100, 100, 100 | **98%** | 94% |
| 50% of hits | 94, 96, 98, 100, 100, 100, 100 | **100%** | 94% |

**After a tenth of stage 1, the best score already within reach is a median 96% of what the
full run finished with, and never below 93%.**

### The bound runs the helpful way

This is not a simulation of a truncated run, and the difference matters, so: the pool is the
top `extract` by exp_E, and units 0..k are a **subset** of all units. A candidate from unit
j <= k that made the full run's top `extract` beat all but `extract`-1 entries globally, so
inside the subset it can only rank higher -- it is still in the prefix-k run's pool. Every
early-unit seed of the full run is therefore also available to a run stopped at k, which
makes this curve a **lower** bound on what stopping would have scored, not an upper one. A
real truncated run has these seeds *plus* others promoted from below the global cut.

(I had this backwards in the script's first draft. The conclusion was the same but the
reasoning was inverted, which would have mattered to anyone reading it.)

Two things understate the curve, both in the safe direction: the seed step takes the top 300
of resopt's 1000, so a prefix-k run holding extra candidates could drop one of these from its
300; and a seed the full run never deepened contributes only its breadth score.

## What it is worth

At a score-to-sieve-time elasticity of **1.0** (derived in "Where the rule should stop"
below, from the seven-arm C130 test sieve and the C208 one; an earlier draft of this section
used 0.8 and was wrong), giving up a fraction of score multiplies sieve time by 1/score. So
the median 4% score give-up at a tenth of stage 1 costs roughly **4.2% more sieve time**.

Against that: at C149 and up, stage 1 is about 30% of polyselect and polyselect about a third
of the job, so dropping 90% of stage 1 saves on the order of **9% of total job time** for
about **2.3%** given back in sieving -- a net win around 7%, and substantially more at C217,
where stage 1 is a far larger share. Below about C125 it is worth nothing, because stage 1 is
2-16% of polyselect there (`measurements/20270101_endtoend_share/`).

### Addendum (same day): the curves are step functions, and unit granularity is already fine where it matters

Re-running `curve.py` over all 11 joinable runs to check whether a single elasticity describes
these curves. **It does not, and the shape matters more than the slope.** Every curve is a
step function: the score sits flat for long stretches and jumps when one particular unit
contributes a better family. c149 goes 92 / 96 (and holds 96 across units 1-7, from 9% to 37%
of hits) / 100; c172 goes 86 / 94 (held to 26%) / 98 (held to 69%) / 100. Fitting
`score ~ fraction^sigma` gives sigma between 0.017 and 0.039 depending purely on which step
you straddle, so **the "+0.033 per ln(pool)" from `20261230_ad_tail_law` is a between-run
average and is not the marginal return at a given moment inside a run** -- the marginal return
is zero most of the time and then a 4-6 point jump. Any stopping rule that assumes a smooth
return is modelling something these curves do not do.

The other finding is about granularity, and it cuts against slicing as a *prerequisite*. The
first unit's share of total hits:

| run | units | unit 0 share | run | units | unit 0 share |
|---|---|---|---|---|---|
| as933436-360360 | 1 | 100% | c149 | 12 | 6% |
| c137 | 2 | 63% | c152 | 12 | 5% |
| c144 | 2 | 50% | c154 | 11 | 4% |
| as4788_local | 3 | 21% | c164 | 15 | 3% |
| c134 | 2 | 17% | c172_center | 15 | 2% |
| | | | c168 | 15 | 1% |

Every run with 11 or more units gives its first decision point at 1-6% of hits and subsequent
ones every 4-8%, which is ample for a "stop at about a third" rule.

**Correction (2027-01-01, later the same day).** This paragraph first went on to say the
coarse runs "are all small jobs where stage 1 costs minutes and stopping is worth nothing
anyway", and concluded that sub-coefficient slicing is not needed for the stopping decision.
**That is wrong, and `as4788_local` is the counterexample sitting in the table above**: it is
the **C217**, the largest job in the set at **91.67 h of stage 1**, and it has **three**
coefficients. A peer review flagged the C217 case; checking it against the coefficient
timings settles it.

Its boundaries are 19.18 h, 56.25 h and 91.67 h, so stage 1 can only stop at one of those.
`measurements/20270101_stopping_rules` puts the economic target for this job at **22.6 h** --
which falls in the gap between the first two, so the rule overshoots to **56.25 h, 2.5x its
own target**, and that run saves 3.3% where the other five save 8-24%. Coefficient
granularity is fine in *hit share* on runs with many coefficients and useless at C217, where
one coefficient is a third of the whole search. So **slicing is on the critical path at the
top end after all**, for the stopping decision itself and not only for overshoot and
wall-clock spacing.

## Phase C: one real truncated run, and it lands on the prediction

The C172 was the worst case in Phase B (86% reachable after unit 0), so it is the one to
check. A genuine run was made on unit 0 alone -- `hits.ms` filtered to `c5: 2520` (raw stage-1
hits split cleanly by `c5`, 15 distinct values, one per unit), then the real
`polyselect import` and `polyselect ropt` with the C172's own recorded settings
(`job:30,31,14,25000000`, lattice `14,8192`, qband `25000000,105000000,7`, extract 1000,
seeds 300). The import returned **exactly 14,212 polynomials**, matching e0.log's unit-0
count, which confirms the truncated pool is the full run's unit 0 and nothing else.

| | inputs | breadth searches | winner | score | MurphyE |
|---|---|---|---|---|---|
| truncated (unit 0) | 14,212 | 301 | murphy s0001 | 167,596,900 | 2.817e-08 |
| full run (15 units) | 759,075 | 320 | breadth s0019 | 195,468,300 | 3.296e-08 |
| | | | | **85.7%** | **85.5%** |

**Phase B predicted 86%; the real run scored 85.7%.** The cheap offline method is accurate to
0.3 of a percentage point on the hardest case, which is the result that matters -- it means
the other ten curves can be trusted without spending a GPU on them.

Two things worth noting. The truncated run got **no benefit from its much larger share of
unit-0 seeds**: it ran 301 breadth searches all drawn from unit 0, against the full run's 13
from that unit (Phase A histogram), and still finished 0.3pp *below* the bound rather than
above it. The best unit-0 polynomial was already among the few the full run picked, so the
288 extra seeds from deeper in the same pool added nothing. And the small shortfall is the
funnel's own selection, not the pool: only 16 of 301 searches are deepened, and the two runs
deepened different sets -- the full run's winner was a `breadth` result, the truncated run's a
`murphy` one.

### The funnel is a floor

| | stage 1 | funnel | total |
|---|---|---|---|
| full run | 9,476 s | 1,519 s | 11,477 s |
| truncated | skipped (fed stored hits; ~630 s for one of 15 units) | 1,804 s | ~2,430 s |

The funnel costs the same whatever the pool size -- 1,804 s on 14,212 inputs against 1,519 s
on 759,075 -- because `extract`, `seeds` and the depth and murphy counts are fixed. So
truncation saves stage 1 only, and at the C172 that is 83% of polyselect, but nothing goes
below the ~1,800 s funnel floor. That is also the argument for the interleaved design: the
funnel is paid once per run regardless, so running it periodically has to be a cheaper
variant than this one.

### Where the rule should stop

The elasticity to use is **e = 1.0**: d(log sieve seconds) / d(log score) = -1. Two
independent measurements agree on it.

- `measurements/20261223_murphye_elasticity` test-sieved **seven** polynomials from one
  finished C130 job under one fixed parameter set and fitted **-1.077 +/- 0.219** (r2 0.890)
  over the five arms that reach the relation target. It also decomposes: yield per special-q
  rises at **+1.15 +/- 0.06** while cost per special-q rises at only **+0.15 +/- 0.04**, and
  1.15 - 0.15 = 1.00.
- The 2026-12-30 C208 test sieve gives ln(0.816) / ln(1.228) = **-0.99** on its single step.

**Correction.** This section first used 0.8, taken from that C208 sieve as 18.4% / 22.8% --
a ratio of percentages, not of logs. For a step as large as +22.8% that understates the
elasticity badly: an elasticity of exactly 1.0 predicts a sieve time of 1/1.228, which is
**-18.6%**, against the -18.4% measured. The C208 point was never evidence for 0.8; it is
evidence for 1.0, and reading it the other way took the one sieve that agreed with the C130
study and made it look like a disagreement. It also said the C208 sieve was "the only direct
measurement of score against sieve time this project has", which was simply false -- the
seven-arm C130 study above predates it by a week. Gemini caught both.

With e = 1.0, giving up a fraction of score multiplies sieve time by 1/score, so asking what
sieve time would make each stop break even:

| stop at | score | stage 1 saved | sieve time cost | break-even sieve time |
|---|---|---|---|---|
| unit 0 (2% of hits) | 85.7% | ~8,840 s (2.46 h) | **+16.7%** | **~14.7 h** |
| unit 6 (31% of hits) | 98% | ~6,540 s (1.82 h) | **+2.0%** | **~89 h** |

A C172 sieve on this box is plausibly 10-30 h, so **stopping at unit 0 now straddles
break-even and loses outright on any sieve under 14.7 h**, while stopping around 30% of the
hit target wins for any sieve shorter than about 89 hours -- which is every job of this size.
The correction moves both numbers against the aggressive stop and changes none of the
direction: the knee in the curve and the economics still agree that the target is **roughly a
third of the hit target, not a tenth**, and the case for it is now stronger, not weaker.

Caveat that remains: both measurements are of *MurphyE or window score* against sieve time at
C130 and C208. Neither is at C172, and the C130 study's own sharpest finding is that **inside
the top few percent neither metric orders candidates correctly** -- its arm1 had 2.5% less
MurphyE and a 1.3% lower window score than the pipeline's pick and sieved 2.2% *faster*. That
is a warning about the last 2%, which is exactly the margin a stop at unit 6 is trading.

## What this does not answer

Phase C has now been done on the hardest case and agreed with the prediction to 0.3pp, so the
remaining uncertainty is whether that agreement holds at other sizes -- the C217, where stage
1 dominates most and the payoff is largest, is the one worth a second run.

What none of this touches is the **quality** question: every score here is the lattice window
model. The tie between that model and real sieving is now two test sieves (C130 seven-arm,
C208 single step), both agreeing on an elasticity of 1.0 in the large -- but neither resolves
the top few percent, where the C130 study found the ordering unreliable. A stopping rule that
gives up 2% of model score should be test sieved before it ships, not argued from the model
that chose it.

Reproducing Phase C:

    awk 'BEGIN{RS="";FS="\n"} {for(i=1;i<=NF;i++) if($i ~ /^c5: /){split($i,a," ");
      if(a[2]==2520){print $0"\n"; break}}}' runs/c172_center/stage1/hits.ms > unit0.ms
    build/polyselect import --run-dir DIR --input unit0.ms --policy canonical-v1 --sopt-threads 8
    build/polyselect ropt --run-dir DIR --params job:30,31,14,25000000 --lattice 14,8192 \
      --qband 25000000,105000000,7 --extract 1000 --resopt-effort 50 --seeds 300 --budget 3.0 \
      --maxcells 200000000000 --depth-maxcells 6000000000000 --depth-seeds 16 --murphy-seeds 4 \
      --rerank 4096 --keep 200 --score-top 32 --finalists 32 --maxlines 1000 --umax 20000 \
      --workers 2 --ropt-threads 2 --sopt-threads 8 --score-threads 8

The run directory (`build/phaseC/c172_k0`, 1.5 G) and `unit0.ms` (5.9 M) are deleted after
this write-up; the block above rebuilds them in about 30 minutes of GPU.

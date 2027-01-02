# Retuning `num_polys` to `t*`, and trimming `seeds` (2027-01-01)

M8 Piece 2. `measurements/20270101_stopping_rules/` found the fixed stopping rule
`t* = eps*sigma*T_sieve` ~ 3.3% of sieve time captures 89% of the coefficient-granularity
oracle and never loses. That was measured by stopping finished runs. This applies it
forward, as the `num_polys` a tier asks for, and trims `seeds` using
`measurements/20270101_funnel_below_c170/`.

CPU only, read-only over `runs/` and the earlier measurements. No GPU, no new runs.

## The obstacle: only one run in `runs/` is on HEAD's progression settings

`make_settings` writes a `progression` key only when `p_max_mult` / `p_scale` differ from
msieve's 64 / 2.4, so its absence means 64 / 2.4. Of the 20 runs with a hit target,
**nineteen are 64 / 2.4 and one (c168) is HEAD's 48 / 6.0** -- and the difference is not
small: c168 found 838.9 hits/s at C168 against c167's 131.7 and c172's 85.6. So the
historical run times cannot be read as HEAD's without a correction.

The correction comes from `measurements/20261227_pscale_sweep/`, which swept the 3x3 grid
on a fixed C170 coefficient and window: `m48_s6.0` found **30,015 polynomials in 61.8 s
(486 hits/s)** against the `m64_s2.4` control's **6,647 in 46.5 s (143 hits/s)** --
**3.40x the raw hits an hour**. Every rate below is an observed 64 / 2.4 rate times 3.40.

That is one coefficient at one size, and the C208 half of the same sweep gives different
deep-tail ratios, so treat the rates as +/- 50%, not as a calibration.

## What stage 1 currently costs, as a share of sieve time

`T_sieve` from the fit in `20270101_stopping_rules/` (28 cuda-factor jobs with real sieve
seconds, C104-C158, `ln T = -6.5701 + 0.0981*digits`, R2 0.989, validated at C208 to +17%).
Stage 1 time is `num_polys / rate`, which assumes hits arrive at a steady rate within a run.

| tier | `T_sieve` | hits/s (est.) | `num_polys` | stage 1 share |
|---|---|---|---|---|
| through C144 | 0.5 h | 2,410 | 50,000 | **1.1%** |
| through C158 | 2.1 h | 1,020 | 300,000 | 3.9% |
| through C164 | 3.8 h | 588 | 600,000 | 7.5% |
| through C172 | 8.3 h | 291 | 1,200,000 | **13.8%** |
| through C186 | 32.7 h | 121 | 2,400,000 | **16.8%** |
| through C200 | 129.2 h | ~60 (interp.) | 3,200,000 | ~6.9% |
| through C210 | 344.5 h | 44 | 4,000,000 | 7.4% |
| through C220 | 918.9 h | ~30 (extrap.) | 4,000,000 | ~4.0% |

**C172 and C186 are the outliers**, at two to four times the share of every neighbour, and
**C144 is under-provisioned** at 1.1%. The ladder is not internally consistent, and that
argument needs no `T_sieve` precision at all: whatever the true sieve times are, C172 and
C186 cannot be right if C158, C200, C210 and C220 are.

## The finding that makes the target easy: it is nearly flat in hit count to C186

`t*` is a time, so the hit count that buys it is `0.033 * T_sieve * rate`. Sieve time
doubles every 7.06 digits while the hit rate falls at almost exactly the same pace, so the
product is **nearly constant up to C172**:

| | C158 | C164 | C172 | C186 | C206-C210 |
|---|---|---|---|---|---|
| `T_sieve * rate` | 7.71M | 8.04M | 8.70M | 14.2M | 54.6M |

So one hit target of about 300,000 is the `t*` answer for everything from C145 to C172, and
the current 300,000 at the C158 tier is already right. What is wrong is that the tiers above
it grow `num_polys` as though sieve time were the only thing changing.

## Why the size of the cut is safe: the measured prefix curves, not the extrapolation

`measurements/20270101_replay_prefix/` replayed 11 finished runs and asked what score a run
stopped after a fraction of its hits could still have reached. The pool it draws from is a
**subset** of the full run's, so every figure is a **lower** bound on what stopping would
really have scored:

| stopped by | median reachable | worst |
|---|---|---|
| 10% of hits | 96% | 93% |
| 25% of hits | 96% | 93% |
| 33% of hits | 98% | 94% |
| 50% of hits | 100% | 94% |

Validated end to end: a real truncated C172 run scored **85.7% against a predicted 86%**.

At an elasticity of 1.0 (`20261223_murphye_elasticity`, -1.077 +/- 0.219; the C208 sieve
gives -0.99), a score loss of x% costs x% more sieve time. So for the C186 tier, cutting
2,400,000 to the `t*` figure:

- stage 1 **5.89 h -> 1.08 h, saving 4.81 h**;
- score cost 4-7% (the 10%-of-hits row, which is where 1.08 h lands), so **1.31-2.29 h** of
  extra sieving;
- **net 2.5-3.5 h saved on a 38.6 h job, 6-9%**, and the worst case is still a win.

That matches `20270101_stopping_rules`' 12.3% median over six runs, and the sign does not
turn over at any sieve length in its 0.3x-3.0x sweep.

## What was set

`num_polys` at **4% of `T_sieve`** -- the conservative end of the 3.5-5% band, against the
3.3% the derivation gives -- and `seeds` from `20270101_funnel_below_c170/`.

| tier | `num_polys` | | `seeds` | |
|---|---|---|---|---|
| through C144 | 50,000 | **150,000** | 40 | **80** |
| through C158 | 300,000 | 300,000 | 160 | 160 |
| through C164 | 600,000 | **320,000** | 200 | 200 |
| through C172 | 1,200,000 | **350,000** | 300 | **200** |
| through C186 | 2,400,000 | **570,000** | 300 | **200** |
| through C200 | 3,200,000 | **1,100,000** | 300 | **200** |
| through C210 | 4,000,000 | **2,200,000** | 300 | **200** |
| through C220 | 4,000,000 | 4,000,000 | 300 | **200** |

- **`seeds` 300 -> 200**: the funnel audit found 94.8% of top-5 and 88.4% of top-16 breadth
  slots inside e50 ranks 1..100 over 27 runs, and only 2.7% / 10.5% from the back half of a
  300-seed pool against a random 50%. Its own recommendation was ~150; 200 is above that
  floor, because the 5th-best family is past rank 150 in 3 of 22 such runs, and it makes the
  ladder 40 -> 80 -> 160 -> 200 -> 200 rather than a step.
- **The C144 -> C145 cliff** was `num_polys` 50,000 -> 300,000 (6x) and `seeds` 40 -> 160
  (4x) at one digit. It is now 150,000 -> 300,000 (2x) and 80 -> 160 (2x). The `num_polys`
  half of that is not a compromise: the C144 tier measured **1.1%** of sieve time, so `t*`
  wants it **raised**, and the funnel audit separately said the seed ramp should start above
  40 (at 40 seeds the top-5 reaches rank 36/40 and 38/40, so the ranking has little power
  left across the slice it keeps).
- **`extract` is left alone** at 200 / 800 / 1000. No measurement here touches it, and the
  4x step at C145 is not something this data can speak to.
- C200 and C220 have no run with a target in `runs/`, so their rates are interpolated and
  extrapolated; C220 lands on its current 4,000,000 either way.

## Caveats, and what would overturn this

- **Not test sieved.** This is the judge the project uses and it has not run. M8 Piece 3 is
  a matched `testsieve.sh` on these defaults; until then the score figures are model
  rankings.
- The hit rates rest on **one 3.40x measurement at one C170 coefficient**, applied across
  C144-C220. If the true multiplier is 2x, every share above rises by 70% and the cuts
  should be deeper, not shallower; if it is 6x, C164 and C172 are nearer correct. The
  direction is robust, the landing point is not.
- `T_sieve` is extrapolated up to 4.6 doublings past its fit range on one validation point.
- The prefix curves are a **lower** bound, which is the helpful direction, but they come
  from 11 runs and the offline replay understates early leaderboards, so a rule keyed to
  early pool density cannot be scored from them.
- Stage 1 time is taken as linear in hits. Within a run it roughly is; across the `a_d`
  sequence the later coefficients are slower, so a cut to a third of the hits saves somewhat
  **more** than a third of the time.
- **The funnel is a floor** (`20270101_replay_prefix/`): about 1,800 s at C172 regardless of
  input count, because `extract`, `seeds`, depth and murphy counts are fixed. At the new
  C172 target stage 1 is about 1,200 s, so the funnel now dominates that tier and further
  `num_polys` cuts there buy nothing. Cheapening the funnel is the next lever, not a smaller
  `num_polys`.

## Correction: the bottom tier was priced at its top digit, and `t*` ignored e0 (same day)

Gemini caught the first half, and chasing it exposed the second. Both are mine.

**The `through_digits: 144` tier spans C100-C144, and was priced at C144.** A tier's
`through_digits` is its *top*, and 144 was the lowest tier, so one row covered **45 digits**
across which sieve time varies **47-fold**: measured 38.1 s (C104), 61.5 s (C109), 133.3 s
(C118), 216.0 s (C122), 358.8 s (C126) against the 1,912 s the fit gives C144
(`20270101_endtoend_share`). Pricing that row at 1,912 s raised `num_polys` 50,000 ->
150,000 for jobs whose entire sieve is under a minute.

**And `t*` prices only stage 1, while at small n the e0 stream is most of what a hit costs.**
From `20270101_endtoend_share`'s per-stage table, e0 is about **14-22 s fixed plus 0.40 ms a
hit** (34 s at ~30,700 hits, 200 s at 467,908). Against stage 1's per-hit cost:

| | C116 | C137 | C144 | C158 | C172 | C206 |
|---|---|---|---|---|---|---|
| stage 1 a hit | 0.027 ms | 0.141 ms | 0.486 ms | 0.980 ms | 3.44 ms | 22.8 ms |
| e0's share of the marginal cost | **93%** | **73%** | **44%** | 28% | 10% | 2% |

So below about C150 the `t*` arithmetic understates what a hit costs by 1.4x to 14x, and the
raise it recommended was the wrong sign for the smallest jobs. `20261223_small_n_floor`
independently treats **C104-C130** as one band and took about **45 s off its ~100 s floor**
"on a run whose whole sieve is 38-460 s" -- raising the hit target there hands that straight
back, with e0 the stage that grows.

**Fixed** by splitting the row at the same boundary that measurement uses:

| tier | `num_polys` | `seeds` | basis |
|---|---|---|---|
| through **C130** | **50,000** | **40** | HEAD's values, unchanged: e0 is 73-93% of a hit's cost here and polyselect already costs 1.5-3x its own sieve |
| through **C144** | **70,000** | **80** | 4% of `T_sieve` at **C137, the band's middle**, with e0's 0.40 ms a hit counted |

C131-C144 spans only 1.8x in sieve time, so pricing it near the middle rather than the top is
the whole difference; the old row spanned 47x, which is why the same method failed there.

**What this leaves open.** The same e0 correction shifts the tiers above it too, by less:
roughly 150,000-190,000 at C158 (set: 300,000), 260,000 at C164 (set: 320,000) and 311,000 at
C172 (set: 350,000), fading to nothing by C186. Those were **not** changed here -- the e0
slope rests on two points at different n, which conflates pool size with the cost of sopt on
a bigger number, and 300,000 at C158 is HEAD's own long-standing value. Resolving it needs e0
timings at a fixed n across pool sizes, which no measurement here has. It is a Piece 3
question, and it points the same way as everything else in this file: **down**.

**And the C145 cliff is reduced, not removed.** 70,000 -> 300,000 is 4.3x where it was 6x,
but the discontinuity is real and visible in the job data -- C142 polyselect 234 s (9.0% of
its factorization) against C147's **1,799 s (36.2%)** -- because the C145 tier raises the
target, doubles `seeds` again and turns depth on at once. A tier near C150 is the obvious
answer and nothing here measures one.

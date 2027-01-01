# Which stage-1 stopping rule, compared offline on finished runs

2027-01-01. **CPU only, read-only over `runs/`, no GPU and no new search** -- 5.7 s a pass,
about a minute for every sweep here. Prompted by a design proposal from Gemini, whose closing suggestion was exactly
this: simulate the rules before writing any pipeline code.

**Headline: the fixed rule `t* = eps*sigma*T_sieve` wins, and the adaptive refinement is not
merely unnecessary -- it loses money in the regime that matters most.** Over six runs with
three or more coefficients, the fixed rule saves a median **12.3%** of total job time against
running every coefficient, against the hindsight oracle's 13.8% -- **89% of what was available
to any rule**, from a rule that reads nothing. The adaptive rule saves 10.7% at the central
sieve estimate and **costs up to +5.8%** when sieving is long. The cause is structural and is
the useful finding here, so it is written up in full below.

## Conditions

- The 12 run directories under `runs/` that carry both `seeds.json` and `stream/e0.log`. Six
  have three or more coefficients and a reconstructable timeline; those are the ones a
  stopping rule can act on, and the only ones scored. Skipped and why:
  **as933436-360360** and **as9336_c144_5min** (one unit), **c134 / c137 / c144** (two units),
  **c168** (15 units but a resumed run whose `logs/stage1.log` retains only 3 of 15
  coefficient timings).
- Everything comes from what the runs already recorded: per-coefficient wall seconds from
  `logs/stage1.log`'s `coeff A: N polys in T s` lines, per-unit hit counts and the Y1 -> unit
  join from `stream/e0.log` and `seeds.json` (the key found in
  `measurements/20270101_replay_prefix/`), and every scored candidate from `scores/*.json`.
- **Elasticity 1.0**, from `measurements/20261223_murphye_elasticity` (seven-arm C130 test
  sieve, -1.077 +/- 0.219) and the C208 sieve (-0.99). **sigma 0.033** per ln(pool), from
  `measurements/20261230_ad_tail_law`.

### The sieve-time estimate, and why it is swept

`T_sieve` is an input to every rule here and is not measured for these runs. It is fitted
over **28 finished `cuda-factor` jobs with real measured sieve seconds on this box**, C104 to
C158:

    ln T_sieve = -6.5701 + 0.0981 * digits        R2 0.989, doubling every 7.06 digits

The runs scored here reach C172 and C217, so this is an extrapolation of 14 to 59 digits. One
independent check is available: the C208 equal-time test sieve recorded in
`polyselect-defaults.json` reports +22.4% relations worth 1.85 GPU days, which at elasticity
1 implies a total sieve of **243 h**, against the fit's **283 h** -- **+17%** at 50 digits
beyond the data. That is better than this kind of extrapolation deserves, but it is one point,
so **every conclusion below is stated against a 0.3x-3.0x sweep of `T_sieve`** rather than
against the point estimate. That sweep is also what a user on another card gets for free.

## Method

    python3 -I measurements/20270101_stopping_rules/simulate.py  runs/<run> ...
    TSIEVE_SCALE=3.0 python3 -I .../simulate.py runs/...    # sweep the sieve estimate
    SIGMA=0.018      python3 -I .../simulate.py runs/...    # sweep sigma
    python3 -I measurements/20270101_stopping_rules/gapscale.py runs/...   # leaderboard fit

Each rule is priced as total job time if it stopped after unit k:

    T_total(k) = stage1(0..k) + funnel + T_sieve / score_ratio(k) ** eps

`score_ratio(k)` is the replay study's prefix bound. The funnel term is identical for every
rule on a run so it cannot change the ranking; the ~1,800 s floor measured in Phase C still
applies to all of them. Rules: **t\*** stop at the first boundary with elapsed stage 1 >=
`eps*sigma*T_sieve`; **1/3** stop at the first boundary past a third of the run's hits;
**adaptive** Gemini's `eps*T_sieve(S1)*sigma*r_hat(S1) <= 1`; **adapt-cal** the same with
sigma fitted from the leaderboard instead of fixed; **oracle** the best boundary in hindsight,
a bound on any rule rather than a rule.

A note on the implementation, because the first version was a strawman: the rule is specified
over "top K **distinct** breadth families", and a single breadth search emits about 32 rows
whose scores differ in the third digit. Ranking raw rows drives every gap to ~0, inflates
`r_hat` about 12x, and the rule then never fires on any run. Families are therefore keyed by
the seed the search came from, one best row each.

## Results

Saving against running every coefficient. Negative is better; no rule loses at the central
estimate. (`results.txt` has the full output and both sweeps.)

| run | digits | units | t* | 1/3 | adaptive | adapt-cal | oracle |
|---|---|---|---|---|---|---|---|
| as4788_local | 217 | 3 | -3.3% | -3.3% | -3.7% | -3.3% | -3.7% |
| c149 | 149 | 12 | **-11.7%** | -7.2% | -8.9% | -10.7% | -12.5% |
| c152 | 152 | 12 | -12.9% | -9.6% | **-15.1%** | -11.7% | -15.1% |
| c154 | 154 | 11 | -8.4% | **-10.8%** | -10.5% | -8.4% | -10.8% |
| c164 | 164 | 15 | -24.3% | -17.3% | **-26.4%** | -21.2% | -26.4% |
| c172_center | 172 | 15 | **-16.3%** | -11.1% | -10.8% | -14.1% | -16.3% |
| **median** | | | **-12.3%** | -10.2% | -10.7% | -11.2% | **-13.8%** |

**t\* captures 89% of the oracle's median saving.** "Stop at a third of the hits" captures 74%
and needs no sieve estimate at all, which is worth something on an unknown card.

### The adaptive rule stops at unit 0 on every single run

That is the whole story of its numbers. It is not responding to the data; it fires at the
first opportunity in all six cases. It looks competitive only because the oracle also happens
to be unit 0 or 1 in four of the six -- an accident of this sample, not a property of the
rule. The sweep exposes it:

| | t* | 1/3 | adaptive | adapt-cal | oracle |
|---|---|---|---|---|---|
| `T_sieve` x0.3 | -35.9% | -24.3% | -35.9% | -33.2% | -35.9% |
| `T_sieve` x1.0 | -12.3% | -10.2% | -10.7% | -11.2% | -13.8% |
| `T_sieve` x3.0 | -2.9% | -3.3% | **+0.3% (worst +5.8%)** | -1.8% | -4.0% |

**When sieving is long, the adaptive rule loses** -- a median +0.3% and up to +5.8% worse than
not stopping at all -- while `t*` never loses (worst +0.0%) and the hit-fraction rule never
loses (worst -0.3%). Long sieves are large composites, which is exactly where stopping is
worth the most absolute hours.

### Why: the leaderboard's gap scale is a sample-size artefact

`sigma` sits in an exponent, `exp(-(u_1 - u_k)/sigma)`, so the rule is exponentially sensitive
to it. Fitting `u_1 - u_k = sigma * ln k` on each prefix's own leaderboard shows the fitted
scale is not a property of the search at all -- it is a property of how many families have
accumulated:

| run | prefix 0 | | | | -> full run |
|---|---|---|---|---|---|
| c172_center | **0.131** (13 fam) | 0.103 | 0.086 | 0.069 | **0.055** (300 fam) |
| c164 | **0.148** (14 fam) | 0.114 | 0.069 | 0.063 | **0.030** (300 fam) |
| c152 | **0.101** (23 fam) | 0.086 | 0.069 | 0.069 | **0.040** (300 fam) |
| c149 | 0.053 (26 fam) | 0.055 | 0.045 | 0.035 | 0.036 (300 fam) |

Over the **full** leaderboard the fitted scale is 0.025-0.077 with a median of **0.036**
across all 11 runs that have 10 or more families, so `sigma = 0.033` is very nearly right
*for a finished run* (`gapscale.py`). At prefix 0 it is 2-4x larger,
because the k-th best of 13 draws sits much further below the best than the k-th of 300. The
rule reads those wide early gaps as "the leader is far clear, nothing is coming" and stops,
when all they mean is "few families so far". `r_hat * t` -- which the derivation wants near 1
-- is **0.00-0.34 at prefix 0** and only reaches ~1 at the end of the run, when the decision
is moot.

A reviewer sharpened the mechanism: the `k` in `k = 5..20` has to satisfy `k << N`, and at
`N = 13` rank 13 is the *bottom* of the sample rather than a point in its upper tail, so the
estimator is being read off the wrong part of the distribution entirely. The same review
proposed a second cause -- that `scored()` takes each family's best row across
`final`/`depth`/`breadth`, so a depth-lifted leader would widen `u_1 - u_k` against
un-deepened peers. **Checked and rejected**: recomputing the scale from `breadth.json` alone
moves it by at most 0.004 with inconsistent sign, and on c172 -- the run offered as the
evidence -- breadth-only gives **0.0560 against the mixed 0.0549**, i.e. slightly *wider*.
c172 simply has a wider tail scale than the other runs.

The failure at 3x sieve has the same root. Once `r_hat` underflows toward zero, the product
`eps * T_sieve * sigma * r_hat` is below 1 *whatever* `T_sieve` is, so **the sieve-time input
drops out of the decision entirely** -- the rule's whole economic basis stops being consulted
exactly when it matters. Self-calibrating sigma (adapt-cal) helps but cannot fix this, because
the calibration is contaminated by the same small-sample effect: it stops at units 2-4 instead
of 0, recovering 11.2% against t\*'s 12.3%.

### `t*` does not need sigma to be right

Sweeping sigma over 0.018 to 0.060 -- a 3.3x range, spanning both the tail law's between-run
0.033 and the flat in-run ~0.018 of the replay study's addendum -- moves t\*'s median saving
only from 12.1% to 10.9%. Unit boundaries are coarse enough that a 3x error in sigma usually
does not change which unit you stop at. For a parameter this uncertain, that insensitivity is
worth more than a sharper rule.

## What this means

1. **Ship the fixed rule.** `t* = eps*sigma*T_sieve` with eps=1.0 and sigma=0.033, evaluated
   at coefficient boundaries, captures 89% of the available saving, never loses at any sieve
   length tested, and survives a 3x error in sigma. It needs one number the pipeline does not
   have today: an estimate of the job's sieve time.
2. **Do not build the adaptive layer.** Not as specified. Its signal is small-sample noise in
   the leaderboard's gap structure, and its failure mode is silent -- it drops the sieve-time
   term and stops at the first boundary. If it is revisited, the fix is not a better
   `r_hat`: it is to make the early leaderboard a real sample, which costs the funnel runs
   Phase C showed bought nothing.
3. **A hit-fraction fallback is worth having.** "Stop past a third of the hits" gets 74% of
   the oracle with no sieve estimate and no score model, which is the right default for a box
   with no calibration -- and it was the user's own instinct.
4. **Sub-coefficient slicing IS on the critical path at the top end.** The C217 is the proof
   and it is the one run here that barely benefits. Its coefficient boundaries are 19.18 h,
   56.25 h and 91.67 h; `t*` for it is **22.6 h**, which falls in the gap, so the rule
   overshoots to 56.25 h -- **2.5x its own target** -- and saves 3.3% where the other five
   save 8-24%. One C217 coefficient is a third of the entire search, so no
   coefficient-boundary rule can implement a 3.3% budget there. On runs with 11+
   coefficients, boundaries every 4-8% of hits are already fine and slicing buys only
   overshoot and resume granularity. (This corrects the granularity conclusion first drawn in
   `20270101_replay_prefix`, which wrongly lumped the C217 in with the small coarse runs.)

## What this does not answer

- **Six runs, and the C217 contributes one of them with three coefficients.** Every conclusion
  about large N rests on as4788 plus the extrapolated sieve fit. The sweep is the guard, not
  a substitute for a C198+ run with a real sieve time.
- **The oracle here is the best *coefficient boundary*, so the 1.5-point gap between `t*` and
  the oracle is not a bound on what any rule could achieve.** A rule acting on finer units has
  strictly more stopping points available, so its oracle can only be better -- and the C217,
  where the boundaries straddle `t*` by 2.5x, is exactly where a finer grid would pay. Read
  "89% of the oracle" as "89% of what was reachable at coefficient granularity", which is the
  right comparison for judging the adaptive rule (it also acted at those boundaries) and the
  wrong one for judging slicing.
- **The offline replay systematically understates the early leaderboard.** A prefix-k
  leaderboard here holds only the families the *full* run's funnel happened to score from
  those units -- 13 for c172's unit 0, where Phase C's real truncated run ran 301. So this
  simulation cannot fairly evaluate *any* rule that keys on early leaderboard density,
  including the adaptive one. The diagnosis above does not depend on that (it is about the
  scale's sample-size dependence, which runs the same way with 301 families), but the
  adaptive rule's measured -10.7% should be read as "cannot be evaluated here", not as a fair
  score.
- **No test sieve.** Every score is the lattice window model. The C130 study found that model
  does not order the top few percent correctly, which is the margin these rules trade.
- **Determinism is unresolved and is a design question, not a measurement.** A rule keyed to
  measured wall seconds cannot satisfy the ordering-policy rule in `CLAUDE.md` (same input and
  config, byte-identical output, independent of timing). `t*` as simulated here is keyed to
  elapsed seconds. Keying it to a deterministic proxy instead -- hits, or a slice index, with
  the sieve estimate as config -- keeps "deterministic given the config", which is the most
  any quality-based stop can offer.

## Reproducing

    D=measurements/20270101_stopping_rules
    RUNS=$(find runs -maxdepth 3 -name e0.log | sed 's|/stream/e0.log||' \
           | while read d; do [ -f "$d/seeds.json" ] && echo "$d"; done | sort)
    python3 -I $D/simulate.py $RUNS                      # the table above
    TSIEVE_SCALE=3.0 python3 -I $D/simulate.py $RUNS     # the sweep that sinks the adaptive rule
    python3 -I $D/gapscale.py $RUNS                      # full-leaderboard gap scale

Reads only `runs/` and `~/code/cuda-factor/jobs/*/state.json` (for the fit, reproduced in this
README rather than recomputed by the script). Writes nothing, re-runs nothing, no GPU.
Disk after this write-up: `build` 286M, `runs` 26G -- unchanged, nothing was built.

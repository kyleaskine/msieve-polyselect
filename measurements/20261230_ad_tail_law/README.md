# What a_d is worth: the exp_E tail law

2026-12-30, written up 2026-12-31. CPU only, read-only over `runs/`. No GPU.

## Why

The user's framing: *"We are searching for results that are really far down the tail. Each
polynomial that we select is the best of 400k, or 800k, or 2M... And then we want to more
reliably get the best of those top .001%. It's hard to really get a sense of in any number of
tests. I'd prefer a method where we start with a theory from the math."*

That is exactly right, and it is why A/B tests of a_d selection cannot settle the question:
the quantity they measure is an extreme order statistic whose run-to-run spread is larger
than any plausible effect. So this measures the parent distribution instead, and derives what
a change to a_d is worth from it.

The occasion was a proposal (from Gemini) to replace the a_d grid with a "multiplier-free"
generator: take all 31-smooth integers in a window and rank them by
`J(a_d; β) = β·log(a_d) − Σ α_proj`.

## The law

Stage 1 does not deliver a typical polynomial. It delivers the extreme lower tail of exp_E
(`lognorm + expected_rotation_gain`, `src/score/stats.cpp:136`), which is the key the e0
ranking sorts on (`src/driver/pyformats.h:95`). For a parent with an exponential lower tail
of scale θ, the k-th best sits about θ·ln k above the best, so:

> **A shift of δ nats in the tail is worth e^(δ/θ) times the hits.**

θ is remarkably stable. Fitting exp_E at rank k against ln k over k ∈ [20, 5000], for all 67
(run, a_d) pairs with at least 20,000 hits:

| | |
|---|---|
| θ over ranks 20–5000 | **0.359 – 0.430**, R² ≥ 0.996 (most ≥ 0.998) |
| θ over ranks 1–20, where the winner sits | median **0.361** (noisy per a_d: 5 points) |

Both estimators agree closely enough that the exchange rate is solid:

| tail shift | worth |
|---|---|
| 0.1 nat | **≈ 1.3× the hits** |
| 0.25 nats | ≈ 2× the hits |
| 1 nat | ≈ 16× the hits |

This is the number that makes the rest of the analysis quantitative, and it cuts both ways:
it says a 0.1-nat improvement is worth a lot, and that nothing available from a_d choice is
anywhere near 1 nat.

## What a_d actually does to exp_E

### The closed form is right

`E[α_proj(p^e ‖ a_d)] = −(log p/(p−1))(1 − p^−e)`, summed over a_d's prime powers, with
marginal value 1/p^e per step — which is what makes the classic ladder 60, 420, 840, 2520,
27720, 360360 a ladder. Against the mean projective alpha of every effort-0 hit of the four
AS1464 (C158) arms, 1.35M hits over six a_d (`alpha_proj.txt`):

| a_d | hits | measured | predicted | 840 → a_d measured | predicted | diff |
|---|---|---|---|---|---|---|
| 840 | 86,329 | −1.8825 | −1.5726 | — | — | — |
| 2520 | 403,237 | −2.0103 | −1.6947 | −0.1277 | −0.1221 | −0.0057 |
| 27720 | 192,599 | −2.2377 | −1.9126 | −0.3552 | −0.3401 | **−0.0151** |

The level carries a constant offset (the formula is a per-prime expectation over a_d alone),
but the **differences — what it claims to predict — hold to 0.015 nats over a 0.34-nat
range.** The theory is sound.

### And it does not help, because exp_E already contains it

α_proj is inside exp_E (`expected_rotation_gain`, `stats.cpp:101`), so the e0 gate already
prices it. Worse, the gain is cancelled. Since
`exp_E = lognorm + α_proj + expected_alpha(log S) + incr`, every row below is an identity —
`Δlognorm + Δα_proj + Δrest = Δexp_E` — and it holds across the whole 33× range
(`alpha_proj.txt`):

| a_d | Δ lognorm | Δ α_proj | Δ rest | **Δ mean exp_E** |
|---|---|---|---|---|
| 840 | — | — | — | — |
| 1260 | −0.0288 | −0.0381 | +0.0657 | −0.0012 |
| 1680 | −0.0415 | −0.0487 | +0.1078 | +0.0177 |
| 2520 | −0.0633 | −0.1277 | +0.1646 | −0.0264 |
| 5040 | −0.1047 | −0.1754 | +0.2779 | −0.0022 |
| 27720 | −0.2020 | −0.3552 | **+0.5394** | **−0.0178** |

A larger a_d buys lognorm *and* projective alpha, and pays for both in rotation room. The
first two columns grow steadily with a_d, the third grows just as steadily against them, and
the sum stays within 0.027 nats of zero at every step. Nothing reaches exp_E. Across the six C158 a_d — one N, a 33× range of a_d (`tail_law.txt`):

| a_d | hits | mean exp_E | top 0.2% | Δ mean | Δ tail | × hits |
|---|---|---|---|---|---|---|
| 840 | 86,329 | 45.8178 | 42.7400 | — | — | 1.00 |
| 1260 | 141,031 | 45.8167 | 42.7600 | −0.0011 | +0.0200 | 1.06 |
| 1680 | 256,888 | 45.8355 | 42.8500 | +0.0177 | +0.1100 | 1.36 |
| 2520 | 403,237 | 45.7915 | 42.8000 | −0.0263 | +0.0600 | 1.18 |
| 5040 | 281,870 | 45.8156 | 42.8600 | −0.0022 | +0.1200 | 1.39 |
| 27720 | 192,599 | 45.8001 | 42.9000 | −0.0177 | **+0.1600** | **1.56** |

**The mean is flat — 0.044 nats over 33×, with no trend — while the tail degrades by 0.160
nats.** The mean is not what stage 1 delivers, so the tail is the number that decides, and by
the exchange rate the largest a_d needs **1.56× the hits** to break even.

## The economics

Larger a_d does run faster, because its smaller norms admit more collisions. From the arms'
stage-1 logs (recorded at the time; see Provenance):

| arm | polys/s | vs the 420 arm | tail cost | net |
|---|---|---|---|---|
| linear_420 (840, 1260, 1680) | 1271 | 1.00× | 1.00× | 1.00× |
| smooth_beta010 (2520) | 1394 | 1.10× | 1.18× | 0.93× |
| linear_2520 (5040) | 1290 | 1.01× | 1.39× | 0.73× |
| smooth_27720 (27720) | 1558 | **1.23×** | **1.56×** | **0.79×** |

The throughput gain is real but smaller than the tail cost at every step. Climbing the ladder
past the tier default is a net loss at C158 — not a large one, but a loss.

## Where the best tail sits, by size

Within-run comparison at equal rank fraction, so throughput is held out
(`tail_law.txt`'s second table):

| run | a_d compared | best tail | position | margin vs smallest |
|---|---|---|---|---|
| c149 | 12 | 420 | smallest | — |
| c152 | 12 | 840 | 2nd smallest | −0.030 (0.92×) |
| c154 | 11 | 1260 | 3rd smallest | −0.100 (0.76×) |
| c164 | 15 | 12600 | mid-range | −0.020 (0.95×) |
| c172_center | 15 | 2520 | smallest | — |
| as4788_local (C217) | 3 | 277200 | smallest | — |

The best tail is at or near the **smallest** a_d searched in five of six runs, and the
margins are modest (0.76×–0.95× the hits). This is also the direct counterexample to the
worry that 277200 is too small at C217: it has the best tail of the three searched, matching
`20261123_c217_ad/lowq.txt`, where at C210 a_d 277200 had the best window yield at nearly
every q.

## Why the A/B could not have answered this

Three things, each enough on its own.

1. **The noise floor.** Splitting each run's own candidate families in half at random and
   re-picking, 200 times per run, moves the winning score by a median of **3.4%** (p90 8.4%,
   p99 14.0%). A single run cannot resolve anything smaller.
2. **The arms were not comparable.** `linear_420` searched three coefficients (840, 1260,
   1680); the other three searched **one each** (2520, 5040, 27720). Most of the between-arm
   difference is which single coefficient, not which rule. And the pool-size elasticity of
   the final score is only **+0.033 per ln(pool)** (+2.3% per doubling, 46 runs), so arms
   that differ 2.5× in pool differ ~3% for that reason alone.
3. **The parents already explain the result.** Predicting each arm's outcome from nothing but
   the mean exp_E of its own top 800, at −0.15 per nat: predicted
   0.0 / −2.0 / −4.7 / −8.5%, observed 0.0 / +0.9 / −2.1 / −7.2%. Every residual
   (+2.9 / +2.7 / +1.3%) is inside the 3.4% noise floor. The A/B measured its arms' parent
   distributions, which is what this write-up measures directly and more precisely.

`smooth_beta010`'s winner was in fact **bit-identical** to `as1464_control`'s.

## On the proposal itself

- **The smoothness evidence is the base rate.** 28 of the 29 distinct a_d in these runs
  (96.6%) are 13-smooth — the same rate as the reported 96% of *winners* — because
  `AdSequence` (`src/stage1/coeff.cpp:202`) already requires `a_d/multiplier` to be 97-smooth
  with every exponent at most `power_limit`. Over the wider set of 54 a_d ever searched the
  base rate is 92.6%. Winners are smooth because candidates are smooth.
- **The proposed list is a subset of the existing grid.** Its 12 entries are all 420·k with
  k ∈ {1,2,3,4,6,11,12,18,22,33,44,66}, every one already admitted. It is a re-ordering, not
  a new generator.
- **J degenerates to "smallest first".** In-sample over 39 runs, J at β = 0.05/0.10/0.13/0.20
  names the run's actual winner 4 times (10.3%) — identical to plain "smallest a_d", and
  below the random baseline of 11.3%. "Smoothest a_d" gets 23.1% and "most stage-1 hits"
  20.5%, and those two name the same a_d only 13% of the time (within-run Spearman between
  α_proj and family count: −0.341).

## What this means

**No change to the a_d grid.** Its ascending order already encodes the one robust finding —
that the smallest admitted a_d usually has the best tail — and nothing in the proposal adds
information the funnel does not already have, because exp_E contains α_proj and the e0 gate
already ranks on it.

The one direction the data does point is **the opposite of a smoothness ladder**: at C158
every step up costs more tail than it gains in throughput, and at C210/C217 the smallest a_d
searched had the best tail and the best window yield. That makes the large-digit tiers'
multipliers (138600 at C200, 360360 at C210) the thing worth testing, which is the
follow-up the user chose to do next.

More generally, the exchange rate is the useful product here. Any future change to stage 1
can be priced in nats of tail: **0.1 nat ≈ 1.3× the hits, 0.25 nats ≈ 2×.** That is a far
cheaper test than a run-to-run A/B, whose noise floor is 3.4%.

## Provenance

The four AS1464 A/B arms were deleted from `build/checks_20261230_ad/` outside the session
that analysed them, so **their raw `stream/e0.log` cannot be regenerated.** `per_ad.tsv` —
per-a_d order statistics of exp_E — is what survives of them, and it is sufficient for every
number above except the throughput table, whose stage-1 logs are gone and whose figures are
quoted as recorded. The arms were: `linear_420` (840, 1260, 1680; 581,606 polys in 457.5 s),
`linear_2520` (5040; 478,126 in 370.7 s), `smooth_beta010` (2520; 329,078 in 236.1 s),
`smooth_27720_q400M` (27720; 229,588 in 147.4 s), all on AS1464 (C158) on the RTX 5070.

The per-run rows of `per_ad.tsv` come from `runs/*/stream/e0.log`, which is still on disk and
can be re-derived with `summarize_e0.py` directly.

The noise floor, the pool elasticity, the J in-sample test and the 54-a_d base rate were
computed in the same session from `runs/` by joining raw stage-1 hits to scored candidates
through **Y1** — which sopt and ropt preserve, since rotation changes only c2, c1 and c0 —
giving 15,262 attributed families with 0 unmatched. Those scripts are not committed here;
the method is as described, and the inputs are in `runs/`.

## Reproduce

```sh
cd measurements/20261230_ad_tail_law
python3 -I summarize_e0.py NAME ../../runs/<run>/stream/e0.log    # add a run to per_ad.tsv
python3 -I tail_law.py                                            # theta and the economics
python3 -I alpha_proj.py EXTRACT...                               # needs the deleted arm data
```

`summarize_e0.py --extract[=COL]` reads a two-column `a_d exp_E` file; the arm extracts put
exp_E in field 3. Disk after this write-up: `build` 224M, `runs` 24G — it wrote nothing
outside this directory.

# Which leading coefficients for a degree-5 C217? (2026-11-23)

**Question.** The user is about to start polynomial selection on a C217 (after its last
ECM), with someone else running degree 6. What range of a_d should the degree-5 stage 1
cover? polylocal's table ends at C216 (`_PARAM_TABLE`: 360360 below 216 digits; at C216
and above it asks for `--min-coeff`, `--high-coeff-mult` and `--num-polys`).

**Conditions.** CPU only and read only. Nothing ran on the GPU. Inputs:
- the run directories in `runs/`: `backups/c156` to `backups/c210`, `as3366_c208`, its
  `_union` and `_last2`, and `c214`;
- the C208's msieve-s stage 1 log
  (`~/code/polyselect-distributed/polylocal-work/f85839f8-…/msieve.log`);
- the tables in `../20261117_c214/` and `../20261115_as3366/`;
- the msieve-s memory `project_stage1_ad_policy` (the 14-job tail study).

The C217's N isn't known yet, so its projection covers log10 N from 216.0 to 217.0.

## Results

**Per hit, quality falls with a_d.** Share of the e0 best 10,000 over share of hits
(`../20261117_c214/by_ad.txt`, `by_ad_c208.txt`), by multiple of 360360:

| ×k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C208 | 1.20 | 1.17 | 1.11 | 1.09 | 1.01 | 0.97 | 0.84 | 0.96 | 0.81 | | | | |
| C214 | 1.27 | 1.21 | 1.00 | 1.11 | 0.99 | 1.09 | 0.91 | 1.04 | 0.83 | 1.04 | 0.69 | 1.02 | 0.70 |

- The k that add 7², 3⁴, 11² or 13² (×7, ×9, ×11, ×13) are the weakest on both jobs,
  at 0.69 to 0.91.
- The powers of 2 hold up best (×2, ×4, ×8).
- This agrees with the 14-job tail study in msieve-s: about −10% per doubling of a_d,
  +11% for 3², and losses for 5² and 7².

**Per GPU hour the order is the same** (`c208_per_hour.py`, output in
`c208_per_hour.txt`). The C208 is the only job with a timing for each coefficient.
- Hits per root are flat across a_d, at 1.13 to 1.25e-3.
- Roots/s rise slightly with a_d, from 4,370 to 5,290 (about +3% a doubling).
- So hits per hour run from 19.1k to 22.1k, and the good hits per GPU hour (the share
  above times the hit rate, against the nine coefficients' mean) follow the per-hit
  order:

  | ×k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
  |---|---|---|---|---|---|---|---|---|---|
  | good hits per hour | 1.11 | 1.12 | 1.09 | 1.08 | 1.01 | 0.95 | 0.82 | 0.96 | 0.87 |

**Where the winners came from** (`raw_ad.py`, output in `raw_ad.txt`). The raw a_d is the
final c5 divided by λ = Res(f, g) / N, the multiplier CADO's sopt applies.

| job | coefficients searched | winner's raw a_d |
|---|---|---|
| C188 | 60060; 138600 × 1..5 | 277200 (138600 × 2) |
| C207 | 360360 × 1..6 | 720720 (× 2) |
| AS3366 C208 | 360360 × 1..9 | 1441440 (× 4) by the model; 2882880 (× 8, above 2^32) by the test sieve |
| C210 | 138600 × 1..2, 360360 × 1..5, 1021020 × 1..7 (up to 7.1M) | 138600, the smallest |
| C214 | 360360 × 1..13 | 2162160 (× 6) |

- On the five jobs above 187 digits, every winner came from raw a_d between 138,600
  and 2,882,880.
- The C210's seven 17-chain coefficients (up to 7,147,140) and the C214's ×7 to ×13
  produced none.
- Below 187 digits the winners sit anywhere in the chain. The C166's came from 2520 ×
  23 of 26, so the winner is partly a draw.

**A C217's stage 1 geometry and pace (projected, not measured)** (`geom217.py`, output in
`geom217.txt`). This uses `../20261115_funnel/geometry.py`'s port of `coeff_bounds` and
`coefficient_ranges`, with the default norm and its cap.
- **p range and work per root.** For 360360 × 1..12 at log10 N 216.0–217.0, p runs
  from about 32–39M to 77–93M. On the C208 it was 14–16M to 35–38M.
  - So each special-q has 2.5–3.0 million entries, 2.1–2.3 times the C208's at the
    same a_d.
  - The time per root scales with the entries.
- **The engine's pace.** This tree on the C208 above 2^32 ran 4,678 roots/s on ×1 and
  5,180 on ×7, which is entries × roots/s ≈ 6.1–6.3e9. msieve-s below 2^32 gave 5.9–6.2e9.
  - So a C217 should run about **2,000–2,500 roots/s on the RTX 5070**.
- **Hits per root.** The collision model ((entries / p_max)²) puts them at 0.90–0.92 of
  the C208's. It gives 0.94–0.95 for the C214, where the measured value is 0.975
  (2,159,081 hits from 1,880M roots, against 1,363,534 from 1,157M).
- **Per coefficient over 1..2^32.** The C214 averaged 145M special-q roots per
  coefficient, ranging from 100M to 203M. At the projected pace that is:
  - **about 16–20 h of 5070 for an average coefficient** (11–28 h over that spread);
  - about 155k hits each, or 8–10k hits an hour (the C208 gave 19–22k).
- **A 2M-hit target** (polylocal's C202–C215 tier) is then about 13 coefficients, or 9–11
  days of a 5070.
- **Checking it.** The first finished coefficient's log line checks the projection. The
  C214's own stage 1 time would check the model sooner. The model puts that job at about
  2,800–3,100 roots/s on a 5070, so 7–8 days for its 1,880M roots.

## What it means

**The range.** Use 360360 × k, from k = 1 up to about k = 12 at most: a_d from 3.6e5 to
about 4.3e6.
- Best first by the tables above: ×1, ×2, ×4, ×3, ×6, ×8, ×5, ×10, ×12.
- Skip ×7, ×9, ×11 and ×13.
- At the projected 16–20 h a coefficient, 3 to 5 days of the 5070 covers about 4 to 7
  of them, so a C217 run will barely leave the range the winners came from.

**More GPU time** (superseded 2026-11-24 by "The band in the first pass" below). Past the first six or so, the special-q band 2^32..2^33 on ×1, ×2 and
×4 should beat going further up in a_d.
- On the C208 that band gave the same hits per root as below 2^32 (`../20261115_as3366/`).
- In the pooled best 10,000 it held 1.02–1.06 times its share of hits, about 1.1 times
  the band below it on the same coefficient.
- ×1's band would then be about 1.3 times an average hit, against at most 1.04 for any
  new coefficient past ×8.
- Expect little from it. On the C208, 55.7 GPU hours in that band bought a polynomial
  1.2% cheaper to sieve (`../20261120_as3366_testsieve/`).
- Running it needs this tree (`--qmax` above 2^32). msieve-s stops at 2^32 − 1.

**The order.** A best-first order needs `polyselect stage1 --coeff-list` (or `polyselect
run`, which takes the same stage 1 options), which runs coefficients in file order.
msieve-s and polylocal take a contiguous range. There, `--min-coeff 360360
--high-coeff-mult 360360` with a stop at the budget gives ×1..×k. That is as good for
k ≤ 6, where it takes ×5 in place of ×8, but past that it takes in ×7 and ×9.

**How much it matters.** The coefficients' good-hit rates per hour span about ±15%, so
the a_d choice is a second-order lever. The GPU hours spent on stage 1 matter more, then
how deep root optimization goes. Every rate here is e0's (effort-0 exp_E). The window
score shows no a_d bias against e0 (`../20261117_c214/ad_resid.txt`), but only test
sieving judges.

## The band in the first pass (the user's follow-up, 2026-11-24)

The user: if the band 2^32..2^33 is slightly better per hit, or at least no worse, why
not search it in the first pass, over fewer coefficients from 1 to 2^33?

**Yes. This replaces "More GPU time" above.**

**The comparison** (`plans.py`, output in `plans.txt`). Both plans use the best-first
order and the per-hit factors from the tables above.
- **Plan A** searches each coefficient over 1..2^32, one base unit each.
- **Plan B** searches each over 1..2^33, which costs 1.86 base units. The band
  2^32..2^33 has 0.86 of the special-q roots below 2^32. On the C208 it gave the same hits
  per root, at a similar pace: 4,678–5,180 roots/s, against msieve-s's 4,370–5,289 below.

| budget (base units) | A: coefficients, mean per hit | B: coefficients | B/A, band equal | B/A, band ×1.08 |
|---:|---|---|---:|---:|
| 4 | ×1, 2, 4, 3: 1.145 | ×1, 2, 4 | 1.052 | 1.089 |
| 6 | ×1, 2, 4, 3, 6, 8: 1.102 | ×1, 2, 4, 3 | 1.059 | 1.096 |
| 9 | ×1..×12 less 7, 9, 11: 1.074 | ×1, 2, 4, 3, 6 | 1.047 | 1.084 |

- **Most of the gain doesn't depend on the band.** B stays on the best coefficients:
  ×1 and ×2 run 1.19–1.24 per hit, while the ones A moves on to (×3, ×6, ×8) run 1.00–1.06.
- **The band's edge adds about 4 points.** It held 1.02–1.06 in the pooled best 10,000
  on all nine C208 coefficients.
- **It is about half as many coefficients for the time, not slightly fewer.** At the
  projected C217 pace a coefficient to 2^33 is 30–37 h of 5070, so 3 to 4 days covers ×1,
  ×2 and part of ×4.
- **Expect little.** About 5–10% more good hits per GPU hour. On the C208, 83% more
  stage 1 time (55.7 h in the band) bought 1.2% of sieving time.
- **Past 2^33 is untested.** Each further doubling of q costs about twice the band before
  it (the prime count doubles).

**Running it:**
- **One run:** `polyselect stage1 --coeff-list FILE --qmax 8589934592`. Each coefficient
  is then one unit of 30–37 h, and an interrupted unit (Ctrl-C twice, a crash) is redone
  from the start.
- **Shorter units:** a run directory per (coefficient, band). Use the default q range for
  the base, and `--qmin 4294967296 --qmax 8589934592` for the band, so each unit is
  16–20 h. Then concatenate the runs' `stage1/hits.ms` for `polyselect import`, as the
  C208 union did; the import deduplicates.
- **The C214 band** (running now) checks the edge at C214 sizes.
  - If the band comes out equal, B still leads by about 5%.
  - If it comes out worse (no C208 coefficient did), the later coefficients go back to
    1..2^32. With a run directory per band, that is decided coefficient by coefficient.

### Checked against the C208 union (2026-11-24)

A review of the plan by another model (GPT Astra, pasted in by the user) pointed out two
things about `plans.py`.
- It gives each base coefficient one unit of time, and uses per-hit enrichment from the
  best 10,000.
- Two nearly equal-cost choices can instead be compared directly against the union's own
  e0 best 1,000, counting unique hits.

Reproduced from `runs/as3366_c208_union/import`:
- **Hours:** msieve-s's below 2^32 from `c208_per_hour.txt`, and this tree's above it from
  `runs/as3366_c208_q2/logs/stage1.log`.
- **Bands:** a union hit is in the upper band when its Y1 isn't in `runs/as3366_c208`'s
  corpus.

| C208 work | stage-1 hours | hits in the union's best 1,000 | per hour |
|---|---:|---:|---:|
| A: ×1, ×2, ×3, ×4 below 2^32 | 26.55 | 266 | 10.02 |
| B: ×1, ×2 in both bands | 25.66 | 260 | 10.13 |

- **B leads by about 1%**, inside the noise (about ±6% on counts near 260). plans.py's
  5–10% is optimistic.
- **Per unique hit, the upper band over the lower** on the seven coefficients searched
  in both: 1.008 in the union's best 10,000 and 1.038 in its best 1,000.
  - The per-a_d trend that plans.py uses (1.20 at ×1 down to 0.81 at ×9, best 10,000) is
    flatter in the best 1,000. Below 2^32: ×1 52 of 120,313 hits, ×2 84 of 145,062, ×3 76
    of 133,118, ×4 54 of 112,389.
- **For the C217:**
  - Start with 360360 × 1, 2, 4 and treat the 5–10% as provisional.
  - Reallocate from the first units: crossings of one common e0 threshold per measured
    GPU hour.
- **The band's per-hit edge is mostly sopt's candidate spread** (`../20261124_q_quality/`).
  A sopt without it would leave B only what staying on smaller a_d is worth.

## Skew at low q (the user's follow-up, same day)

The user: "it seems like at some point the skew will become too much and will crush you
in what should be the most profitable part of the yield curve if you go too small."

**The effect is real.** Two test sieves on C208s measured it:
- In msieve-s (2026-10-06), polys of skew 1.33e9 sieved 15–20% worse at q = 80M.
- Here, last2 (skew 2.29e8) against union (5.52e8): +14% at 60M, crossing near 350M,
  and 1.2% less sieving time overall (`../20261120_as3366_testsieve/`).
- The cause: a special-q lattice can't realize a skew much above (I/J)·q.

**Raw a_d is a weak handle on skew** (`skew_ad.py`, output in `skew_ad.txt`; about 300
seeds on each of five jobs).
- **sopt's multiplier.** Effort-50 sopt multiplies f by λ = Res(f, g)/N. The median λ
  per coefficient is 6 to 490, so the seeds' c5 runs from 1e6 to 1e9 whatever the raw
  a_d.
- **Skew against a_d.** The seeds' skew falls 7–19% a doubling of raw a_d (log2 slopes
  −0.10 to −0.31). After ropt, the C214's ×1 seeds have a median skew of 2.4e8, against
  1.4e8 for ×12.
- **The union winner's high skew came from λ.** It is raw ×4 with λ = 4 (c5 5.8e6).
  last2 is raw ×8 with λ = 40 (c5 1.2e8).

**The window model sees the effect by skew, hardly by a_d** (`lowq.py`, output in
`lowq.txt`). For each seed's best breadth polynomial it reads the model's yield per
special-q at the job's 7 q points (`scores/breadth.tsv`).
- **Per doubling of skew,** y(qmin)/y(qmax) falls:
  - 5.6–6.5% with I/J = 2 (16e, J 32768: the C207 and C208);
  - 2.4–2.6% with I/J = 4 (17e, J 32768: the C210 and C214), and on the C188's 15e,
    whose skews are lower.
- **At I/J = 4 the profile is flat up to about 8e8,** twice (I/J)·qmin. Above that it
  drops: 1.42 above 8e8 and 1.12 above 1.6e9, against 1.53.
- **Per doubling of raw a_d** it moves only 0.5–1.5%, in favor of larger a_d.
- **Where a_d shows it:** on the C208, ×1's best polynomial is 0.924 of the best at 80M,
  but the best at 290M–500M. ×8's best is the best at 80M–220M and 0.954 at 500M. On the
  C214 and C210 (I/J = 4) no coefficient has a low-q dip.

**The model gets the shape right** (`testsieve_shape.py`, output in
`testsieve_shape.txt`). On the C208 pair, the model's last2/union ratio runs from 1.087
at 80M to 0.961 at 500M, and the test sieve's from 1.128 to 0.983.
- The model has 87% of the measured slope.
- It is 2–4 points low at every q. Its error is mostly a level, not the skew effect.

**Where skew does bite here: the winners.**
- **C214.** The winner has skew 1.12e9, three times (I/J)·qmin (3.8e8 at 95M).
  - In the model, its y(qmin)/y(qmax) is 1.28, against about 1.54 for a typical seed:
    about 17% short at the low end, relative to its yield at 555M.
  - It wins the window over 95M–555M on its high-q yield.
  - All ten best final rows sit at skew 8e8–1.2e9 (ratio 1.26–1.43).
  - The winner's skew comes from λ = 1 (its c5 is the raw 2162160). That coefficient's
    seeds have a median λ of 67 and skew 2.7e8.
- **C210.** The winner is at 5.87e8, with ratio 1.48.

**What it means for a_d:**
- **The per-hit tables need only a small correction.** e0's exp_E is skew-blind, so
  they overstate small a_d. But the correction is about the model's 0.5–1.5% a doubling,
  against e0's −10%, so the order above stands.
- **The lattice shape matters more than how small a_d goes.** At I/J = 2 the C208's ×1
  lost 8% at qmin; at I/J = 4 nothing showed.
- **The risk is in the funnel's choice of the final polynomial**: a small λ, and ropt's
  skew. Not in stage 1's a_d.
- **For the C217:** if the window winner's profile is tilted like the C214's, test-sieve
  it against the best flatter finalist over the band that will really be sieved.

**Disk.** Nothing outside this directory was written.

# Predicting which raw hits reach depth

**Follow-up.** [47 additional inputs and the C206 run](validation.md) show where the original cutoffs miss winners. Across 64 standard searches, 62 winners passed 0.005. Five smaller jobs with narrower searches are reported separately.

The [replay plan and queue](replays.md) test the cutoff on C206 and C217 and an earlier stage 1 stop on C206.

December 12, 2026. Retrospective CPU analysis of 22 different composites from C148 through C217. Each run sent 1,000 hits from effort zero to effort 50, 300 parents to breadth and 16 families to depth. We use one run per composite, including the bounded controls for C157 and C158, the centered C172, the C208 union, the original lower-band C214 and the C217 pool. The targets are the saved depth selections and **lattice-model** winners. No GPU runs or test sieves here.

## Before sopt

The [multiplier study](../20261123_sopt_lambda/README.md) measured the rational approximation error **using the multiplier sopt chose**. Here we can ask a related question using only the raw hit. Is there *any* small denominator giving an unusually accurate rotation?

For each real ideal quadratic rotation r, compute the minimum of
`d × distance(d r, nearest integer)` over denominators 1 through 1,000.
Use the smaller result across roots. This is the error of a rational approximation weighted by the square of its denominator. A low score means a small multiplier can bring the rotation unusually close to integral. Continued fractions give the minimum cheaply. The denominator limit is an exploratory choice, independent of sopt's candidate list.

With g = P x − m, use the [exact translation discriminant and rotation identity](../../STANDALONE_PLAN.md#quality-proxies-what-predicts-a-good-final-polynomial-2026-11-24). If no real translation and rotation cancel c3 and c2 together, try r = c2/m, which cancels c2 at translation zero. Four winners used this fallback (C164, C182, C210 and C214). The script computes the discriminant with integers, takes the square root with 64 fractional bits and checks a subset against all 1,000 denominators with 128 fractional bits.

| Score at most | Sampled raw hits, six jobs | Families selected for depth, 22 jobs | Model winners, 22 jobs |
| --- | ---: | ---: | ---: |
| 0.001 | 3,667 / 300,000 (1.22%) | 292 / 352 (83.0%) | 20 / 22 |
| 0.005 | 17,560 / 300,000 (5.85%) | 333 / 352 (94.6%) | 22 / 22 |

The six samples draw 50,000 unique inputs each, uniformly without replacement within job (Python random seed 9). The 0.001 fraction ranges from 1.11% to 1.46%. For C208, C214 and C217 it covers all 48 depth families. The same threshold misses the C148 and C158 winners. Even 0.005 misses 19 depth families. These thresholds were explored on saved results. The pipeline only explored a small subset of the hits downstream, so this cannot measure missed winners outside the original funnel.

**Use to prioritize a first pass.** Test a live preview that size-optimizes flagged hits first and keeps a random control sample of the rest. Finish the ordinary search in the background during evaluation. Compare time to the best available family against the full run on new inputs, including the cost of computing the score. Stage 1 has already paid for the collision before this feature exists. A stage 1 saving needs a decision to stop or change the remaining work.

## Can this guide stage 1 allocation?

On the [complete AS4788 pool](by_ad.tsv), 25,821 of 2,199,358 unique hits (1.174%) pass 0.001. They include 583 of the e0 top 1,000, 219 of the 300 parents and all 16 depth families. But across the nine leading coefficients the fraction only ranges from 1.13% to 1.21%. The winning 6,126,120 coefficient is at 1.16%. It gave 4.17 top-1,000 hits per recorded hour compared with 2.50 to 3.48 for the other three coefficients on the same 5070. On the 5080, 720,720 and 1,441,440 led at 6.29 and 6.01. These comparisons reflect one input and different runs. A high fraction passing the rotation threshold gives little guidance here on which coefficient to start.

For stopping tests, AS2664's winner came from 55,440, the second coefficient, and AS276's from 277,200, the last of nine. Replay both. Use whole-coefficient boundaries or recorded discovery order, since exported hits within each coefficient are sorted. A prefix needs its own rankings and optimization budget. Finding the eventual winner's raw hit by that point does not establish that a partial run would select it.

## After sopt

On the 14 inputs outside the November proxy study, ranking the existing 300 parents by
`exp_E + 0.1 log2 |c5_opt / c5_raw|` improves median within-job Spearman correlation with family breadth quality from 0.381 to 0.686. The first 50 contain 172 of 224 depth families, up from 153. Both rankings put 13 of 14 winners in the first 50. AS2664 (C178) won from e0 rank 191, seed 198, adjusted rank 154 and breadth rank 6.

This test reorders only the existing seeds. The earlier [full 300-parent replacement trials](../20261126_lambda_replays/README.md) changed neither winner. Keep the full breadth budget while evaluating early previews.

## Reproduce

From the project root with the saved run directories present, run the following commands. The scripts use only the Python standard library and earlier measurement readers.

```sh
d=measurements/20261212_rotation_proxy
nice -n 19 python3 -B "$d/audit.py" --sample
nice -n 19 python3 -B "$d/by_ad.py"
```

[Per-job results](audit.tsv) use suffixes `_1` and `_5` for counts at 0.001 and 0.005. A dash indicates an unsampled job. Omit `--sample` to read only the saved funnel outputs. Original and adjusted keys use the saved effort-50 exp_E with seed order breaking ties. Breadth scores take the best result per parent including content variants. The script joins seeds to effort-50 outputs by all coefficients and uses the corresponding raw inputs in e0 rank order. [Coefficient counts](by_ad.tsv) use the complete deduplicated C217 input and recorded stage 1 wall times. Each card ran different coefficients.

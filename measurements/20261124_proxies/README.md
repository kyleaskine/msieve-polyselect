# What predicts a good final polynomial, stage by stage (2026-11-24)

**Question** (the user): what are the good and bad proxies for final quality? Does
anything before sopt (the stage-1 norm, a_d) say whether a hit will make a good final
polynomial? Is exp_E (plus a λ adjustment) the right key after sopt? Follow-up: if the
stage-1 norm is useless, should stage 1 eliminate fewer polynomials, or none?

**Conditions.** Read only, CPU, nice 19. Nothing ran on the GPU, and no stage was rerun.
- **Raw hits with every hit's e0 rank:**
  - `runs/as3366_c208` (1,330,524 hits) and `runs/c214` (2,074,991): ρ and AUC on a
    uniform 1 in 4, against the corpus's own e0 ranks.
    - The e0 best 1,000 and the winners are used only for the "kept" and winner columns.
    - The first version scored the sample with the best 1,000 added in. That shifted the
      AUC's 1% to the corpus's best 0.75–0.84%, which the review by GPT Astra caught.
      Corrected 2026-11-24; the figures moved by 0.04 at most.
  - msieve-s's sopt fixtures `stage23_bench/data/c146` and `c161`, which keep the e0 ranks
    among each corpus (371,526 and 813,989 hits).
    - Their 10,000 random hits are uniform over the hits outside the top set. Adding the
      top set at the same rate makes the sample uniform over the corpus: 118 and 92 hits
      in its best 1%, so these AUCs are good to about ±0.03.
    - Each fixture also keeps its winner's raw hit.
- **Seeds:** the effort-50 seeds of nine finished funnels (`seeds.json`), with each
  family's best breadth window (`scores/breadth.json`), each seed's raw hit
  (`pipeline/top_input.ms`) and each job's winner (`results/best.poly`, matched by Y1).
  - The jobs are the backups C156–C210, the C208's union and last2 runs, and the C214.
- **Script:** `proxies.py`; outputs `raw.txt`, `fixtures.txt`, `seeds.txt`.

**Terms.**
- **ν** = c3 + c2·Y1/|Y0| is the c3 left after the real x²·g rotation that zeroes c2. To
  first order it is stage 1's per-collision `coeff`.
  - Opposite sign: ν·c5 < 0. sopt can then cancel ν with a translation; same-sign hits
    can't (`../20261123_sopt_lambda/`).
  - The exact test is the discriminant of (10c5 + 2t·c4)·k² + (4c4 + 2t·c3)·k + ν, with
    t = Y1/|Y0| (`../20261124_sopt_roots/`). At large sizes its sign is −sign(ν·c5). On
    small jobs it can differ: on the C148, 7 of the e0 best 1,000's 263 same-sign hits
    have a real solution.
- **ρ** is Spearman's rank correlation with the next stage's order.
- **AUC** is the chance that a hit in the e0 best 1% outranks one outside it; 0.5 is no
  information.
- **Lookup** is the mean e0 percentile by sign × tile of |ν| × tile of P/|ν|. Ten tiles on
  the big jobs and five on the fixtures, cross-fitted over two halves of the hits.

## Stage 1 rejects nothing

Every collision passes the per-collision check and pol_expand's |c3| ≤ norm filter:
- On the C208 above 2^32, 9 coefficients and over a million hits: every collision was
  admitted and valid. 0 failed Kleinjung's check, 0 were over the norm, 0 expansions
  failed (`runs/as3366_c208_q2/logs/stage1.log`).
- The same holds on a small job (`runs/as33733380`, a_d 420–1260).

**Why nothing fails.**
- The collision window bounds the offset by the smaller p², so |ν| ≲ m0/max(p1, p2)².
- The widened p range sets p_max = 64·√(0.5·m0/coeff_max). That is the bound that binds
  in the size formula on the C166 and C208, the two jobs checked.
- So |ν| ≲ m0/max(p1, p2)². At p_max that is coeff_max/2048, a characteristic scale, so a
  check at coeff_max can't bind.
- **What the norm B does instead is set the geometry,** and through it the quality per hit:
  - p_max ∝ (m0/B)^(2/3);
  - the |ν| scale coeff_max/2048 ∝ B^(4/3);
  - the formula's q bound, 2·B^(10/3)/m0^(7/3). Where the 2^32 − 1 clamp binds, the
    searched q stops there.

## Raw hit to e0 (`raw.txt`, `fixtures.txt`)

| feature (before sopt) | C146 ρ | C161 ρ | C208 ρ | C214 ρ | AUC, e0 best 1% |
|---|---:|---:|---:|---:|---|
| a_d | 0.03 | 0.05 | 0.01 | 0.01 | 0.52–0.58 |
| raw sup norm at its best skew | 0.07 | 0.07 | 0.04 | 0.04 | 0.50–0.57 |
| raw \|c3\| (pol_expand's) | 0.02 | 0.04 | 0.20 | 0.20 | 0.51–0.65 |
| \|ν\| | 0.25 | 0.20 | 0.20 | 0.20 | 0.61–0.65 |
| P/\|ν\| | 0.20 | 0.15 | 0.17 | 0.17 | 0.58–0.63 |
| opposite sign | **0.67** | **0.70** | **0.78** | **0.79** | 0.65–0.70 |
| lookup (sign, \|ν\|, P/\|ν\|) | 0.68 | 0.70 | 0.78 | 0.78 | **0.70–0.75** |

- **No signal:** the raw polynomial's size, its |c3| on small jobs, and a_d per hit.
  - msieve-s's audit found the same on the C146 and C161: raw L2 lognorm against e0 has
    ρ 0.07 (`POLYSELECT_RANKING_IMPROVEMENT_PLAN.md`, "Check against saved raw...").
  - On small jobs, raw |c3| is mostly the CRT residue (up to Y1/2, and Y1 ≫ |ν| there).
    ν removes it. On big jobs Y1 ≪ |ν|, so raw |c3| ≈ |ν|.
- **The sign is the strongest pre-sopt number.**
  - Opposite-sign hits are half of all hits, but 74–83% of the e0 best 1,000 (C146 73.8%,
    C161 77.8%, C208 81.9%, C214 83.0%). With ν's sign, the backups' best 1,000 are 76–84%
    opposite (`../20261124_q_quality/small_jobs.txt`). On the C214 sample the medians are
    63.45 against 65.79 (`../20261123_sopt_lambda/`).
  - |ν| adds less. P/|ν| is sopt's search artifact (`../20261124_q_quality/`).
- **It still doesn't make a filter.**
  - A sign filter, or a lookup filter keeping the predicted-best half, loses 15–26% of
    the e0 best 1,000.
  - Three of the eleven winners came from same-sign hits: the C146 (best 1.2% by |ν|),
    the C210 and the C214.
  - The C214 winner sits at the lookup's 79th percentile, so keeping the predicted-best
    half would have discarded it.
  - The two opposite-sign winners in these samples were at the C208's 10th and the
    C161's 13th percentile.
  - Same-sign hits are good only when |ν| is very small (`../20261123_sopt_lambda/`), and
    the lookup's tiles are too coarse for that.

## Seed to breadth window (`seeds.txt`)

Over each job's 300 effort-50 seeds: ρ against the family's best breadth window, and in
brackets the rank of the winner's seed under that key.

| job | exp_E | lognorm | lognorm + alpha | exp_E + 0.05 log2 λ | + 0.1 log2 λ | + 0.2 log2 λ |
|---|---|---|---|---|---|---|
| C156 | 0.39 (1) | −0.03 (17) | −0.05 (49) | 0.61 (1) | 0.69 (1) | 0.74 (1) |
| C166 | 0.22 (4) | −0.11 (4) | −0.10 (25) | 0.53 (5) | 0.65 (5) | 0.72 (7) |
| C170 | 0.38 (155) | −0.06 (22) | −0.04 (49) | 0.63 (103) | 0.72 (79) | 0.78 (52) |
| C188 | 0.36 (5) | 0.08 (74) | 0.02 (37) | 0.55 (5) | 0.63 (5) | 0.67 (7) |
| C207 | 0.44 (2) | 0.29 (3) | 0.21 (92) | 0.54 (2) | 0.56 (2) | 0.56 (2) |
| C208 union | 0.41 (21) | 0.19 (2) | 0.22 (84) | 0.52 (18) | 0.55 (19) | 0.54 (17) |
| C208 last2 (75 seeds) | 0.26 (3) | 0.01 (9) | 0.10 (4) | 0.54 (3) | 0.69 (2) | 0.76 (3) |
| C210 | 0.46 (6) | 0.31 (8) | 0.22 (14) | 0.58 (8) | 0.61 (7) | 0.60 (13) |
| C214 | 0.46 (4) | 0.22 (8) | 0.14 (6) | 0.60 (3) | 0.63 (2) | 0.62 (1) |

- **exp_E beats the norm.**
  - What exp_E is: lognorm at the combined skew, plus the projective alpha, plus the
    affine alpha expected from the rotation space that keeps the lognorm within a margin
    (`src/score/stats.cpp`).
  - lognorm alone, after CADO's sopt, has ρ −0.11 to 0.31. Adding the seed's current alpha
    makes it worse, since ropt replaces that alpha. The expected-rotation term is what
    makes exp_E work.
- **Adding λ helps every job:** ρ 0.52–0.78 against 0.22–0.46.
  - The winner's rank moves 155 → 52–103 on the C170, 4 → 1–3 on the C214 and 21 → 17–19
    on the C208 union. It moves 4 → 5–7 on the C166 and 6 → 7–13 on the C210.
  - The weight comes from the same jobs (`../20261123_sopt_lambda/`: 0.06–0.22 nats a
    doubling), so these figures are in-sample, for one parameter.
- **The raw sign turns over:** ρ −0.18 to −0.32. Among the seeds, same-sign ones do
  better than their exp_E says, mostly through their smaller λ.
- **Caveat:** these are window scores. The one test sieve that bears on λ, the C208 pair,
  went the other way: λ 40 sieved 1.2% cheaper than λ 4, a skew effect
  (`../20261120_as3366_testsieve/`).

## What it means

- **Stage 1 already keeps every hit it finds,** so it can't eliminate fewer.
  - The norm decides where stage 1 looks, not what it keeps. It sets the |ν| scale through
    p, and the q range on small jobs. That is the real stage-1 question: a sweep of the
    norm (or of the p range) at a fixed a_d, measured in good hits per GPU hour.
  - Larger p gives smaller |ν|, better per hit. The opposite-sign |ν| quintiles span 4×
    in best-10k share. But each special-q root costs more, roughly in proportion to the
    number of p.
  - Run that sweep after sopt stops depending on Y1, or its q effect confounds the result.
- **Don't filter before sopt.**
  - The best pre-sopt numbers (sign, |ν|) carry real signal, but they would cost 15–26% of
    the e0 best 1,000 and some winners.
  - What a filter would save depends on job size. e0 sopt is under 1% of stage 1's time
    on the C208, but 35% on the C148 (218 s against 626 s, `runs/as33733380`). The
    first version said 1/50 for all jobs; the review corrected it.
  - On small jobs the saving is real, but so is the risk: the C146 winner was a
    same-sign hit at the lookup's 54th percentile.
  - The numbers could order work, such as which hits a streaming run sopts first.
- **The elimination that matters is the e0 funnel.**
  - The e0 best 1,000 go to effort-50 sopt; its best 300 become seeds; the 16 best
    families by breadth get depth.
  - Winners' e0 ranks in their own inputs: 3, 4, 145, 5, 2, 16, 2, 6, 3 (C156, C166,
    C170, C188, C207, C208 union, C208 last2, C210, C214). The C208 union's is 7 in the
    below-2^32 corpus alone.
  - Every winner survived these cuts by construction, so the ranks can't show how much
    margin the widths have.
  - The closest call is depth's: on the C170, the breadth-rank-15 family ended 0.012%
    behind the winner after depth (`../20261115_funnel/`). A trial deepening families
    17–32 would test that cut.
- **Next tests, cheapest first:**
  - the exact root recovery of `../20261124_sopt_roots/`;
  - an exp_E + λ seed key, frozen at e50 + 0.1·log2 |λ|:
    - On the C214 it admits 82 new parents of 300, whose breadth scores are the missing
      evidence.
    - The test: run their breadth, reuse the common families' scores, give both
      selections the same depth budget, and test-sieve the finalists. Then validate the
      weight on another N.
  - the Y1-free sopt candidates of `../20261124_q_quality/`, only where P/|ν| is small.
- **The final judge stays the test sieve.**
  - The pipeline's window had the right sign on the C208 pair and understated it: +0.47%
    predicted, +3.5% over its band and +1.0% at the user's target band.
  - MurphyE under the job's bounds (−3.6%) and skewopt (−6.4%) had the wrong sign
    (`../20261120_as3366_testsieve/`).

# When does sopt multiply the leading coefficient? (2026-11-23)

**Question** (the user): is there a rhyme or reason to when size optimization grows a_d,
or is it luck, like a good stage 1 hit, a good post-sopt lognorm or alpha, and a good
conversion to a final polynomial? Sometimes the final polynomial keeps the raw a_d, and
sometimes it is much bigger.

**Conditions.** CPU only and nice 19. Nothing ran on the GPU.
- `run.sh` rebuilds everything: two CPU sopt runs at effort 0 (`polyselect sopt -cpu`,
  4 threads, 110 s in all), then the analyses, from the run directories in `runs/`.
- Inputs: each job's resopt pair file (`pipeline/top_input.ms`, the e0 best 1,000, and
  `pipeline/resopt_output.txt`, their effort-50 sopt), its seeds, its breadth scores and
  its winner.
- The jobs: C156, C166, C170, C188, C207 and C210 (`runs/backups`), AS3366's C208
  (`as3366_c208`, `_union`, `_last2`) and the C214 (`c214`).
- One unselected sample: every 100th C214 hit (20,750), at effort 0.

**Terms.** λ = Res(f_opt, g_opt)/N = c5_opt / c5_raw. Translation and ropt's linear
rotations don't change c5, so the final c5 is λ × the raw a_d.

## How sopt picks λ (`src/sopt/sopt_exact.cpp`, CADO's `size_optimization`)

1. **The ideal rotation.** `find_translations_deg5` solves for a real rotation q2 (a
   multiple of x²·g) that, with a translation k, would make both c3 and c2 vanish.
   These are the roots of a resultant that is quadratic in q2.
   - It takes up to 16 best rational approximations num/den of each root, with den ≤ 100.
   - For each, it finds the k that zeroes c3.
   - Effort above 0 adds small Farey fractions as further q2 values.
2. **The multiplier.** At each such k, LLL reduces the lattice spanned by f(x+k) and
   x^i·g(x+k), i = 0..3. It works at skew (|Y0|/a_d)^(1/5), and keeps the shortest
   vector of degree 5. That vector is λ·f + h·g, so λ is chosen here.
3. **The descent.** A local descent then translates and rotates with λ fixed. The best
   lognorm plus expected rotation gain over all k wins.

A rotation by num/den times x²·g isn't integral; den·f + num·x²·g is. So λ is the
denominator that realizes a fractional rotation.

## Results

**λ is the denominator of a fraction that approximates the ideal rotation** (`lam3.py`,
output in `lam3.txt`). ||x|| is the distance to the nearest integer.

| C214 | median ‖λ·q2‖ | the same for a random λ′ of the same size | median λ·‖λ·q2‖ |
|---|---:|---:|---:|
| e0 best 1,000 (effort 50) | 1.9e-6 | 0.25 | 0.0004 |
| unselected sample (effort 0) | 4.2e-4 | 0.20 | 36 |

For the good hits, q2 lies extremely close to num/λ, far closer than a typical
continued-fraction convergent (λ·‖λ·q2‖ ≈ 1).

**Whether a real ideal rotation exists depends on the raw signs of c3 and c5**
(`lam5.py`, `lam6.py`; outputs `lam5.txt`, `lam6.txt`).
- **Why the sign matters.** A translation adds about 10·c5·k² to c3, so it can zero c3
  only when c3 and c5 have opposite signs.
- **At the C214's sizes** the leading terms of the resultant's discriminant cancel. What
  is left is about −1000·c5³·c3³·Y0², so a real q2 exists exactly when c3·c5 < 0. That
  held for 98.5% of the sample, half of all hits (50.4%).
- **In the sample:**
  - The opposite-sign hits have median e0 exp_E 63.45; the same-sign hits 65.79.
  - The best 1% of all hits are 84% opposite-sign.
  - Same-sign hits get worse as |c3| grows (65.20 to 66.20 by quartile); opposite-sign
    hits barely do (63.20 to 63.69).
- **By size:** the share of opposite signs in the e0 best 1,000 is 80–83% on the C207,
  C208, C210 and C214, but 49–58% on the C156, C170 and C188. There, the sign predicts a
  real q2 only 57–65% of the time.
- **Added 2026-11-24.** The raw c3 is the wrong quantity on small jobs. Its sign is
  mostly that of the CRT residue, which is up to Y1/2, and there Y1 ≫ |ν|.
  - ν = c3 + c2·Y1/|Y0| removes it. By ν's sign, the e0 best 1,000 are 74–84% opposite on
    every job (`../20261124_q_quality/small_jobs.txt`, `../20261124_proxies/`).
  - **The exact test** (from a review by GPT Astra, checked in
    `../20261124_sopt_roots/`) is the discriminant of
    (10c5 + 2t·c4)·k² + (4c4 + 2t·c3)·k + ν, with t = Y1/|Y0|. Its sign matches the exactly
    computed resultant's on all 20,750 hits of the sample.
  - sopt's double-precision resultant gets it wrong on 298 of them: 141 real roots missed
    and 157 spurious. Supplying the missed roots gains 0.41 nats on average on those 141.

**So there are two kinds of good hit on the large jobs** (`lam_sign.py`, output in
`lam_sign.txt`; C207, C208, C210 and C214, e0 best 1,000):

| raw c3·c5 | share | median λ | λ = 1 |
|---|---:|---:|---:|
| opposite signs: sopt translates c3 away and realizes q2 as num/λ | 80–83% | 183–347 | 1.2–2.9% |
| same signs: no real q2; good only when the raw c3 is already small | 17–20% | 15–25 | 5.4–8.2% |

**The size of λ is set by the hit, not by the search** (`lam.py`, `lam2.py`; outputs
`lam.txt`, `lam2.txt`).
- **Typical hits need a huge λ.** In the unselected sample the median λ is 21,352 (90th
  percentile 219,307), which puts c5 near 1e10–1e11. λ = 1 for 8.0%, mostly among the
  worst hits: 12–23% of the bottom four e0 deciles against 1% of the top five.
- **Good hits need a small one.** The e0 best 1,000 have median λ 68 (C188), 145
  (C208), 161 (C210) and 267 (C214). λ = 1 for only 2.5–4.3%.
- **On hits with a real q2** (`lam4.py`), the e0 deciles order by λ and by how good the
  approximation is. From the best decile to the worst, the median λ runs 13,767 to
  154,727, and λ·‖λ·q2‖ runs 0.66 to 69.
- **Effort doesn't change λ.** Effort 0 and effort 50 gave the same λ on 996 of the
  C214's best 1,000.
- **The raw a_d doesn't predict λ.** In the sample, the median λ is flat over 360360 × 1..13
  (18,585–23,354).
- **λ is no smoother than chance.** Of the best 1,000's λ > 1, 393 are 13-smooth,
  against 373 for random integers of the same sizes.

**After ropt, a small λ does better than exp_E predicts** (`lam_ropt.py`, `lam_win.py`;
outputs `lam_ropt.txt`, `lam_win.txt`).
- **Every job.** Over each job's 300 seeds, given their effort-50 exp_E, each doubling of
  λ costs 0.8–2.9% of the best breadth window score (se 0.15–0.21%).
- **Between the kinds.** Same-sign seeds score 3.6–5.6% above opposite-sign ones of equal
  exp_E (se 1.4–1.6%). Much of that is their smaller λ: with log2 λ in the fit, the sign
  term falls to 1.0–4.5%.
- **Every winner has a small λ:** 1, 10, 3, 6, 2, 24, 4, 40 and 1 (C156 to C214, the
  C208 twice). Each sits at the 1st–27th percentile of its job's best 1,000 (median the
  6th), and at the 2nd–33rd of its 300 seeds.
  - The C210's and C214's winners are same-sign hits; same-sign hits are about 18% of
    those jobs' best 1,000.
- **Why is untested.** One guess: the alpha that λ's small factors bring is already in
  exp_E, so ropt has less left to add. Another: a small c5 means a larger skew, and so
  more rotation room.
- **These are model scores.** The one test sieve that bears on it went the other way: on
  the C208, last2 (λ = 40) sieved 1.2% cheaper than union (λ = 4), a skew effect
  (`../20261120_as3366_testsieve/`).

## What it means

- **Whether c5 grows, and by how much, is the same draw as the hit's quality.** The raw
  hit decides it deterministically.
  - With opposite signs, sopt can translate c3 away. It then needs the denominator of
    the fraction nearest the hit's ideal rotation, and good hits are those where a small
    denominator approximates it unusually well.
  - With same signs it can't, and λ stays small. Those hits are good only when stage 1's
    c3 is already small.
  - Neither effort nor the raw a_d changes this.
- **Nothing here is a lever for stage 1.** The sign and q2 come out of each collision.
- **A possible lever for the funnel.** Seeds are picked by effort-50 exp_E, and given
  that, small-λ seeds do 1–3% better per halving of λ after breadth.
  - A seed key of exp_E plus about 0.06–0.22 nats per doubling of λ would test that.
    That is the window residual divided by the fit's slope, 0.125–0.144 per nat.
  - It would need breadth runs on the existing imports (GPU), and a test sieve to judge.

## Skew against c5 and the norm (the user's follow-up, same day)

The user asked whether there is a tension between "a large λ is bad" and choosing a small
a_d, and whether it's real that the very best polynomials have a much smaller skew than
their c5 predicts.

**The model.** For balanced coefficients, |c_i|·s^(i−5/2) ≈ K for every i. Then
s = (K/c5)^(2/5), and K ≈ √|c0·c5|. So skew falls as c5^−0.4 at a fixed norm, and rises
as K^0.4 at a fixed c5.

**Fits** (`skewmodel.py`, output in `skewmodel.txt`):
- **After ropt** (about 10,000 breadth rows a job, lognorm from the row label):
  log s = −0.38 to −0.44 · log c5 + 0.47 to 0.54 · lognorm on all five jobs, residual sd
  0.31–0.42 (×1.4–1.5). With c5 alone the slope is −0.34 to −0.40 (residual ×1.6–1.8).
- **After sopt** (effort 50, before ropt) the profile is less balanced: −0.22 to −0.28 on
  log c5, and +0.91 to +1.07 per nat.

**At a given c5, a lower skew means a lower norm.**
- Lower skew comes at about ×0.6 per nat of lognorm.
- **An example from the C214** (`skew2.py`, output in `skew2.txt`). Two families with
  c5 1.25e8 and 1.12e8 and the same breadth score (1.693e9, 1.694e9):
  - skews 1.18e8 and 3.52e8, lognorms 65.18 and 66.96;
  - the model predicts ×0.43 for 1.8 nats, and the skews give ×0.34;
  - the higher-norm one makes up the window with alpha.
- **The top five families on each job:** their best rows' skews run ×0.50–1.42 of the
  c5-only line.
  - The lowest, ×0.50–0.56, are low-norm polynomials (lognorm 63.7–65.2, 1.8–2.4 nats
    under the job's median).
  - The window also counts alpha, so its best aren't always the lowest-norm. The C214
    winner (lognorm 66.24) is ×0.91 of the line.
- Over all breadth rows, the best 1% by window sit ×0.78–0.95 of the c5-only line,
  against ×1.00–1.09 for the middle half.
- Against the line with lognorm, the top rows sit ×0.92–2.88 above it. Given its norm, the
  window picks a higher skew for them than the L2 balance point. (The row's skew is the
  window's best on its grid; the label's lognorm is ropt's.)

**Is the λ effect a size or skew effect?** No (`skew2.py`). Over the seeds, given
effort-50 exp_E, with λ, raw a_d and sopt skew in one fit, per doubling:

| | per doubling | se |
|---|---|---|
| λ | −1.2% to −2.2% | 0.16–0.24 |
| raw a_d | −0.7% to +1.3% | 0.33–0.74 |
| sopt skew | −0.4% to −2.0% | 0.29–0.35 |

- Raw a_d scales c5 just as λ does, yet has no consistent effect across jobs. The C210
  alone gives +1.27% a doubling (se 0.33), and the others −0.7% to +0.6%, each within
  2 se (`skew2.txt`; the C210 point is from the review by GPT Astra).
- So the window doesn't penalize a larger c5 as such. The λ effect is specific to needing
  a large multiplier; its cause is still untested.
- Higher skew at equal exp_E costs a little, the direction of the lattice-skew effect.

**What it means:**
- **There is no tension.** A small raw a_d gives better hit odds in stage 1; e0 sees that
  and nothing more happens after ropt. A large λ marks a hit whose ideal rotation needed
  a large denominator; that is not a choice.
- **c5 itself only sets the shape.** At an equal norm, a larger c5 means a smaller skew,
  which the lattice siever prefers at low q: the C208 test sieve's λ = 40 polynomial,
  skew 2.29e8 against 5.52e8.
- **A low-skew, low-norm finalist** is the natural test-sieve partner for a high-skew
  window winner. On the C214, the lognorm-65.18 family (skew 1.2e8, realizable over the
  whole band) is 3.2% behind the winner (skew 8.6e8 at breadth) in the window. On the
  C208 pair the window was 2–4 points low on the low-skew polynomial.

**Disk.** `run.sh`'s work files in `build/sopt_lambda` (35 MB: the 1-in-100 C214 sample,
and its effort-0 sopt and the best 1,000's) were deleted. `sh run.sh` rebuilds them in
about two minutes of CPU.

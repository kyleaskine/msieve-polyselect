# Why hits from a larger special-q score better, and where that stops (2026-11-24)

**Question** (the user): is "a higher special-q is better on average" bounded, and what
causes it structurally? The effect it refers to: on the C208, the share of the e0 best
10,000 per hit rises from 0.91 at q ≈ 1e8 to 1.04 at 1e9.5..2^32, and is 1.02–1.06 above
2^32 on all 9 coefficients (`../20261115_as3366/`). The C170 is flat across q.

**Answer.** Mostly, the polynomials aren't better. sopt searches hits with a small Y1
less. Its candidate translations spread with Y1, and the spread stops helping once Y1 is
about the size of the c3 that the translation has to cancel.
- Small jobs are past that point at every q, which is why the C170 is flat. On the C208
  the band above 2^32 is near it.
- A sopt whose candidates don't depend on Y1 removes most of the q effect: the matched
  low/high-q gap in mean e0 falls from 0.216 to 0.026 nats.
- A smaller tail edge remains (1.00% against 1.27% past the old best-10,000 threshold,
  about 1.5 sd), so it doesn't show that Y1 never matters.

**Conditions.** CPU only, at nice 19. The GPU was busy with the user's work and wasn't
used.
- **Hit data:** each job's hits and its import's e0 ranking.
  - `runs/as3366_c208`: the C208, 1,330,524 hits, msieve-s below 2^32.
  - `runs/c214`: 2,074,991 hits.
  - `runs/as3366_q2_u360360`: the C208's 360360 above 2^32.
  - For the backups (C156–C210) only the e0 best 1,000 are kept (`pipeline/top_input.ms`).
- **The sopt test** uses a patched copy of the exact sopt path (`spread/sopt_spread.patch`)
  linked against `build/libps_host.a`, from `spread/run.sh`.
  - Left unset, the patch is `src/sopt/sopt_exact.cpp`: on 200 C208 hits its printed exp_E
    equals the production CPU port's on all 200.

**Terms.**
- **q** is the special-q, the 200,000-smooth part of Y1, for hits whose p1 and p2 are both
  large primes: 88% on the C208, 86% on the C214 (`../20261115_as3366/sq_work.py`'s rule).
- **P** = Y1 = p1·p2·q.
- **ν** = c3 + c2·Y1/|Y0| is the c3 left after the real rotation by x²·g that zeroes c2.
  - sopt cancels it with a translation k* ≈ √(−ν/(10·c5)) when ν·c5 < 0 ("opposite signs",
    `../20261123_sopt_lambda/`).
  - Same-sign hits have no such translation.
- **best10k/hit** is a set's share of the job's e0 best 10,000 over its share of the
  hits; 1 is the job's average.

## The raw hits are the same at every q

`qshape.py`, with output in `qshape_c208.txt` and `qshape_c214.txt`.

| C208, q from | 1e7.5 | 1e8.0 | 1e8.5 | 1e9.0 | 1e9.5 (to 2^32) |
|---|---:|---:|---:|---:|---:|
| median log10 \|ν\| | 24.74 | 24.74 | 24.74 | 24.74 | 24.74 |
| opposite signs | 0.498 | 0.498 | 0.502 | 0.500 | 0.500 |
| median P/\|ν\| | 0.0068 | 0.021 | 0.069 | 0.22 | 0.41 |
| best10k/hit, all | 0.92 | 0.91 | 0.95 | 1.02 | 1.04 |
| best10k/hit, opposite signs | 1.54 | 1.52 | 1.56 | 1.70 | 1.76 |
| best10k/hit, same signs | 0.30 | 0.31 | 0.34 | 0.34 | 0.32 |

- **What stays the same:** the |ν| distribution, the sign split and the a_d mix (29% of
  hits on 360360–1081080 in every band).
  - The fractions c2/|Y0| and c1/|Y0| are uniform (mean distance to an integer
    0.249–0.251).
  - Hits per special-q root are 1.00 (`sq_work`).
  - Only P changes, so P/|ν| grows with q.
- **Where the gain is:** all of it is in the opposite-sign hits. Same-sign hits are flat.
- **Within each quintile of |ν|,** the opposite-sign hits' share rises with P/|ν|. For
  example, the middle quintile goes from 1.12 below 0.01 to 1.64 at 0.3–1.
- **The C214 is the same:**
  - opposite signs 1.52 (1e7.5) to 1.76 (1e9.5);
  - same signs flat;
  - median P/|ν| from 0.004 to 0.24.

## Why P can only matter through sopt's search

- **To first order, the polynomial doesn't depend on Y1.** Write f = c5·x⁵ + c4·x⁴ +
  ν·x³ + (a real rotation)·g. Every polynomial sopt can reach is λ·f(x+k) + (j2·x² + j1·x +
  j0)·g(x+k).
  - Y1 enters its real-valued coefficients only in terms of relative size Y1·s/|Y0|. On
    the winners that is 3e-9 on the C214 and at most 3e-4, on the C156.
  - Y1 is still in the integer rotation lattice and in the rational polynomial. That this
    argument ignores them is a limit of it, which the review pointed out. The test below
    measures the effect.
- **The exact condition for cancelling c3 and c2 together** (from the same review,
  checked in `../20261124_sopt_roots/`):
  - (10c5 + 2t·c4)·k² + (4c4 + 2t·c3)·k + ν = 0 with t = Y1/|Y0|, after r is eliminated
    from f(x+k) + r·x²·g(x+k).
  - Its discriminant is about −40·c5·ν at large sizes.
- **sopt's candidate translations do depend on Y1.**
  - `find_translations_deg5` takes up to 16 rational approximations r (denominator ≤ 100)
    of each of the two ideal rotations q2. They run from denominator 1, error up to 0.5,
    down to errors near 1e-4.
  - For each r it solves 10·c5·k² + 4·c4·k + (c3 + Y1·r) = 0. Since c3 + Y1·q2 = ν, that
    is k² ≈ k*² − Y1·(r − q2)/(10·c5): each approximation's error is multiplied by Y1.
- **With Y1 ≪ |ν|,** all ~32 candidates fall within about 0.1–0.5% of k*. On the C208
  that is within about 1e6 of k* ≈ 5e8, against an LLL skew (|Y0|/c5)^(1/5) of 7e6–9e6.
  LLL then finds the same multiplier λ at each, and sopt in effect tries one polynomial a
  root.
- **With Y1 ≈ |ν|** they spread over about 10% of k*, several LLL skews. LLL returns
  different λ, and sopt keeps the best.
- **Same-sign hits** have no real q2, and at effort 0 they get only k = 0. With no
  candidates, they show no q effect.

## The test (`spread/`, output in `spread.txt`)

The patched sopt has three switches:
- `PS_SPREAD=F` multiplies each approximation's error by F in that equation. These are
  the candidates a hit with F·Y1 would get; the polynomial pair itself is unchanged.
- `PS_SPREAD_ADD=1` keeps the original candidates as well.
- `PS_MULTI=1` adds, to the original candidates, ones with the error times S·|w|, where
  w is the ideal c3 and S = 0.03, 0.1, 0.3, 1, 3. That is the same relative spreads for
  every hit, whatever its Y1 (the "Y1-free set").

**Samples (C208).** Opposite signs, log10 |ν| 24.64–24.82:
- **low q:** all 6,932 with P/|ν| < 0.02 (median q 9.3e7);
- **high q:** 7,000 of the 38,058 with P/|ν| 0.3–1 (median q 3.4e9), reweighted to the
  low-q sample's strata of a_d and sixth of |ν|.

The e0 thresholds of the job's best 1,000 and 10,000 are 58.74 and 59.66.

| q | candidates | mean e0 | 1st pct | ≤ best 10k | ≤ 60.0 | ≤ 60.3 | median \|λ\| |
|---|---|---:|---:|---:|---:|---:|---:|
| low | as now | 61.579 | 59.760 | 0.81% | 1.90% | 3.64% | 83,906 |
| low | ×100 added | 61.363 | 59.685 | 0.94% | 2.48% | 4.85% | 35,473 |
| low | Y1-free set | 61.251 | 59.669 | 1.00% | 2.64% | 5.57% | 22,658 |
| high | ×0.03 (low q's spread) | 61.557 | 59.641 | 1.03% | 2.22% | 3.99% | 79,852 |
| high | ×0.3 | 61.428 | 59.658 | 1.02% | 2.45% | 4.80% | 50,695 |
| high | as now | 61.363 | 59.615 | 1.15% | 2.55% | 5.19% | 37,218 |
| high | ×100 added | 61.258 | 59.597 | 1.24% | 2.82% | 6.00% | 20,855 |
| high | Y1-free set | 61.225 | 59.586 | 1.27% | 2.86% | 6.07% | 21,916 |

**What it shows.**
- **As now,** high q leads low q by 0.22 nats of mean e0. Its share is ×1.42 at the best
  10,000, ×1.34 at e0 ≤ 60.0 and ×1.43 at ≤ 60.3, which is the q effect.
- **The two directions meet.**
  - Shrinking the high-q hits' spread to low q's (×0.03) gives 61.557 and median λ 79.9k,
    against low q's own 61.579 and 83.9k.
  - Widening low q's to high q's level (×100 added) gives 61.363, high q's own mean.
  - At equal spread, low and high q match to 0.02 nats in the mean. A smaller high-q edge
    stays in the tail: ×1.03–1.17 at ≤ 60.0 and ≤ 60.3, and ×1.22–1.27 at the best 10,000.
    The last is on 56–80 hits a side, about 1.3 sd.
- **With the Y1-free set, the two converge:**
  - mean 61.251 against 61.225;
  - median λ 22.7k against 21.9k;
  - ×1.08–1.09 at ≤ 60.0 and ≤ 60.3, and ×1.27 at the best 10,000 (69 against 89 hits,
    about 1.5 sd).
- **The Y1-free set helps opposite-sign hits at every q:**
  - low q: 0.33 nats in the mean, and +23% at the best 10,000, +39% at ≤ 60.0, +53% at
    ≤ 60.3;
  - high q: 0.14 nats, and +10%, +12%, +17%.
- **It saturates.** On unmatched samples of 2,000, replacing the candidates with those of
  F·Y1 gives:

  | P/\|ν\| | ×3 | ×10 | ×30 | ×100 | ×300 |
  |---|---:|---:|---:|---:|---:|
  | below 0.03 | −0.07 | −0.12 | −0.16 | −0.20 | −0.22 |
  | 0.3–1 | −0.03 | −0.04 | −0.04 | −0.04 | |

  Same-sign hits don't change at ×30.

## Where it stops

**The bound is a plateau: it comes once P/|ν| is around 1.** The e0 best 1,000 of each
job (`small_jobs.py`, output in `small_jobs.txt`):

| | C156 | C166 | C170 | C188 | C207 | C208 | C210 | C214 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| median P/\|ν\| | 215 | 81 | 74 | 15 | 0.41 | 0.33 | 0.28 | 0.23 |
| 10th percentile | 23 | 11 | 8.3 | 1.6 | 0.044 | 0.034 | 0.030 | 0.024 |

- **Small jobs are past the plateau at every q,** hence the C170's flat q profile.
  - |ν| is at most about m0/max(p1, p2)². m0 grows as N^(1/5), while q is held at 2^32 and
    p grows slowly. So P/|ν| falls as the job grows.
- **On the C208, the band above 2^32 is near it.** Its opposite-sign hits on 360360 have
  median P/|ν| 0.64, and 34% are at 1 or more. More spread gives the 0.3–1 hits only
  0.03–0.04 nats. Higher q would add a few percent per hit at most.
- **The C217 has a larger |ν| at the same q,** so its q effect would run past 2^33.
- **Nothing in this mechanism turns over.** The fine approximations keep landing near k*.
- **The other limits are far off:**
  - the rational side once Y1·s/|Y0| nears 1 (now 1e-9 to 1e-4);
  - Kleinjung's construction once P nears m0.
- **For small jobs past the size-formula cap** (`../20261124_q_past_cap/`), this predicts
  per-hit quality flat in q. Any gain there would come from staying on smaller a_d.

## What it means

- **Higher q mostly doesn't give better polynomials.** It gives hits that sopt searches
  more thoroughly at effort 0. This is most of the C208 band's 1.02–1.06 edge in the best
  10,000, and of the trend below 2^32.
- **For the C217 plan** (`../20261123_c217_ad/`, "The band in the first pass"):
  - With today's sopt the band keeps its small edge.
  - A Y1-free sopt would leave plan B only what staying on smaller a_d is worth.
  - Counted directly on the C208 union, plan B's lead is about 1%, not the 5–10% of
    `plans.py` ("Checked against the C208 union" there).
- **A Y1-free candidate set in sopt looks worth testing.** It is not a production change
  yet.
  - **Gain on these samples:** 0.14–0.33 nats of mean e0, and +10–53% in the tails.
    Median λ falls 2–4×, the direction `../20261123_sopt_lambda/` found better after ropt
    at equal exp_E.
  - **Cost:** about 12× the CPU time of an opposite-sign hit at effort 0 (6,932 hits:
    250 s on 8 threads with the set). Same-sign hits cost 1/8 as much and are unchanged,
    so about 10× sopt time overall. A smaller set (fewer S) is untested and would cost
    less.
    - **By job size:** e0 sopt is under 1% of stage 1's time on the C208, but 35% on the
      C148 (218 s against 626 s, `runs/as33733380`). Small jobs are already past the
      plateau, so the extra candidates belong only on hits with a small P/|ν|.
  - **Order:** test the exact root recovery of `../20261124_sopt_roots/` first, as its
    own arm. It is nearly free, and it is worth 0.41 nats on the 0.7% of hits where
    sopt's double-precision resultant misses real roots.
  - **How to judge:** compare the candidate sets at equal GPU time, by their finalists
    over the intended sieving band.
  - **What it needs:**
    - the same change in the fixed-width port and its GPU kernels;
    - gate-sopt's objective check over the c146 and C188 sets;
    - then a funnel run and a test sieve on the GPU.
- **e0 is a proxy.** How much of this survives ropt and MurphyE is untested.

**Disk.** The samples and per-hit outputs were in the session's scratch directory, not
in `build/`. `spread/run.sh` rebuilds them in `build/q_spread` (about 30 MB) in about
25 minutes of CPU on 8 threads; delete that directory afterwards.

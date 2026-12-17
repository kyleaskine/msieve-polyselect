# AS3366's C208: stage 2/3 of a partial stage 1, and what "good enough" is (2026-11-15)

**The input.**
- The user's msieve-s stage 1 of AS3366's C208 (log10 N 207.30), run through polylocal
  from 2026-11-07 to 11-12.
- Its corpus is
  `~/code/polyselect-distributed/polylocal-work/f85839f8-94c3-4f06-a9c0-a81c82e670bb/msieve.dat.ms`,
  read only.
- 1,363,534 hits from a_d 360360 × 1..9, against a target of 2,000,000; 66.8 h in four
  sittings, 7.4 h a coefficient.
- Every coefficient searched special-q 1..2^32 − 1. That is the clamp
  (`measurements/20261115_funnel/`). msieve's formula gives 24.1 × 2^32, but msieve-s
  widens p 64 times after it, so that is no real bound. Either way, higher special-q on
  these coefficients needs 64-bit special-q.

**Method.**
- `import.sh` runs `polyselect import`, and `ropt.sh` runs `polyselect ropt` with the
  C207's job parameters (the user, 2026-11-15): `job:33,34,16,80000000`, lattice
  `16,32768`, q 80M–500M at 7 points.
- The run directory is `runs/as3366_c208`. Each step waits for `tests/gpu_free.sh` and
  two quiet minutes.

**What "good enough" is** (`tracker_fit.py`, output in `tracker_fit.txt`).
- The aliquot tracker (`GET /api/polynomial-records`, saved in `tracker_summary.json`)
  keeps the best MurphyE per composite size. It scores on msieve's scale: its bundled
  skewopt, msieve's MurphyE at the best skew.
- One record per size is noisy (the user), so the script fits log10(best E) against
  digits:
  - over 150–216 digits: 59 sizes, −13.5% a digit, residual sd ×1.08;
  - over the nearest ±15 digits.
- Each number is placed at log10 N + 0.5.
- For AS3366's C208 the line gives 1.98e-15 (local) to 2.10e-15 (150–216), with a local
  sd of ×1.10. msieve's own estimate for it was 1.95e-15 to 2.24e-15. The tracker's
  single 208-digit record is 1.568e-15, for another composite.
- The six jobs of `../20261115_backups/` sit −12% to +7% around their local lines
  (`../20261115_backups/tracker_scores.txt`).
- **Refit on the records' own log10 N (2026-11-17).** Placing every record mid-decade is
  wrong. The user points out that most records are world records, which are often on
  numbers starting with 1, so a number's leading digits matter.
  - `tracker_best_prefix.json` holds each size's best from
    `GET /api/polynomial-records?digits=N&limit=1`, with its composite's first 8 digits.
  - Over 150–216 digits: 22 of the 59 bests start with 1, and the mean log10 mantissa is
    0.42 (median 0.35).
  - Near 214 digits they are high: C205 4.26…, C206 3.91…, C208 5.49…, C210 3.36…, but
    C216 1.04….
  - `tracker_fit.py` now also fits log10 E against each record's log10 N (degree 5, 58
    records): −0.0629 a decade, the same slope, residual sd ×1.084. It evaluates the fit
    at the job's own log10 N.

  | job | E (skewopt) | local line, mid-decade | local line, own log10 N |
  |---|---:|---:|---:|
  | C156 | 3.323e-12 | −8.5% | −8.8% (−1.9 sd) |
  | C166 | 9.269e-13 | +6.5% | +7.7% (+1.3 sd) |
  | C170 | 4.829e-13 | −12.4% | −11.1% (−2.0 sd) |
  | C188 | 3.862e-14 | −3.6% | −2.3% (−0.4 sd) |
  | C207 | 2.435e-15 | +2.7% | +8.0% (+1.0 sd) |
  | C210 | 1.378e-15 | −3.2% | +5.0% (+0.6 sd) |
  | AS3366 C208 | 1.804e-15 | −8.9% | −3.5% (−0.5 sd) |
  | C214 (`../20261117_c214/`) | 7.276e-16 | −11.1% | −1.9% (−0.2 sd) |

  - Above 200 digits the records lie on high mantissas, so the old placement put them
    too low in N and the local line too high there.
  - With the records' own N, every job above 200 digits is within 1 sd of its local
    line. Near 214 the line rests on only 8 records, one of them the C216's single
    polynomial.
- **Against every polynomial, not only the bests (2026-11-28).** The user's point: a
  polynomial a couple of sd below the records' line is probably only about half an sd
  below the average one.
  - `tracker_all_polys.json` holds every page of
    `GET /api/polynomial-records?digits=N&limit=100` for 145–216: 221 polynomials, one per
    composite that has one.
  - `tracker_all.py` fits log10 E against each one's own log10 N, over all sizes and
    within ±10 digits of the job, and leaves out this week's own submissions (its JOBS
    list, and any job given on the command line).
  - Over all sizes: 220 of degree 5, 215 after leaving out this week's own submissions;
    −0.0619 a decade (the records' slope), residual sd
    ×1.078. The records' line sits about 9% (1.2 sd) above that mean at C177, and most
    sizes hold only a few polynomials.
  - This week's jobs (`tracker_all.txt`), against the all-sizes mean:

    | job | vs mean | z | percentile | local z (±10 digits) |
    |---|---:|---:|---:|---:|
    | AS3270 C157 | 1.025 | +0.32 | 62% | +0.64 |
    | AS1464 C158 | 0.967 | −0.44 | 33% | −0.57 |
    | AS1512 C173 | 1.082 | +1.05 | 87% | +0.63 |
    | AS3408 C177 | 0.974 | −0.34 | 38% | −1.15 |
    | AS2712 C188 | 0.935 | −0.88 | 19% | −1.34 |
    | C192 (stdkmd) | 1.024 | +0.31 | 62% | +0.53 |
    | C204 | 0.909 | −1.26 | 10% | −0.09 |
    | AS2664 C178 | 1.067 | +0.86 | 81% | +0.54 |
    | AS1464 C180 | 1.034 | +0.45 | 67% | −0.02 |
    | AS2232 C183 | 0.976 | −0.31 | 38% | −1.01 |
    | AS1134 C193 (local 5070) | 0.985 | −0.19 | 43% | −0.07 |
    | AS3270 C189 | 1.009 | +0.12 | 53% | +0.03 |
    | AS3373380 C151 (local 5070) | 0.895 | −1.46 | 8% | −1.31 |
    | AS9336 C167 (local 5070) | 1.070 | +0.89 | 82% | +0.43 |
    | AS1632 C182 (local 5070) | 0.957 | −0.58 | 28% | −1.44 |
    | AS2484 C185 (local 5070) | 1.031 | +0.40 | 64% | +0.20 |
    | AS3432 C194 (rented 4080 SUPER) | 0.988 | −0.16 | 43% | +0.08 |
    | AS1734 C172 (rented 5080) | 1.080 | +1.02 | 86% | +0.59 |
    | AS2982 C196 (rented 5070 Ti) | 0.990 | −0.14 | 44% | +0.22 |
    | AS276 C177 (local 5070, `polyselect N`) | 0.982 | −0.24 | 42% | −1.04 |
    | AS19560 C198 (rented 5080) | 0.961 | −0.52 | 31% | −0.11 |
    | AS564 C205 (laptop 5070 Ti, `polyselect N`) | 0.987 | −0.17 | 43% | +1.10 |
    | AS4788 C217 (pooled 3-run stage 2/3) | 0.809 | −2.81 | 0% | −3.88 |
    | AS966 C205 (rented 5080) | 1.003 | +0.04 | 49% | +1.37 |
    | C167 (laptop 5070 Ti, `polyselect N`) | 1.038 | +0.49 | 68% | −0.07 |
    | C181 (laptop 5070 Ti, `polyselect N`) | 0.972 | −0.38 | 37% | −1.16 |
    | AS18528 C203 (laptop 5070 Ti, `polyselect N`) | 0.890 | −1.54 | 7% | −0.50 |
    | AS933436 C198 (rented 5080, `polyselect N`; for a forum user) | 0.882 | −1.67 | 5% | −1.48 |

  - The first seven have a geometric mean of 0.986 of the line, all twelve (the last
    five added 2026-11-29) 0.998, with AS3373380's C151 thirteen 0.989, with
    AS9336's C167 fourteen 0.995, with AS1632's C182 fifteen 0.992, with AS2484's
    C185 sixteen 0.995, with AS3432's C194 seventeen 0.994, with
    AS1734's C172 eighteen 0.999, with AS2982's C196 nineteen 0.998, with
    AS276's C177 twenty 0.998, with AS19560's C198 twenty-one 0.996, with AS564's C205
    twenty-two 0.995, with AS4788's C217 twenty-three 0.986, with AS966's C205
    twenty-four 0.987 (0.996 without AS4788), and with the laptop's C167, C181 and
    AS18528's C203 (added 2026-12-11) twenty-seven 0.985, 0.992 without AS4788, and with
    AS933436's C198 (added 2026-12-13) twenty-eight 0.981, 0.988 without AS4788: about
    average. AS933436's C198 is the same size as AS19560's (log10 N 197.011 both, both 1.0257…)
    and ran the same scoring settings on a similar input (1.73M polynomials against
    1.86M), yet came out 8% lower on this scale (5% by the runs' own MurphyE); the top
    four Murphy families of its run all sit below AS19560's four, so the number gave
    weaker polynomials, not a search that missed one. AS4788 sits
    past the data: the tracker stores polynomials only to C216, and only six lie within ten
    digits of it, so its 0.81 and z of −2.8 rest on the line drawn to the edge. The C204's −1.26 is the
    all-sizes line's, which only 31 polynomials hold up near 200 digits; the local fit puts
    it at −0.09.

**Results.**
- **Run:** 2026-11-15, the GPU otherwise idle (after the user's msieve job ended),
  nice 19.
  - Import: 956 s. 1,330,524 unique of 1,363,534 raw; 2 polynomials redone on the
    exact path.
  - ropt: 1,642 s.
- **The winner:** depth s0009. Window 1.804737e9 under the C207's parameters, MurphyE
  4.5221e-9 there. On the tracker's scale (skewopt) **1.8044e-15**, at skew
  558095766.80. The polynomial is in `best.poly` here.
  - Against the regression line: −8.9% (local, 0.97 sd below) and −13.9% (150–216
    fit). By the refit on the records' own log10 N (above): **−3.5%** (local, 0.46 sd
    below) and −12.6% (150–216).
  - Against msieve's estimate: −7.5% from its low end.
  - Against the tracker's 208-digit record (another composite): +15.1%.
- **Res(f, g) = 4N.**
  - CADO's sopt at effort 50 (reproduced exactly here) multiplied the raw hit's f by 4
    and reduced it by multiples of g. The raw hit has c5 1441440, Y1
    4021733814246556747529551; the winner has c5 5765760.
  - f and g still share the root −Y0/Y1 mod N.
  - Such multiples are routine. Nearly all finalists of every job have one: 6N on the
    C188 winner, 24N on the C210's. Both match the tracker's records for those
    composites in score, and the C210's in skew too.
- **Where it came from** (`../20261115_funnel/funnel.py`):
  - e0 rank 7, seed rank 9, family breadth rank 4.
  - Lifted 4.6% by depth and murphy; breadth's leader finishes 0.54% below.
  - Depth gained ≥1% on 5 of 16 families, up to 6.6%.
  - The cell caps truncated **every** depth search (0 of 16 at the full budget) and
    90% of breadth searches. This is the job where a wider funnel (the plan's step 2)
    is most likely to pay.
- **Disk:** after the wider funnel (below), `e0.txt` was deleted from
  `runs/as3366_c208/import` (1.5 GB, hard-linked into `runs/as3366_c208_wide`).
  `hits.poly` and `e0_rank.txt` stay, for the analyses. Rerunning ropt in either
  directory needs `polyselect import` again, and stage 2/3 after the run above 2^32
  imports the combined corpus anyway.

## The wider funnel (2026-11-15)

**What ran.** `ropt_wide.sh`: the same import (hard-linked into `runs/as3366_c208_wide`,
with its select_inputs, resopt and seeds steps reused) and job parameters, against the
default funnel:
- breadth's cell cap 4× (`--maxcells 8e11`);
- depth's 4× (`--depth-maxcells 2.4e13`);
- twice the depth families (`--depth-seeds 32`) and the murphy families
  (`--murphy-seeds 8`).

8,296 s wall: breadth 4,061 s, depth 11,765 s, murphy 408 s of search time over two
workers. The default funnel took 2,800 s.

**Result: the same winner.**
- Depth s0009 again, window 1.804737e9, skewopt 1.8044e-15: the same polynomial.
- **Depth at 4× the cells:** identical results on all 16 families both runs
  deepened (0.00% per family, median and largest). Full budget: 3 of 32 depth searches
  (0 of 16 before), and 17% of breadth searches (10% before). The extra cells held
  nothing better.
- **Breadth at 4×:** some lower families moved, by up to +14.8% (family 171; median
  0.00%), but the best four families are unchanged.
- **The 16 extra depth families and 4 extra murphy families:** none reached the top
  four.

**What it means.** On this C208 the cell caps and the family counts aren't the lever.
The size model's narrowed band already holds the best cells, and the winner is the
best hit's. The depth step matters (5 of 16 families gained ≥1% over breadth), but its
cap doesn't. So better polynomials here need more or better stage 1 hits: the case for
stage 1 above 2^32 (below). One job only; the plan's funnel-width step (2) stays open
for the six imports, but its expected gain is smaller now.

## Is a larger special-q better? (for 64-bit special-q)

The user's experience is that higher special-q tend to give better polynomials. These
coefficients stopped at the 2^32 clamp. (msieve's formula allows 24.1 × 2^32, but it
predates msieve-s's ×64 p range, so it bounds nothing real.) So the question is whether
searching above 2^32 on them beats starting new, larger coefficients, and how far up
that holds.

- **`sq_quality.py`** (output in `sq_quality.txt`) estimates each hit's q as Y1/p² and
  bins by decade, on the C208 and four backups. On all four large jobs, the decade
  1e9..2^32 holds 1.03–1.04× its share of the e0 best 10,000, against 0.90–0.93 a
  decade lower.
- **`qroots.cpp`** (build/qroots) counts the special-q roots the factory gives per
  half-decade. That count is the work, since a batch's cost is its roots times the
  coefficient's entries. It takes under a second per coefficient. 73% of each C208
  coefficient's work is above 1e9 (`qroots_c208.tsv`).
- **`sq_work.py`** (output in `sq_work_c208.txt`) gets q exactly for the 88% of hits
  whose p1 and p2 are both large primes: q is then Y1's 200,000-smooth part.
  - Hits per unit of work are 1.00 in every band from 1e6 to 2^32. A GPU hour gives
    the same number of hits at any q.
  - The share of the e0 best 10,000 per hit rises with q: 0.92 (1e7.5), 0.91 (1e8.0),
    0.95 (1e8.5), 1.02 (1e9.0), 1.04 (1e9.5..2^32).
  - The best 1,000 are too few for a trend (0.90–1.04).
- **By leading coefficient**, on the same corpus, the share of the best 10,000 per hit
  falls from 1.20 (360360), 1.17 (720720) and 1.11 (1081080) to 0.81 (3243240).
  msieve's log shows about 20,000 hits an hour on every coefficient (19.1k on the
  first, 22.1k on the last).
- **So, per GPU hour:**
  - New coefficients (3603600 and up) would likely give at most about 0.8 of the
    average good-hit rate.
  - q above 2^32 on 360360–1081080 would give about 1.1–1.2, if the q trend holds past
    2^32.
  - That is roughly 40–50% more good hits an hour.
  - Caveats: e0's best 10,000 is a proxy for final quality, and the trend above 2^32
    is an extrapolation. A sample band above 2^32 measures it directly.

## Stage 1 above 2^32 (queued 2026-11-15)

The user asked for stage 1 to restart above the clamp on the same 9 coefficients, as
soon as the wide funnel and the GPU checks were done, whatever the wide funnel's result.
It runs overnight with the user asleep.

- **`stage1_hi.sh`:**
  - waits for `measurements/20261115_wide_q/run_gates.sh`, and starts only if it
    passed: `make test-gpu`, `make gate-stage1` with its `wide` step, and all five A/B
    rounds with identical hits;
  - then waits for `tests/gpu_free.sh` and two quiet minutes, and runs
    `polyselect stage1 --run-dir runs/as3366_c208_q2 --n N --coeff-list coeffs.txt
    --qmin 4294967296 --qmax 8589934592` (nice 19, two lanes).
  - A watchdog checks once a minute for CUDA linear algebra (`gpu_free.sh`'s
    pattern). If one starts, it stops stage 1 with two SIGINTs: stop at the next batch,
    and the coefficient is redone on a rerun.
  - Its log is `runs/as3366_c208_q2.log`, stage 1's `runs/as3366_c208_q2.out`. Rerun
    the script, or the command, to resume.
- **Size** (`qroots --window`, `qroots_c208_2_32_to_2_33.tsv`):
  - 81–159 million special-q roots a coefficient between 2^32 and 2^33, 990 million in
    all. That is 0.86 of the 1,157 million each pass below 2^32 had.
  - At msieve-s's pace (66.8 h for the pass below), about 57 h. This tree's stage 1 is
    faster (packed slots −14.8%, lanes), so perhaps 45–55 h.
  - Coefficients run in a_d order, which is also best first by good-hit density.
    360360, the first, is about 89 million roots, roughly 5 h.
- **Started 2026-11-15 22:25:43**, after the GPU checks passed (the first attempt,
  21:28, correctly refused: the gate hadn't run; `runs/as3366_c208_q2_first_try.log`).
  First coefficient: `coeff 360360 norm 2.87e+31 specialq 4294967296 - 8589934592 other
  15933626 - 38240704`, the GPU at 96% beside the user's yafu and ecm.
- **Then:** each finished coefficient's hits, against its own below 2^32 per GPU hour
  (`sq_work.py`'s measures), answer whether the band pays. When stage 1 ends, stage 2/3
  runs on the union of both corpora.

### The first coefficient above 2^32: 360360 (finished 2026-11-16 03:44)

**Hits.**
- 105,500 from 89,470,350 special-q roots in 19,127 s (5.3 h). Every collision was
  admitted and valid; none failed Kleinjung's check, none were over the norm.
- Against the same coefficient below 2^32 (msieve-s, 2026-11-07): 123,197 raw hits from
  104,588,200 roots in 6.46 h.
- Per root: 1.179e-3 against 1.178e-3, the same.
- Per hour: 19.9 k against 19.1 k (this tree's engine against msieve-s's).

**Quality** (`band_e0.py`, output in `band_e0_360360.txt`). Both sets' hits
size-optimized at effort 0 on the CPU port (3 threads, nice 19, beside stage 1): the
coefficient's 120,313 unique hits below 2^32 (from `runs/as3366_c208/import/hits.poly`)
and the 105,500 above (`unit_hits.py`, from `hits.log`'s frame).

| exp_E (lower is better) | below 2^32 | 2^32..2^33 |
|---|---:|---:|
| best | 56.36 | 56.92 |
| best 0.1% | 58.82 | 58.76 |
| best 1% | 59.71 | 59.69 |
| best 10% | 60.77 | 60.72 |
| median | 62.11 | 62.05 |

Pooled, each band's share against its share of hits:

| pooled best | below 2^32 | 2^32..2^33 |
|---|---:|---:|
| 100 | 0.88 | 1.13 |
| 1,000 | 0.99 | 1.01 |
| 10,000 | 0.96 | 1.05 |

**What it means.**
- Per unit of work, the band above 2^32 gives the same number of hits as below, about
  9% richer in the pooled best 10,000 (1.05/0.96). That is in line with the trend
  below 2^32 continuing (`sq_work_c208.txt`: 1.04 in the top half-decade).
- The very best few are too few to read; the single best of the two is from below
  2^32.
- With small coefficients 1.1–1.2 times better per hit than large ones on this corpus,
  this band beats a new coefficient (3603600 and up) per GPU hour, as predicted.
- e0 is a proxy: stage 2/3 on the union decides.

### Root optimization on the CPU of the new bands (2026-11-16)

**Why this funnel.** The user suggested root-optimizing the best new hits on the CPU
while stage 1 had the GPU (`cpu_units.sh`). The CPU sieve is about 365 times slower
than the GPU's: one breadth search of seed s0009 took 740 s on 3 threads (9e7 cells/s)
against 2.0 s (3.3e10), with the same output. So each finished coefficient got a
reduced funnel:
- `polyselect import --cpu` of the band's hits;
- `polyselect ropt --cpu` with the C207's parameters, the best 1,000 by e0
  resoptimized at effort 50, 12 seeds, breadth only (`--depth-seeds 0`) and one murphy
  family;
- 3 threads, nice 19. Stage 1 kept 82–97% of the GPU.

| a_d | band | hits (unique) | seeds | best breadth | final | skewopt |
|---|---|---:|---:|---:|---:|---:|
| 360360 | 2^32..2^33 | 103,234 | 12 | 1.7916e9 | 1.791289e9 | 1.711e-15 |
| 360360 | below 2^32 (the run's) | 120,313 | 22 of its 300 | 1.5769e9 | not deepened | |
| 720720 | 2^32..2^33 | 129,133 raw | 12 | 1.6828e9 | 1.682916e9 | 1.548e-15 |
| 720720 | below 2^32 (the run's) | 145,062 | 38 of its 300 | 1.6896e9 | not deepened | |

For reference, the run below 2^32 over all nine coefficients had its best breadth at
1.7929e9 (family 6). Its winner, after depth, is 1.804737e9 (skewopt 1.8044e-15).

**What it shows.**
- **360360's new band** is the striking one. With 12 seeds and no depth, its best seed
  reaches 1.7916e9 at breadth: 13.6% above the best breadth of the same coefficient's
  22 seeds below 2^32. That is within 0.07% of the best breadth of the whole earlier
  run, across all nine coefficients. Its final, without depth, is 0.75% below the
  current winner. The current winner gained 4.6% over its breadth score in depth and
  murphy.
- **720720's new band** ties its old one at breadth (−0.4%).
- On msieve's scale the new 360360 polynomial is 1.711e-15, 5.2% below the winner,
  where the window has it at −0.75%. The two scales disagree here too.
- **e0, 720720** (`band_e0_720720.txt`): mixed.

  | pooled best | below 2^32 | 2^32..2^33 |
  |---|---:|---:|
  | 10,000 | 0.96 | 1.04 |
  | 1,000 | 1.06 | 0.93 |
  | 100 | 1.04 | 0.95 |

  - In the best 10,000 the new band leads, as on 360360 (1.05 against 0.96).
  - In the best 1,000 and 100 the old band leads, the reverse of 360360's (1.01 against
    0.99, and 1.13 against 0.88).
  - Quantiles: at 0.1% the old band is better (58.75 against 58.82); at 10% and the
    median the new one is (60.72 against 60.78, 62.05 against 62.13).
  - Over the two coefficients, the q effect is a few percent in the broad tail. At the
    very top the counts are too small to show it.
- **Next:** at stage 1's end, the GPU pipeline on the union of both corpora, with
  depth, decides. The new 360360 family is the obvious candidate to beat the winner.

### e0 by band, the other coefficients (2026-11-17)

`band_units.sh` does the same e0 comparison (CPU sopt at effort 0, 3 threads) as each
coefficient finishes, without the CPU ropt. Enrichment of the band above 2^32 in the
pooled best (`band_e0_<a_d>.txt`):

| a_d | best 10,000 | best 1,000 | best 100 |
|---:|---:|---:|---:|
| 360360 | 1.05 | 1.01 | 0.88 |
| 720720 | 1.04 | 0.93 | 0.95 |
| 1081080 | 1.04 | 1.04 | 0.98 |
| 1441440 | 1.02 | 0.99 | 0.94 |
| 1801800 | 1.05 | 1.01 | 1.03 |
| 2162160 | 1.04 | 1.02 | 0.98 |
| 2522520 | 1.03 | 1.06 | 1.18 |

- The best 10,000 favor the new band on every coefficient (1.02–1.05). That is about
  4% more good hits per hit, on top of hits per root being the same.
- The best 1,000 are even (0.93–1.06), and the best 100 mixed (0.88–1.18). With about 50 per side, a 1.00 is ±0.14, so neither is a signal.
- The quantiles agree: the new band's 10% and median are 0.04–0.08 better on every
  coefficient, while its 0.1% is within ±0.04.

### Stopped after 2522520 (2026-11-17)

The user wanted the GPU for a while. At 09:18 stage 1 got one SIGINT, which finishes
the coefficient in progress and then stops (exit 3). 2522520 started at 07:22:43 with
111.1 million roots; at the last two coefficients' 5,100 roots/s it ends about 13:25.
That leaves 7 of the 9 coefficients done.
- **Left:** 2882880 (152.2 million roots) and 3243240 (158.6 million). At 5,100/s that
  is about 8.3 h and 8.6 h.
- **To resume:** rerun `stage1_hi.sh`, or its `polyselect stage1` command. The run
  continues with the units `hits.log` doesn't have. `band_units.sh` keeps polling for
  2882880 every 5 minutes, CPU only, and resumes with it.
- **Stopped as asked:** 2522520 ended at 13:20:09 with all 111,090,366 roots done
  (129,378 hits in 21,445 s, 5,180 roots/s). Stage 1 exited 3 at 13:20:28: 7 units,
  807,946 hits above 2^32.
- `stage1_hi.sh` now appends to `runs/as3366_c208_q2.out` (`>>`, edited after it
  exited, since sh reads a script as it goes), so a rerun keeps the first run's lines.
- **Queued behind it** (`union.sh`, the user's request): stage 2/3 on both corpora, in
  `runs/as3366_c208_union` (log `runs/as3366_c208_union.log`).
  - The input is the msieve-s corpus below 2^32 (`msieve.dat.ms`, 1,363,534 hits) and
    every committed unit above 2^32.
  - An interrupted stage 1 exports no `hits.ms`, so `union_ms.py` writes what the
    export would from `hits.log`. Each unit needs its commit frame, and each record
    gets its `n:` line. On the 6 units done at 09:30 it gave 678,568 hits, and unit 0
    was byte-identical to the input `cpu_units.sh` imported.
  - Then `polyselect import` and `polyselect ropt` with the C207's parameters, as
    `import.sh` and `ropt.sh` did, each after two quiet minutes and the GPU check.
  - The 1 GB input in `build/as3366_union` is deleted after the import; the run keeps
    the deduplicated corpus.
  - Nothing restarts stage 1 afterwards: the GPU is the user's.
- Deleted 2026-11-17: `build/cpu_u360360` and `build/cpu_u720720` (their units'
  `hits.ms`, rebuilt by `unit_hits.py`, and 720720's e0 below 2^32, rebuilt by
  `band_units.sh 720720`), and `build/cpu_try` (`s0009`'s CPU ropt, which matched the GPU).

### Stage 2/3 on both corpora (2026-11-17)

`union.sh`, started by stage 1's exit at 13:20:28 (log `runs/as3366_c208_union.log`):
- **Input:** 2,171,480 hits: the 1,363,534 below 2^32 and 807,946 from the 7 units
  above. 2,116,267 unique.
- **Times:** import 1,688 s (13:23–13:51); ropt 1,835 s (13:53–14:24), with the
  C207's job parameters and the default funnel (1000 → 300 seeds, 313 searches → 16
  deepened → 4 murphy).
- **Winner:** the same polynomial as before. Depth s0021, window **1.804737e9**, skewopt
  1.8044e-15. Its hit is a_d 1441440 below 2^32, c5 5765760 after effort-50 sopt.

**Where the new hits went** (`union_funnel.py`, output `union_funnel.txt`; a
polynomial is new when its Y1 is a hit above 2^32):

| step | new | share |
|---|---:|---:|
| unique hits (distinct Y1) | about 789,000 of 2.12 M | 37.3% |
| best 1,000 by effort 0 | 399 | 39.9% |
| seeds (searches) | 146 of 313 | 46.6% |
| breadth's best 10 families | 4 | 40% |
| deepened | 9 of 16 | 56% |
| final families | 4 of 7 | 57% |

- The new band's share grows through the funnel: 37% of the hits, 47% of the seeds, 9
  of the 16 deepened families.
- Breadth's 2nd and 3rd families are new: 360360's s0014 (1.791567e9, the family the
  CPU run found, with the same final 1.791289e9) and 1081080's s0001 (1.770365e9).
- Neither gains in depth (+0.0%). The winner's family, 6th at breadth (1.725174e9),
  gains 4.6%. Three new families gain about as much (s0043 +4.9%, s0011 +4.0%, s0019
  +4.0%), but from breadth scores 2–4% lower.

**Each final family's best on both scales** (`union_skewopt.txt`; skewopt is the
tracker's: msieve's MurphyE at its best skew):

| family | band | a_d (hit) | window | skewopt |
|---|---|---:|---:|---:|
| s0021 | old | 1441440 | 1.804737e9 | 1.8044e-15 |
| s0008 | old | 2882880 | 1.794941e9 | 1.6963e-15 |
| s0014 | new | 360360 | 1.791289e9 | 1.7113e-15 |
| s0001 | new | 1081080 | 1.770383e9 | 1.6217e-15 |
| s0033 | old | 3243240 | 1.762467e9 | 1.7004e-15 |
| s0011 | new | 1441440 | 1.754753e9 | 1.7162e-15 |
| s0019 | new | 720720 | 1.748467e9 | 1.7339e-15 |

- On both scales the winner is unchanged: the new band's best is 0.75% below it in the
  window (s0014) and 3.9% below it on skewopt (s0019).
- The two scales order the rest differently. s0019 is last of the 7 in the window and
  second on skewopt.

**What it means.**
- The 64-bit special-q band gives good hits at a rate at least as good as below 2^32,
  per root and per hit.
- On this number, 38.9 GPU hours of the band (7 units, 140,059 s) didn't find a
  polynomial past the one the 66.8 h below 2^32 found. That polynomial came from a family
  that gained 4.6% in depth. Of the 16 deepened families here, 4 gained 3.9% or more,
  1 gained 2.7%, and 11 under 1%. So the winner turns on which family deepens well,
  which breadth doesn't predict: the winner was 6th at breadth.
- 2882880 and 3243240 remain. Their hits below 2^32 gave 2 of the 7 final families
  (s0008, s0033). Rerunning `stage1_hi.sh` does them in about 17 h, then `union.sh`
  again (its run directory would need a new name).
- Deleted: `runs/as3366_c208_union/import/e0.txt` (2.5 GB, effort-0 sopt of every hit;
  `polyselect import` rebuilds it from the kept `hits.poly` in about 25 min of GPU).


### The last two coefficients, and stage 2/3 on their hits alone (2026-11-17/18)

**Stage 1.** The user asked for 2882880 and 3243240 above 2^32 at 21:52. `stage1_hi.sh`
reran (log `runs/as3366_c208_q2.log`) on the build that started the run,
`runs/bin/polyselect-503d579d` (`../20261115_wide_q/`: the current tree is refused by
the resume check, and the old build pays its +0.6–1.1% from 40-byte special-q records).
It needs about 17 h.

**Stage 2/3 on the new hits only** (`last2.sh`, run when `stage1_hi.sh` exits; log
`runs/as3366_c208_last2.log`, into `runs/as3366_c208_last2`). The user asked for these
two units' hits alone, with a smaller funnel than the default, since they are a subset:
- **Input:** `union_ms.py` now takes A_D arguments: only those coefficients' units, each
  of which must have been committed.
- **Job parameters:** the union's, so the window score compares with its winner
  (1.804737e9).
- **Funnel:** `--extract 250 --seeds 75 --depth-seeds 8`; murphy keeps 4.
  - In the union run the 7 new bands held 399 of the best 1,000 and 146 of the 313
    searches: about 57 and 21 a band.
  - Two bands would get about 115 and 42 in an 18-band union. The run gives them twice
    that.
  - 8 depth searches is about a tenth of the searches; the union deepened about a
    twentieth, and its winner was 6th at breadth.
- **Expected cost:** roughly 4 min of import and 12 min of ropt, from the union's per-search
  times (breadth about 4.8 s a search, depth about 100 s).

**Stage 1: done.** It exited 0 at 14:46:06 on 2026-11-18, and exported
`runs/as3366_c208_q2/stage1/hits.ms` (1,173,580 hits from all 9 units, 539 MB).

| a_d | special-q roots | hits | GPU time |
|---:|---:|---:|---:|
| 2882880 | 152,189,747 | 180,650 | 29,888 s (8.3 h) |
| 3243240 | 158,596,943 | 184,984 | 30,700 s (8.5 h) |

- Every admitted collision was valid; 0 were not coprime and 0 failed Kleinjung's check.
- Both ran at the earlier units' 5,100–5,200 roots a second. They took longer only
  because they have more roots in 2^32..2^33 (`qroots_c208_2_32_to_2_33.tsv`).
- The 9 units above 2^32 took 200,647 s, or 55.7 GPU hours, in all.
- Band comparison (`band_e0_2882880.txt`, `band_e0_3243240.txt`): enrichment 1.04 and
  1.06 in the best 10,000, as on the other units (1.02–1.05).

**Stage 2/3 on these two units** (`last2.sh`, log `runs/as3366_c208_last2.log`):
- **Input:** 365,634 hits, 359,370 unique.
- **Times:** import 287 s, ropt 1,189 s, 77 breadth searches.
- **Winner:** murphy s0003, window **1.813213e9**, MurphyE 4.361443e-9 under the job's
  bounds. On the tracker's scale (skewopt) **1.6888e-15**, at skew 2.34e8.
  - Its hit is a_d 2882880. c5 is 115315200 after effort-50 sopt.
  - `runs/as3366_c208_last2/results/best.poly`.
- **Funnel** (`last2_funnel.txt`, `../20261115_funnel/funnel.py`):
  - The winner's hit was e0 rank 2 and seed 3, and its family led at breadth.
  - Depth and murphy added 1.0%.
  - 1 of the 8 deepened families gained 1% or more (+3.4%).
  - The 9th family's breadth score was 0.69% below the 8th's, the last one deepened.
  - `funnel.py` now finds that border from the run's depth count; it was fixed at 16,
    and the C214's output is unchanged.

**Each final family's best** (`last2_skewopt.txt`), with the union's winner and its two
families from these coefficients' hits below 2^32:

| family | a_d (hit) | window | skewopt |
|---|---:|---:|---:|
| last2 s0003 | 2882880 | **1.813213e9** | 1.6888e-15 |
| last2 s0001 | 2882880 | 1.776289e9 | 1.6377e-15 |
| last2 s0020 | 3243240 | 1.751812e9 | 1.6200e-15 |
| last2 s0052 | 3243240 | 1.689056e9 | 1.5022e-15 |
| union s0021 (winner, below 2^32) | 1441440 | 1.804737e9 | **1.8044e-15** |
| union s0008 (below 2^32) | 2882880 | 1.794941e9 | 1.6963e-15 |
| union s0033 (below 2^32) | 3243240 | 1.762467e9 | 1.7004e-15 |

**What it means:**
- **The scales disagree on the best.** In the window, the pipeline's objective, the new
  polynomial leads the union winner by 0.47%. Under the job's MurphyE it is 3.6% lower,
  and on skewopt 6.4% lower.
- A lead of 0.47% in the window is smaller than the gaps between the scales seen
  throughout this job. Only a test sieve can decide between the two.
- So the 55.7 GPU hours above 2^32 gave at most a 0.5% gain on this number, and on two
  of three scales nothing.
- **Test sieve (2026-11-20, `../20261120_as3366_testsieve/`):** last2's polynomial wins.
  At the user's 1.35B relations with qmax/qmin ≤ 6.5 it needs 0.988 of the union
  winner's GPU days (41.62 against 42.12; yield 1.0096 [1.0044, 1.0147] over the
  union's band, 115M–750M). Its lead is at low q, +14% at 60M, and turns near 350M. The
  window had the sign right; MurphyE and skewopt had it wrong.

**Disk:** `runs/as3366_c208_last2/import/e0.txt` (409 MB, the effort-0 sopt of every
hit) is deleted, as for the union and the C214. `polyselect import` rebuilds it from the
kept `hits.poly` in about 5 min of GPU. `runs/as3366_c208_last2` is 211 MB.

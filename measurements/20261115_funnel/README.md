# Where the winners came from: the stage 2/3 funnel and stage 1's norm on six real jobs (2026-11-15)

A review by another model session (Fable, 2026-11-15, pasted in by the user) read the
six run directories from `measurements/20261115_backups/` and argued that the next gains
are in search policy. This entry checks its figures from those run directories and the
code. All its figures reproduce except one, corrected below. Its own scripts weren't
kept, so these are new: `funnel.py` (output in `funnel.txt`) and `geometry.py`
(`geometry.txt`).

**Conditions.** Read-only analysis of `runs/backups/<job>` (the `polyselect import`
and `polyselect ropt` runs of 2026-11-15, the reference's default funnel: `--extract
1000 --seeds 300 --budget 3 --maxcells 2e11 --depth-seeds 16 --depth-maxcells 6e12
--murphy-seeds 4`). CPU only, nice 19, while the user's Lanczos ran on the GPU. Every
score is the window estimate under the job's parameters; nothing was test sieved.
The run directories were analysed under `build/backups` and then moved to `runs/backups`,
without their import copies. The scripts now read the hits from the backup's
`msieve.dat.deduped.ms` instead, and print the same output.

## Results

| job | a_d | winner's e0 rank | seed rank | family's breadth rank | final over the family's breadth best | breadth searches at full budget | depth at full budget | deepened families gaining ≥1% (largest) | 17th family against the 16th | seeds from e0 rank > 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| C156 | 9 | 3 | 1 | 1 | +0.1% | 151/321 (47%) | 12/16 | 0 | −0.11% | 7 |
| C166 | 23 | 4 | 4 | 1 | +0.6% | 178/325 (55%) | 11/16 | 1 (+3.2%) | −0.30% | 5 |
| C170 | 18 | 145 | 156 | 11 | +9.4% | 131/318 (41%) | 3/16 | 4 (+11.6%) | −0.42% | 7 |
| C188 | 6 | 5 | 5 | 1 | +0.1% | 66/316 (21%) | 2/16 | 0 | −0.14% | 7 |
| C207 | 6 | 2 | 2 | 1 | +0.0% | 34/307 (11%) | 3/16 | 2 (+3.9%) | −0.39% | 7 |
| C210 | 14 | 6 | 7 | 6 | +8.5% | 26/309 (8%) | 3/16 | 4 (+8.5%) | −0.09% | 4 |

- **a_d:** distinct leading coefficients among the deduplicated hits, that is, stage
  1's work units (one each).
- **e0 rank:** the winner's raw polynomial's rank among all hits by effort-0 exp_E. The
  seeds are the best 300 by effort-50 exp_E of the e0 best 1,000.
- **Full budget:** the size model kept all of `--budget 3` within the cell cap (the log
  line `lines within 3.00`). Otherwise it narrowed the band until the search fit.
- **Breadth leader against the winner:**
  - In four jobs the family breadth ranked first won.
  - In the C170 and C210, depth (and the murphy refinement after it) lifted another
    family past it: family 156, breadth rank 11, by 9.4%; family 7, breadth rank 6, by
    8.5%.
  - Picking by breadth alone would have given 4.74% less on the C170 and 0.65% less on
    the C210 (the leader's own best final against the winner).
  - Fable's "a breadth score under-calls the final by 5–8%" mixes the two measures. The
    winner's own family was under-called by 8.5–9.4%. The cost of trusting breadth was
    4.7% and 0.65%.
- **C170, family 223** (breadth rank 15, seed rank 223 of 300) finished 0.012% behind
  the winner after depth.

**Stage 1's norm** (`geometry.txt`):
- `coeff_bounds` (`src/stage1/coeff.cpp:58`, as msieve-s) caps the norm at
  1637.8 m0^0.7, so that special_q_max stays below 2^32.
- With msieve's default norm for the size, the cap binds every coefficient of the C207
  (cap/default 0.53–0.68) and the C210 (0.45–0.78).
- It binds none on the C156 to C188, where the cap is 1.8–8.4 times the default.
- The backups don't record which norm their msieve-s runs used. The cap binds whenever
  the configured norm is above it.
- So on jobs of about 200 digits and up, a looser norm isn't available without lifting
  the 32-bit special-q limit, which is a change to the engine.

**Where the best hits sit:**
- Of the best 1,000 hits by e0, the share whose raw |c3| is below the median raw |c3| of
  all hits:

  | C156 | C166 | C170 | C188 | C207 | C210 |
  |---:|---:|---:|---:|---:|---:|
  | 53% | 47% | 48% | 55% | 69% | 67% |

- 50% means the best hits sit like all hits.
- On C156 to C188, the bound's edge yields top hits as often as its middle does.
- On the two capped jobs, the best hits lean to small |c3|.

## What it means

- **Depth makes winners, and it is rationed.**
  - In two of six jobs the winning family was not breadth's leader.
  - The 17th family, never deepened, is within 0.1–0.4% of the 16th by breadth score.
  - On the larger jobs, the cell caps truncate most searches: breadth reached the full
    budget in 8–21% of searches on the C188 to C210, depth in 2–3 of 16 on the C170 to
    C210.
  - These are window-estimate gains, unconfirmed by sieving.
  - The funnel settings are all options already, so testing wider funnels on the six
    imports needs GPU time, not code.
- **For M8:**
  - A best-so-far built from breadth alone would have been 4.7% short on the C170. The
    open question "is online depth needed" leans to yes.
  - An online top 20 would have missed the C170's winner (e0 rank 145, seed rank 156).
- **e0 as a filter:**
  - Every winner was within the e0 best 150 of 0.36–2.0M hits, five of six within the
    best 6.
  - Resopt at effort 50 barely reorders: 4–7 of the 300 seeds come from e0 ranks
    501–1000.
  - But only the e0 best 1,000 are ever root-optimized, so this can't show that no hit
    beyond rank 1,000 would win. A wider `--extract` on these imports would show it.
- **Work units are coarse.**
  - 6 to 23 coefficients a job. The C207's 950,906 raw hits came from 6 coefficients.
    At the 5.87 hits/s measured on that number's live stage 1 (open question 5), that
    is about 45 h, 7.5 h a coefficient.
  - Ctrl-C twice redoes the coefficient in progress (`search_coefficient` returns false
    and `stage1_cmd.cpp:445` logs "it is redone on the rerun"). Ctrl-C once finishes it.
  - Publication, the e0 stream, `num_polys` and M8's commit points all act only at a
    coefficient's end.
- **Not measured:** test sieving. Every percentage above is the window estimate.
  `c170_top.poly` holds the C170's winner and its breadth leader's best, the pair a test
  sieve can separate (4.7% apart by the window). The C210's pair is in
  `../20261115_backups/c210_top.poly`. The C170 winner's leading coefficient is
  negative (-90720), as polyselect writes it; flip x to -x if a sieve wants it positive.

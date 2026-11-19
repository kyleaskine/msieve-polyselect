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
  - The C210's 0.65% is at noise level. Breadth and final scores come from different
    scorer settings (32 lattices against 256, 4,000 angles against 16,000). On the four
    jobs where depth changed nothing, the winner still lands 0.0–0.6% above its own
    breadth score. The C170's 4.7% stands.
  - Fable's "a breadth score under-calls the final by 5–8%" mixes the two measures. The
    winner's own family was under-called by 8.5–9.4%. The cost of trusting breadth was
    4.7% on the C170.
- **C170, family 223** (breadth rank 15, seed rank 223 of 300) finished 0.012% behind
  the winner after depth.

**Stage 1's special-q range and norm** (`geometry.txt`). This section is corrected:
its first version said the norm cap holds special-q below 2^32, so that a looser norm
needed engine work. A second review by Fable found that wrong, and `geometry.py` now
ports the range code to show it. The port reproduces `test_stage1.cpp`'s C157 values.

| job | cap binds | special-q the size bound asks for | clamped to 2^32 − 1 |
|---|---:|---:|---:|
| C156 | 0 of 9 | 0.03–0.08 × 2^32 | 0 |
| C166 | 0 of 23 | 0.02–0.09 × 2^32 | 0 |
| C170 | 0 of 18 | 0.03–0.13 × 2^32 | 0 |
| C188 | 0 of 6 | 1.0–3.2 × 2^32 | 6 |
| C207 | 6 of 6 | 24.1 × 2^32 | 6 |
| C210 | 14 of 14 | 24.1 × 2^32 | 14 |

- **The special-q range is clamped.** `coefficient_ranges` (`src/stage1/search.cpp`,
  as msieve-s's `stage1_sieve_gpu.c`) clamps special_q_max to 2^32 − 1 (MAX_SPECIAL_Q).
  (Since 2026-11-15 an explicit `--qmax` above that lifts the clamp up to the size
  bound, `../20261115_wide_q/`.)
  From the C188 up that cuts the range the size bound allows: by up to 3.2 times on the
  C188, and 24 times on the C207 and C210.
- **The norm cap doesn't keep special-q in range.** `coeff_bounds`
  (`src/stage1/coeff.cpp`, from msieve-s's `stage1.c`) caps the norm at 1637.8 m0^0.7.
  - With msieve's default norm it binds every coefficient of the C207 (0.53–0.68 of the
    default) and the C210 (0.45–0.78), and none below.
  - Its comment says the cap keeps special_q_max just below 2^32. But the constant is
    derived from msieve's CPU sieve, whose p_max comes from the sieve bound.
  - The GPU sieve (this tree, and msieve-s's production path) takes p_max as
    min(2^27, sqrt(p_size_max), sqrt(0.5 / target)). In that geometry, the norm that
    gives 2^32 is about 630 m0^0.7, so the cap leaves special-q 24 times over and the
    clamp does the limiting.
- **What changing each would do:**
  - A looser norm on these jobs is one constant. With special-q clamped anyway, it
    only narrows the p range: on the C210's a_d 138600, removing the cap takes the norm
    from 6.73e31 to the default 8.59e31 and p from 20.3–48.8M to 17.3–41.5M.
  - Searching the q beyond 2^32 is the engine change: 64-bit special-q.
- **Not recorded:** the backups don't say which norm their msieve-s runs used. The
  range above is for msieve's default, the table this tree also uses.
- **The p range is msieve-s's widened one, which the size formula doesn't see.**
  - msieve-s computes special_q_max from the unwidened p_max, then sets
    `p_max *= 64`. The user added this widening at Gimarel's suggestion, first as ×32;
    msieve-s 32dcfe5 (2026-03-12) made it ×64. Stock msieve has no multiplier. This
    tree ports it (`coefficient_ranges`).
  - So the "size bound" above (24.1 × 2^32 on the C207 and C210) is stock msieve's
    formula, not a limit on today's hits. With p 64 times larger, P = p1 p2 q at a
    given q is about 4096 times what the formula assumes. The C208's winner has Y1
    4.0e24, against the formula's p_size_max of about 3.7e22 there.
  - So the 2^32 clamp is the only limit on special-q. Where hits stop paying above it
    is set by the exact norm check and has to be measured. Up to 2^32, hits per unit of
    special-q work don't fall off (`../20261115_as3366/`).

**Where the best hits sit:**
- Of the best 1,000 hits by e0, the share whose raw |c3| is below the median raw |c3| of
  all hits:

  | C156 | C166 | C170 | C188 | C207 | C210 |
  |---:|---:|---:|---:|---:|---:|
  | 53% | 47% | 48% | 55% | 69% | 67% |

- 50% means the best hits sit like all hits.
- On C156 to C188, the bound's edge yields top hits as often as its middle does.
- On the C207 and C210, the two jobs whose special-q is clamped hardest, the best hits
  lean to small |c3|. That may be the clamp's doing; it is a guess, not tested.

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
  negative (-90720), as polyselect writes it. If a sieve wants it positive, negate all
  six c_i, which leaves g as it is. (Flipping x to -x would also need Y1 negated.)

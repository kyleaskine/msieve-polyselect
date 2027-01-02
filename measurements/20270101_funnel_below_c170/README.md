# Can `seeds` be trimmed below C170? The e50-rank-origin audit, extended

2027-01-01. **CPU only, read-only over `runs/`, no GPU and no new search** -- under a second.

`measurements/20261230_depth_gap` measured where the best breadth families come from in
e50-rank terms and found **90.2% of top-16 slots and 94.3% of top-5 inside ranks 1..100**.
That is the evidence behind trimming `seeds`, and when it was cited for M8's tier resizing I
flagged that its rank-origin half covers **7 runs, all C170 and above** -- with nothing below
C170, which is exactly where the proposed t\*-calibrated tiers would trim. This extends it.

**Headline: the question does not split on digits, it splits on the pool the run already had.**
Over 27 runs the audit reproduces (94.8% of top-5 and 88.4% of top-16 inside ranks 1..100),
and below C170 it holds up (93.3% / 85.8%). But separating by `seeds` instead of by size:

| tier | runs | top-5 from the back half of its own pool | top-16 | best family's worst rank |
|---|---|---|---|---|
| **40 seeds** (<= C144) | 5 | **28.0%** | **42.5%** | 2 |
| **300 seeds** | 22 | **2.7%** | **10.5%** | 25 |

A random top-5 would put 50% in the back half, so both tiers concentrate quality toward the
front -- but the 300-seed pool concentrates it **ten times more sharply**. At 40 seeds the e50
ranking has little discriminating power left across the slice it kept: the top-5 reaches rank
36 of 40 on c137 and 38 of 40 on both C144s. **So `seeds` 300 is over-wide at every size that
uses it, C148-C167 included, and `seeds` 40 is already too narrow to trim further.**

## Conditions and method

- The 27 run directories under `runs/` with both `scores/breadth.json` and
  `stage1/summary.json`, C116 to C217. Five ran the old `seeds: 40` tier; 22 ran 300.
- **e50 rank is the `parent` field.** Seeds are drawn in resopt (effort-50) rank order, so a
  family's `parent` is its rank in that pool, 1-indexed and capped at the run's `seeds`.
  Families are keyed by the seed a search came from (`s0019_d3` -> `s0019`), best row each.
- Ranking families by **breadth** score only, which is what the depth stage chooses among.

      python3 -I measurements/20270101_funnel_below_c170/rank_origin.py runs/*/

## Results

    top-5   135 slots:  1..50  83.7%   1..100  94.8%   101..250 4.4%   251+ 0.7%
    top-16  432 slots:  1..50  73.6%   1..100  88.4%   101..250 9.5%   251+ 2.1%

    below C170 (18 runs)   top-5: 1..100  93.3%   top-16: 1..100  85.8%
    C170 and above (9)     top-5: 1..100  97.8%   top-16: 1..100  93.8%

By absolute rank the two size bands agree closely, so **the depth_gap audit does extend below
C170** -- for the runs that already had 300 seeds. The back-half column is where they part,
and it tracks pool size rather than digits (table above).

## What this says about Piece 2 of M8

1. **Trim 300 -> about 150, at every size that uses 300, below C170 as well as above.** The
   5th-best family sits past rank 150 in 3 of 22 such runs and past rank 100 in 7 of 22, so
   100 is too aggressive for the depth pool while 150 costs little.
2. **Do not trim the 40-seed tier; if anything widen it.** 28% of its top-5 slots and 42% of
   its top-16 come from the back half of a pool of only 40. The C144 -> C145 step that Piece 2
   wants to smooth is 40 -> 160 on HEAD, and the data says the ramp should start **above** 40
   rather than stepping down from it.
3. **The best single breadth family is within rank 25 in all 27 runs**, but that is *not* a
   safe trim point: `20261230_depth_gap` found 6 of 7 depth wins came from a **non-#1**
   breadth seed, so the pool has to stay wide enough for depth to lift a lower-ranked family.
   Rank 25 bounds where the leader starts, not where the winner ends.

## What this does not answer

- **Which family actually won** each run. This ranks by breadth score, the input to the depth
  stage; it does not follow the winner through depth and murphy. A trim that keeps the top-150
  breadth families may still drop the one depth would have lifted -- point 3 is the reason to
  be conservative, not a measurement of the loss.
- **Whether a wider pool would have done better** at 40 seeds. The back-half result says the
  ranking cannot tell which of the 40 to drop; it cannot say what rank 41-100 would have held,
  because those searches were never run.
- **No test sieve**, and every score here is the lattice window model.

Reads only `runs/`. Writes nothing, re-runs nothing, no GPU. Disk unchanged: `build` 286M,
`runs` 26G.

# AS4788 (C217) pooled stages 2/3 (2026-12-10)

**Goal.** Run stages 2/3 (import->sopt->ropt->scoring) once over the union of
all three AS4788 stage 1 runs, and compare the three coefficient families'
share of the best e0 hits (as `../20261117_c214/by_ad.py`) and their winners.

**Input.** `runs/as4788_pool/pool_hits.ms`, the concatenation of three
stage 1 hit sets, all on the same N (C217, index 12632, sha 41c06e10e581):

| Set | Card | Coefficient families | Records |
| --- | --- | --- | --- |
| `runs/as4788` | rented RTX 5080 | 360360 x1..5 (360360,720720,1081080,1441440,1801800) | 1,450,495 |
| `runs/as4788_local` | local RTX 5070 | 277200, 332640, 554400 | 702,188 |
| `runs/as4788_x17` | local RTX 5070 | 6126120 (=360360x17) | 140,801 |

Total 2,293,484 records before import's dedupe. The three sets share no
coefficient, so cross-set dedupe is nil; import dedupes each family's internal
re-collisions only.

**Method.** As the C214 pool (`../20261117_c214/`): `polyselect import` then
`polyselect ropt` with the C210-C220 settings AS4788 ran under
(`job:33,34,16.5,95000000`, lattice `17,32768`, qband 95M..555M in 7),
gated by `tests/gpu_free.sh`. `pool.sh` here runs both back to back. Logs:
`runs/as4788_pool.import.out`, `runs/as4788_pool.ropt.out`.

**Yardstick.** The three separate winners placed on the tracker: 5080
4.4665e-16 (0.81 of the extrapolated all-sizes line, past the data edge at
C216), local 3.7555e-16 (0.68). The pool should match or beat the 5080's.

## Results

**Import** (exit 0, 1996 s = 33 min): 2,293,484 raw -> **2,199,358 unique**
polynomials; `sopt_e0` 1876.8 s on the local RTX 5070.

**Ropt** (exit 0, 1993 s = 33 min): 2,199,358 inputs, 314 breadth searches, the
C210-C220 job parameters. All 338 refinement/MurphyE logs report 0 host
fallbacks and no cell left out.

**Pooled winner:** breadth s0005, window **1.383501e9**, MurphyE **1.424274e-9**,
tracker E **4.47305790e-16** at skew 3.84e8, c5 **-257297040**, rroots 5,
f(m) = 0 mod N. `runs/as4788_pool/results/best.poly`.

- **From the x17 family, not the 360360 series.** The sopt'd c5 of -257297040
  factors both ways (42 x 6126120 and 357 x 720720), so c5 alone doesn't name
  the stage 1 coefficient. The seed's Y1 does: sopt and ropt leave Y1 (the
  leading coefficient of g) unchanged, and this winner's
  Y1 = 30787368813498639964618699 appears only in
  `runs/as4788_x17/stage1/hits.ms`, in a record with a_d 6126120 (= 360360 x
  17). So the winner came out of the x17 arm.
- **Beats both standalone winners, barely, and is a different polynomial.** The
  5080 standalone winner was c5 6486480 (18 x 360360), 4.4665e-16 (MurphyE
  1.4079e-9); the local one c5 26611200 (an alt-smooth family), 3.7555e-16.
  The pool winner shares no Y1 with either. The pool is +0.15% in tracker E and
  +1.2% in MurphyE over the 5080 run -- a real but tiny gain. Tracker placement
  0.809 of the all-sizes line (vs 0.807 standalone); the move is lost in the
  noise because C217 is extrapolated past the data edge (stored polynomials stop
  at C216, six within +-10 digits). The x17 arm never had its own stage 2/3, so
  this polynomial surfaced only because the sets were pooled.

**Per-family e0 enrichment** (`by_ad.py`, share of the e0 best 1k/10k over
share of all unique hits; >1 = over-represented):

| a_d (source) | unique hits | top1k/hit | top10k/hit |
| --- | --- | --- | --- |
| 360360 (5080) | 329,120 | 1.10 | **1.16** |
| 720720 (5080) | 251,176 | 1.17 | **1.12** |
| 1441440 (5080) | 223,212 | 1.09 | 1.02 |
| 1081080 (5080) | 213,736 | 0.95 | 1.01 |
| 277200 (local) | 270,187 | 1.05 | 0.99 |
| 332640 (local) | 140,050 | 0.75 | 0.94 |
| 1801800 (5080) | 371,913 | 0.92 | 0.93 |
| 6126120 (x17)  | 137,679 | 1.09 | 0.87 |
| 554400 (local) | 262,285 | 0.81 | 0.86 |

**Reading.** The low multiples of the standard 360360 series -- 360360 and
720720 -- are the most enriched in the best e0 candidates by bulk (top10k/hit
1.12-1.16). But the single best polynomial came from elsewhere:

- **The x17 new prime** (6126120 = 360360.17) is below average in the top 10k
  (0.87) yet competitive in the top 1k (1.09): its bulk is weak but its best few
  are strong -- and one of them was the pooled winner (seed s0005, overall e0
  rank 5). So the x17 arm did pay off: it supplied the top finalist, which beats
  both standalone winners, and which no standalone run produced (x17 was never
  run through stages 2/3 on its own).
- **Alternate smooth coefficients** (local: 277200 = 2^4.3^2.5^2.7.11 and
  332640 = 2^5.3^3.5.7.11, dropping the 13 of 360360 for more 2s/3s/5s, plus
  554400) land middling-to-low (top10k/hit 0.86-0.99) and produced no top
  finalist. Dropping the 13 did not help; 360360's full small-prime set
  (2^3.3^2.5.7.11.13) stays best for the bulk.

So for C217 the 360360 series is still where most stage 1 time should go -- it
dominates the e0 bulk -- but a new-prime arm (x17) is worth pooling in: it is
thin on average yet reaches the very top, and here it held the winner by a
hair's breadth. One polynomial at one size, so read it as a reason to keep x17
in the pool, not to redirect the search. The alt-smooth detour, by contrast,
added nothing to the top end.

**Disk.** The 1.1 GB `pool_hits.ms` was deleted after import (rebuild: `cat`
the three `runs/as4788*/stage1/hits.ms`). `runs/as4788_pool/import/` keeps the
deduped sopt'd hits.

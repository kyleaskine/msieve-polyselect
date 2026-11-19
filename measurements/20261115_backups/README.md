# Stage 2/3 on six CPU-pipeline jobs (2026-11-15)

Before M8 the user wanted this program tried on real numbers (STANDALONE_PLAN.md, "After
M7"). `~/msieve-s/backup_*` holds six jobs whose stage 2/3 ran only on the CPU pipeline
(msieve-s `full_optimization_pipeline.sh`: CADO sopt of every hit, the top 1000
re-sopted at effort 50, msieve -npr root optimization of the best 300 and CADO
polyselect_ropt at effort 5 of the best 150; the C210 also got deep ropt of 32 seeds,
CADO at effort 10 and msieve). All six were made on this machine with its CADO build
(0574bc39d), the one the goldens come from.

**In short:** the import reproduces the CPU pipeline's deduplication and CADO's sopt
exactly on all six (6,585,774 pairs). On five jobs polyselect's best polynomial and the
CPU pipeline's best are rotations of the same stage 1 hit and score within 0.012% under
the job's window estimate: a tie. On the C210 polyselect's is 0.73% better, from a hit
whose best CPU rotation is 5.5% below polyselect's. Each job's stage 2/3 took 25 to 52
minutes on the GPU. Model ranking only: nothing was test sieved.

| job | backup | raw hits | deduplicated |
|---|---|---:|---:|
| C156 | `backup_20261114_173057` | 400,017 | 360,232 |
| C207 (the user's live C208 job's N) | `backup_20261114_203410` | 950,906 | 928,022 |
| C166 | `backup_20261113_094831` | 938,810 | 868,470 |
| C170 | `backup_20261112_215440` | 831,201 | 777,081 |
| C188 | `backup_20261113_145302` | 1,691,138 | 1,617,310 |
| C210 | `backup_20261112_202152` | 2,109,473 | 2,034,659 |

## Method

- **polyselect import** of each backup's raw `msieve.dat.ms` (`import_all.sh` here,
  GPU sopt, 8 threads for the rest), then **polyselect ropt** with the user's job
  parameters (`ropt_all.sh`). Both wait for a quiet GPU with `wait_quiet.sh`. The run
  directories are now `runs/backups/<job>` (git-ignored), trimmed to about 1 GB in all.
  Each import's `e0.txt` was deleted (6.9 GB; `polyselect import` rebuilds it
  deterministically in 4–25 min of GPU), and so was its `hits.poly` (2.8 GB; it matches
  the backup's `msieve.dat.deduped.ms` record by record). So rerunning `polyselect ropt`
  in one of them means importing again first.
  Each GPU run waited for `tests/gpu_free.sh` and two quiet minutes. The user's msieve
  matrix build (`-nc1 -nc2 ... all_matbuild=1`, pid 928450), which the user said stops
  before linear algebra, was left out of its check.
- **Job parameters** (the user's, 2026-11-15; the third field is the job's I as
  msieve-s's production runs use it, (log2 of the points per special-q + 1)/2, so the C188
  fixture's `job:32,33,15` with lattice `15,16384` and the C194's `16.5` with `17,32768`;
  qmin is the q range's start; 7 q points as the fixtures):

  | job | `--params` | `--lattice` | `--qband` |
  |---|---|---|---|
  | C156 | job:29,30,14,10000000 | 14,8192 | 10M–25M |
  | C207 | job:33,34,16,80000000 | 16,32768 | 80M–500M |
  | C166 | job:30,31,14,25000000 | 14,8192 | 25M–85M |
  | C170 | job:30,31,14,25000000 | 14,8192 | 25M–105M |
  | C188 | job:32,33,15,50000000 | 15,16384 | 50M–240M |
  | C210 | job:33,34,16.5,95000000 | 17,32768 | 95M–555M |

  The user calls the window "very fuzzy". Test sieving was left out at the user's
  word: the window estimate has worked well enough in msieve-s.
- **Parity of the import** (`analyze.sh`): the deduplicated input against the backup's
  `msieve.dat.deduped.ms`, byte for byte, and the e0 pairs against the CPU run's
  `cado_sopt_unsorted.txt`, pair by pair (`cmp_sopt.py`: CADO's file has a header per
  chunk and numbers each chunk from 0, so only the pairs' lines are compared).
- **Quality** (`score_both.py`): both sides scored by one scorer, under the same job
  parameters and window. CPU side: every distinct polynomial of CADO ropt's output, the
  best 5,000 of msieve -npr's by its own e, and the C210's deep outputs, scored as
  polyselect ropt scores its skew proposals (MurphyE and the window estimate at the best
  skew on the grid), then the 32 best by the window estimate through ropt's final
  validation (`validate_finalists`): each at that skew and at its two skew proposals
  (the best MurphyE skew without the lattice, under the default bounds and under the
  job's), every distinct skew scored with 16,000 angles and 256 lattices of 4,096
  points, the best counting. polyselect's side: every row of its `finalists.poly`
  through the same final validation. That file
  holds about 350 rows (the 32 best breadth and depth rows and every murphy row, each
  with its skew proposals), so one polynomial often appears several times, from breadth,
  depth and murphy and at several skews. `<job>_scores.tsv` ranks both sides together,
  naming each distinct polynomial (skew aside) in its `poly` column and its stage 1 hit
  in its `hit` column: (c5, Y1), which root optimization and translation keep. One hit
  often gives several polynomials that score alike (on the C207, polyselect's first two
  finalists are one polynomial and its translate by 8, rotated again; at skew 6e8 their
  windows agree to seven digits). The summary counts who found the 10 best distinct
  polynomials and the 10 best hits. (The first summaries counted rows, and the first
  five jobs' CPU sides had only the screen skew; all five were rescored. Only the C188's
  CPU best changed, from +0.009% to a tie: its CADO polynomial at its standard skew
  proposal.)

## Conditions

2026-11-15, the RTX 5070 shared with nothing else on the GPU (each step waited for two
quiet minutes). On the CPU: one `ecm` process throughout, and the user's msieve matrix
build (`-t 14`) during the imports until about 12:00. The imports ran at nice 19 with 8
sopt threads; the ropts at nice 19 with 2 GPU workers, 2 ropt threads, 8 sopt and 8
score threads.

| job | import wall | ropt wall |
|---|---:|---:|
| C156 | 221 s | 1,289 s |
| C207 | 679 s | 1,741 s |
| C166 | 488 s | 1,023 s |
| C170 | 457 s | 1,680 s |
| C188 | 1,190 s | 1,746 s |
| C210 | 1,475 s | 1,653 s |

## Results

### Import parity

The first pass of `analyze.sh` (`<job>_import.txt`) compared byte for byte, and every
job "differed" on two format points only:

- `hits.poly` writes each record as n, Y0, Y1, c0..c5 (CADO's order); msieve-s's
  `msieve.dat.deduped.ms` as n, c5..c0, Y1, Y0. Same counts in all six.
- CADO's sopt prints the raw polynomial's statistics in each input block
  (`# # side 1 lognorm ...`); polyselect import, like s23_sopt in msieve-s's driver,
  doesn't (`raw_stats` off). The optimized blocks agreed in all six on the first pass:
  0 of 6,585,774 pairs differ.

`recheck_import.sh` repeats both checks without those differences (`cmp_polys.py`
record by record as {key: value}; `cmp_sopt.py --skip-raw-stats`), into
`<job>_parity.txt`:

All six agree completely: the same polynomials in the same order as
`msieve.dat.deduped.ms`, and every sopt pair, input and optimized, as CADO's.

| job | deduplicated records | sopt pairs | differing |
|---|---:|---:|---:|
| C156 | 360,232 | 360,232 | 0 |
| C207 | 928,022 | 928,022 | 0 |
| C166 | 868,470 | 868,470 | 0 |
| C170 | 777,081 | 777,081 | 0 |
| C188 | 1,617,310 | 1,617,310 | 0 |
| C210 | 2,034,659 | 2,034,659 | 0 |

### Quality

Window estimates (the ranking score); MurphyE under the job's bounds and area alongside.
"Hits" are stage 1 hits, (c5, Y1): polyselect's final rows come from few of them, by
design (`--murphy-seeds 4` and the leading breadth and depth seeds, as msieve-s's
driver), while the CPU side's 32 validated polynomials spread over more.

| job | polyselect best (MurphyE) | CPU best (MurphyE), source | polyselect vs CPU | polyselect final: rows / polynomials / hits | 10 best hits: both / polyselect only / CPU only |
|---|---|---|---:|---|---|
| C156 | 9.62374e7 (7.8281e-8) | 9.62440e7 (7.8287e-8), msieve -npr #170 | −0.007% | 349 / 155 / 7 | 6 / 1 / 3 |
| C207 | 2.113140e9 (5.4016e-9) | 2.113101e9 (5.4017e-9), msieve -npr #1115 | +0.002% | 357 / 152 / 4 | 3 / 1 / 2 (6 hits in all) |
| C166 | 2.498640e8 (5.8837e-8) | 2.498334e8 (5.8837e-8), msieve -npr #3107 | +0.012% | 356 / 157 / 6 | 5 / 1 / 1 (7 hits in all) |
| C170 | 2.291699e8 (3.8621e-8) | 2.291499e8 (3.8622e-8), msieve -npr #144828 | +0.009% | 337 / 154 / 9 | 9 / 0 / 1 |
| C188 | 1.077069e9 (2.2345e-8) | 1.077069e9 (2.2345e-8), CADO ropt #4 | 0.000% | 357 / 154 / 6 | 6 / 0 / 4 |
| C210 | 2.622315e9 (2.7679e-9) | 2.603275e9 (2.7251e-9), CADO ropt #4 | +0.731% | 373 / 155 / 5 | 5 / 0 / 2 (7 hits in all) |

- **C156:** polyselect's winner is CADO ropt's best polynomial exactly (the same window
  to every digit). The one CPU polynomial above it is msieve -npr's rotation of the same
  hit (Y1 76129833153564674789, c5 1260), 0.007% better; polyselect's second finalist
  is a third rotation of it. The CPU-only hits among the 10 best are 5.6–6.7% below the
  best, ones polyselect's breadth search didn't carry to its final.
- **C207:** the best hit is the same on both sides (c5 1441440, Y1
  542766717383289660426527). polyselect's rotation of it beats msieve -npr's by 0.002%
  and CADO ropt's (effort 5; 1.9688e9, CADO's best on this job) by 7.3%. polyselect's
  second hit (1.9715e9) is one the CPU's 32 don't include.
- **C166:** the same best hit on both sides again. polyselect's rotation beats msieve
  -npr's by 0.012% and CADO ropt's best of that hit (2.495664e8, which is also
  polyselect's fourth finalist, to every digit) by 0.12%. CADO's own first choice (by its
  default-bounds MurphyE) is another hit, 3.1% below under the job's parameters.
- **C170:** the same best hit on both sides, polyselect's rotation 0.009% above msieve
  -npr's; the second hit too (polyselect 2.291435e8, msieve 2.291156e8). CADO ropt's best
  polynomial is the fourth hit's, 5.0% below polyselect's best. (msieve's record numbers
  are positions in its file, not ranks.)
- **C188:** a tie: CADO ropt's best polynomial is polyselect's winner itself, the same
  coefficients, and at the same skew (4.619e7, its standard skew proposal) the same
  score. At the screen skew (4.340e7) it scores 0.04% less. msieve -npr's best, a
  rotation of the same hit, is 0.009% below. The four CPU-only hits among the 10 best
  are 3.6% and more below the best.
- **C210** (26,531 CPU candidates: its deep ropt outputs too). polyselect's winner comes
  from the hit with c5 3326400 (Y1 405896913435796395007567). The CPU side root-optimized
  that hit too, deep runs included, but its best rotation scores 2.486229e9 (msieve
  -npr; CADO's deep effort-10 run 2.486220e9), 5.5% below polyselect's 2.622315e9. The
  CPU's best is CADO ropt's first choice by its own MurphyE (1.340e-15 under CADO's
  default bounds Bf 1e7, Bg 5e6, area 1e16), from the hit with c5 24504480, which
  polyselect also has, its rotation 0.07% better. The CPU tools rank rotations by MurphyE
  under those default bounds, far from this job's (Bf 2^34, I 16.5, q from 95M);
  polyselect ranks by the job's window, as msieve-s's GPU driver does. That is the one
  job here where it mattered.

## What it means

- **The import is the CPU pipeline's stage 2, exactly.** On six real jobs (C156 to
  C210, 400k to 2.1M raw hits), the deduplication and every CADO sopt pair agree. The
  GPU port flagged 10 of the 6,585,774 polynomials (0 to 3 a job), which were redone on
  the exact GMP path; those agree too. In the ropts, one refinement cell of one C207
  breadth search (s0249) went to the host path; every other refinement and MurphyE
  stage had none. The effort-50 resopt redid none.
- **The ropt finds what the CPU pipeline finds, and on the C210 more.** On the C156,
  C207, C166, C170 and C188 the best hit is the same on both sides and the scores agree
  to 0.012% (polyselect ahead on three, behind on one by 0.007%, tied on one). The
  window estimate is "very fuzzy" (the user), so these are ties. On the C210, ranking
  by the job's window gave a 0.73% better polynomial than the CPU pipeline's best under
  the same scorer.
- **What polyselect leaves out.** Its final rows come from 4 to 9 hits. Hits only the
  CPU side has, among each job's 10 best, are 3.6% or more below the best, so none came
  close to winning.
- **Not measured:** test sieving (left out at the user's word), and the CPU pipeline's
  wall time (the backups don't record it).

## On the aliquot tracker's scale

The tracker grades submissions on msieve's scale: its bundled skewopt, msieve's MurphyE
at the best skew. `tracker_scores.sh` (output in `tracker_scores.txt`) scores each
polyselect winner the same way. Here they are against the tracker's record for the same
composite (`GET /api/polynomial-records?digits=N`, 2026-11-15) and against the
regression line of `../20261115_as3366/tracker_fit.py` (local fit, ±15 digits):

| job | tracker record | polyselect (skewopt) | the record is | vs the line |
|---|---|---|---|---:|
| C156 (AS2484) | 3.4017e-12 | 3.3228e-12 | msieve -npr #4975 (another hit; 1.45% below polyselect's on the job window) | −8.5% |
| C166 (AS9336) | 9.2693e-13 | 9.2693e-13 | the same polynomial | +6.5% |
| C170 (AS1512) | 4.9341e-13 | 4.8290e-13 | msieve -npr #203400 (the second hit; 0.024% below on the window) | −12.4% |
| C188 (AS660) | 3.8620e-14 | 3.8620e-14 | the same polynomial | −3.6% |
| C207 | none | 2.4355e-15 | (the tracker's best 207-digit record is 2.1555e-15, another number) | +2.7% |
| C210 (AS276) | 1.37765e-15 | 1.37765e-15 | polyselect's winner, submitted 2026-11-15 | −3.2% |

- On two jobs the two scales disagree. The user submitted the polynomial msieve's scale
  ranks higher, by 2.3% (C156) and 2.1% (C170).
- The job window ranks it 1.45% lower on the C156 and the same (−0.024%) on the C170.
- Only test sieving can say which scale is right. The C156 pair is a direct test of
  the window estimate against msieve's MurphyE, beside the C170 pair the plan already
  lists.

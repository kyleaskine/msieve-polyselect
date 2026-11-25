# A C214: stage 2/3 of an msieve-s stage 1 (2026-11-17)

**Input.** `~/msieve-s/msieve.dat.ms` (the user's request; written 2026-11-17 14:38,
1,062,524,751 bytes) with `~/msieve-s/worktodo.ini`.
- N is 214 digits, `2396157892...`, log10 N = 213.38.
- 2,159,081 hits, every one with that N.
- 13 leading coefficients, 360360 × 1..13, 110,148 (1441440) to 244,180 (2162160) hits
  each.
- Read only. msieve-s's outputs are not changed.

**Method.** As for AS3366's C208 (`../20261115_as3366/import.sh`, `ropt.sh`):
- `polyselect import --run-dir runs/c214 --input ~/msieve-s/msieve.dat.ms
  --sopt-threads 8`, after `tests/gpu_free.sh`, started 14:41.
- Then `ropt.sh` here. It waits for the import, two quiet GPU minutes and the GPU
  check, then runs `polyselect ropt` with the C210's job parameters, which the user
  chose for this one: `job:33,34,16.5,95000000`, lattice `17,32768` (I = 17, J = 15),
  q band 95M..555M in 7 points.
- The default funnel, 2 workers. Logs: `runs/c214.import.out`, `runs/c214.ropt.out`,
  `runs/c214.log`.
- The CPU is shared with the user's yafu (8 threads) and three `ecm -pp1` clients.

**Yardstick.** The tracker's records (`../20261115_as3366/tracker_fit.py`) put a
typical best at this size at **8.68e-16** on its scale (skewopt), the line over 150–216
digits. The local fit over the 10 nearest sizes gives 8.18e-16 (sd ×1.12).

**Import:** exit 0 at 15:06:51, after 1,562 s of wall time (`sopt_e0` 1,461 s on the
GPU). 2,074,991 of the 2,159,081 hits are unique.

**Ropt:** exit 0 at 15:38:19, after 1,763 s (started 15:08:56). 2,074,991 inputs, 312
breadth searches. All 336 refinement logs say 0 host fallbacks, and no log line
reports a cell left out.

**Winner:** murphy s0004 (declared). Window **1.769938e9**, MurphyE 1.885562e-9 under
the job's bounds. On the tracker's scale (skewopt) **7.2764e-16**, at skew 1.14e9.
- c5 2162160 (360360 × 6, the coefficient with the most hits); Res(f, g) = N.
- `runs/c214/results/best.poly`.

**Against the yardstick:**
- First pass, placing every record mid-decade: 16% below the line over 150–216 digits
  (8.68e-16) and 11% below the local fit (8.18e-16, sd ×1.12).
- **Refit on the records' own log10 N** (the user: most records are world records, often
  on numbers starting with 1; `../20261115_as3366/` has the refit and its table):
  - 15.0% below the line over 150–216 digits (8.56e-16);
  - **1.9% below the local fit (7.41e-16, 8 records, sd ×1.10), 0.2 sd**.
  - This N starts 2.396…, about twice a 1.0…–1.2… number of the same digits. At −0.063
    a decade, that alone is about 4.5% lower E.
  - The records nearest in size are mostly on high mantissas (C205 4.26…, C206 3.91…,
    C208 5.49…, C210 3.36…).
- The user's read: not bad. By the refit it is on the local line, like the other jobs
  above 200 digits (−3.5% to +8.0%).

**Funnel** (`../20261115_funnel/funnel.py`, `funnel.txt`):
- The winner's hit is e0 rank 3, seed 4, and family 4 is breadth's best.
- Depth and murphy added 1.2% over its breadth score.
- 25 of the 312 breadth searches (8%) kept the size model's full budget under the cell
  cap, and 4 of the 16 depth searches.
- 2 of the 16 deepened families gained 1% or more; the most was +5.0%.
- The 17th family's best breadth score is 0.05% below the 16th's, the last one
  deepened.
- 3 seeds came from e0 ranks 501–1000.

**Each final family's best on both scales** (`skewopt.txt`):

| family | phase | c5 | window | skewopt |
|---|---|---:|---:|---:|
| s0004 | murphy | 2162160 | 1.769938e9 | 7.2764e-16 |
| s0028 | depth | 15855840 | 1.724953e9 | 6.6148e-16 |
| s0005 | depth | 46846800 | 1.724373e9 | 6.5123e-16 |
| s0006 | depth | 45405360 | 1.713839e9 | 6.3186e-16 |
| s0002 | breadth | 125405280 | 1.693857e9 | 6.3186e-16 |
| s0001 | breadth | -54054000 | 1.692054e9 | 6.3401e-16 |
| s0018 | depth | 112432320 | 1.691862e9 | 6.3427e-16 |

- The winner leads on both scales: by 2.6% in the window and 10% on skewopt.
- The c5 column is the final polynomial's. Effort-50 sopt can change it.
- Model ranking only; no test sieving.

**Disk:** `runs/c214/import/e0.txt` (2.5 GB, the effort-0 sopt of every hit) was
deleted at the user's word. `polyselect import` rebuilds it from the kept `hits.poly` in
about 25 min of GPU. `runs/c214` is now 1.2 GB.

## More stage 1: above 2^32, or new coefficients? (plan, 2026-11-20)

The user asked whether to rerun the C208's experiment here (special-q 2^32..2^33 on the
same coefficients) or search new, larger leading coefficients over the full range, to
be run on a rented RTX 5080. CPU-only estimates, from the files here:
- **Coverage.** msieve-s searched every coefficient over 1..2^32 − 1, the clamp:
  hits per unit of work are 1.00 up to the top half-decade (`sq_work_c214.txt`, from
  `../20261115_as3366/sq_work.py`).
- **Work** (special-q roots, `../20261115_as3366/qroots.cpp`):
  - the 13 coefficients over 2^32..2^33: 1,613 million (`qroots_c214_2_32_to_2_33.tsv`),
    0.86 of their pass below 2^32 (1,880 million, `qroots_c214.tsv`);
  - new coefficients 360360 × 14..24 over 1..2^32 − 1: 92–180 million each, 1,367
    million for the 11 (`qroots_c214_new_14_24.tsv`).
  - At the C208's 4,700–5,200 roots/s on the RTX 5070, about 90 h for the band and 76 h
    for the 11 new ones. The C214's own pace wasn't measured.
- **Good hits per hit, by coefficient** (`by_ad.txt`, `by_ad.py`: share of the e0 best
  10,000 over share of hits): 1.27, 1.21, 1.00, 1.11, 0.99, 1.09, 0.91, 1.04, 0.83, 1.04,
  0.69, 1.02, 0.70 for 360360 × 1..13. It falls with a_d, as on the C208 (1.20 → 0.81,
  `by_ad_c208.txt`); here the odd multiples fall faster (×11 0.69, ×13 0.70) than the
  even (×12 1.02).
  - Linear fits put new coefficients at about 0.8–1.0 (even multiples) and 0.2–0.6
    (odd), 0.66 averaged over 14..24 by work.
  - The band above 2^32 was 1.02–1.06 per hit on all nine C208 coefficients, so about
    1.04 on all 13 here, or 1.15 on the best seven by this table (×1, 2, 4, 6, 8, 10,
    12: 933 million roots, about 52 h at the 5070's pace).
- **Does the window disagree with e0 by a_d?** (`ad_resid.txt`, `ad_resid.py`). Each
  seed's best breadth score against a fit on its effort-50 exp_E: the mean residual by
  raw a_d is within about 2 se of zero for every coefficient on both jobs (here −6.2%
  for ×7 and +4.5% for ×9; on the C208 +3.7% for ×9), with no trend in a_d. So the
  window doesn't rescue the large coefficients that e0 rates lower. It is a check
  inside the funnel only (seeds are e0's choices), and the C208's test sieve showed
  that skew effects the scales miss can matter.
- **Plan:** the band 2^32..2^33 on the existing coefficients, best first by
  `by_ad.txt` (a `--coeff-list` runs in file order), stopping where the GPU budget ends.
  New coefficients come out at about 0.6–0.9 of its good-hit rate per GPU hour.
- **What to expect:** on the C208 the 55.7 GPU hours above 2^32 gave a polynomial 1.2%
  cheaper to sieve (`../20261120_as3366_testsieve/`).
- Build: the tree builds clean for sm_89 with CUDA 12.8 and 13.5. With 13.5, ptxas warns
  that the stack size of three sopt/ropt kernels can't be determined statically (not
  stage 1). The user's 5080 is sm_120, the default.

## The band 2^32..2^33 (2026-11-20 to 11-24)

**Stage 1** on the user's rented RTX 5080, `polyselect stage1 --coeff-list` in the order
of `by_ad.txt` (best first) with `--qmin 4294967296 --qmax 8589934592`:
- 11 of the 13 coefficients (×13 and ×11, the two weakest by `by_ad.txt`, were left
  out when the user stopped it after ×9).
- 92 GPU hours at 4,165–4,305 special-q roots/s. The C214's p range is 1.75 times the
  C208's, so each root costs more; the plan's 90 hours for all 13 was low.
- 1,561,353 hits, every collision valid; 1.16e-3 hits per root, the same as below 2^32.
- The box's `hits.log` is kept as `runs/c214_q2/hits.log.tar.zst` (179 MB);
  `../20261115_as3366/union_ms.py` exported its 11 committed units.

**Stage 2/3 on the band alone** (`q2.sh`, into `runs/c214_band`), with the C214's job
parameters and default funnel. A union with `runs/c214`'s corpus would mostly redo that
run (the user), and the window score is comparable: no scoring code has changed since.
- The import took 1,241 s for 1,509,472 unique hits; ropt took about 30 minutes.
- Twice the run was stopped and resumed when the user's linear algebra started.

**Result: the band wins on all three scales.**

| | `runs/c214` (below 2^32) | `runs/c214_band` | change |
|---|---:|---:|---:|
| window | 1.769938e9 | **1.905621e9** | +7.7% |
| MurphyE (job bounds) | 1.885562e-9 | 1.985029e-9 | +5.3% |
| skewopt (tracker) | 7.2764e-16 | **7.8229e-16** at skew 1.88e8 | +7.5% |

- **The winner** is murphy s0001, from a_d 1081080 (×3; c5 −19459440 after effort-50
  sopt).
  - Y1 = 39239 · 139981 · 1732910542835557, so q = 39239 · 139981 = 5,492,714,459
    (1.28 × 2^32).
  - It was the band's e0 rank 1, seed 1 and breadth leader, and depth and murphy didn't
    move it (−0.1%).
  - `runs/c214_band/results/best.poly`.
- **The band's second family**, 1.8051e9, also beats the old winner, by 2.0%. Its third
  is 1.7554e9 (−0.8%).
- **Against the tracker's yardstick** (local fit on the records' own log10 N, 7.41e-16,
  sd ×1.10): +5.6%, 0.6 sd above, where the old winner was −1.9%.
- On the C208, the same band gave +0.47% in the window and a polynomial 1.2% cheaper to
  sieve. Here it gave a much larger gain. Model ranking only; a test sieve decides.

**Disk:**
- `runs/c214_band` is 883 MB (`import/e0.txt` deleted; `polyselect import` rebuilds it
  from `import/hits.poly`).
- The exported `hits.ms` in `build/c214_q2_box` is deleted; `union_ms.py` rebuilds it
  from the archive.

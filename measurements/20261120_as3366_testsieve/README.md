# AS3366's C208: test sieve of the two winners (2026-11-20)

**Why.** The two stage 2/3 runs on this number (`../20261115_as3366/`) disagree by scale:

| | polynomial | window | MurphyE (job bounds) | skewopt |
|---|---|---:|---:|---:|
| union | `runs/as3366_c208_union/results/best.poly` (a_d 1441440 below 2^32, c5 5765760, skew 5.516e8) | 1.804737e9 | **4.522e-9** | **1.8044e-15** |
| last2 | `runs/as3366_c208_last2/results/best.poly` (a_d 2882880 above 2^32, c5 115315200, skew 2.291e8) | **1.813213e9** | 4.361e-9 | 1.6888e-15 |

last2 leads the pipeline's window by 0.47% and trails on the other two scales by 3.6% and
6.4%. The test sieve decides. The user, 2026-11-20: "You can run the test sieves once the
current bench is off the gpu for a minute or two. I'd want 1.35B relations probably for
the c208 with qmax/qmin < 6.5".

**Method** (`run.sh`, log `runs/as3366_testsieve.log`, run directory
`runs/as3366_testsieve`):
- **Waits** until two consecutive minute checks find no `bench` running and
  `tests/gpu_free.sh` passing (the user's tune was on the GPU), checks the GPU once more,
  then runs msieve-s's `stage23_bench/tools/pair_testsieve.py`. That tool freezes the
  siever's binaries (`~/code/cuda-sieve/bench`, bench built 2026-11-20 06:05) into the
  run, and builds each polynomial's factor base. It then sieves matched windows with the
  order rotated, the GPU idle (at most 30%) before each, and checks every relation file.
  Its 95% intervals are clustered by special-q prime.
- **Settings:**
  - lpb 33/34, mfb 64/96, lims 200M/300M, special-q on the algebraic side. These are
    the C208 settings the user authorized in October (msieve-s
    `config/sieve_profiles.json`, `c205_user_20261008`), and the C200's.
  - Region logI 16, J 32768, the 16e region of the C207 job parameters the user gave on
    2026-11-15 (`--lattice 16,32768`).
  - Each polynomial sieves at its file's skew.
- **Windows:** 17 of width 20,000, evenly spaced over q 60M–1.6B, about 1,000 (q, ρ)
  pairs each. The band brackets the user's target. If yield is 20–40 relations a pair
  over 180M–1.2B, a band with qmax/qmin = 6.5 meets 1.35B at roughly 150M–1B to
  250M–1.6B.
- **The target** (`target.py`): yield and time per pair are linear between window
  midpoints, with 1/ln q pairs per unit q, as the tool's own band projection does.
  For each polynomial, it finds:
  - the tightest band, the smallest qmin with 1.35B relations by 6.5 qmin, and its GPU
    days;
  - the least-time start, over a grid of starts, with qend/qmin at most 6.5;
  - from a common qmin, where each reaches 1.35B.

  Relations are raw. Duplicates between the special-q of a full run aren't removed.
  - On synthetic yields, `target.py` agrees with a separate midpoint-rule integration
    (qmin 182.5M for both).

**Run.** The user's tune left the GPU at 07:27. The test sieve started at 07:29:26 and
ended at 08:39:07: 1 h 10 min, of which 3,803 s was sieving.
- 34 windows, 1,253,749 verified relations, 24 duplicates removed.
- Every window started with the GPU idle: 0 busy, the longest wait 2.3 s.
- Engine `334e4819-dirty`, the user's build of 06:05. `bench` didn't apply the user's
  `tuned.txt`: it was tuned at J 16384, so it's the same defaults for both.
- `saved/` holds `pair_testsieve.py --save`'s files (results, manifest, jobs, sources);
  `target.txt` is `target.py`'s output.

**Results.**

Yield per (q, ρ) pair, last2/union, with 95% intervals clustered by special-q prime.
Time per pair is the same for both at every window (ratio 0.988–1.014, unreplicated):

| q0 | last2/union | interval |
|---:|---:|---|
| 60.0M | **1.1433** | [1.1307, 1.1561] |
| 156.2M | **1.0700** | [1.0572, 1.0830] |
| 252.5M | **1.0299** | [1.0163, 1.0436] |
| 348.7M | 1.0056 | [0.9927, 1.0186] |
| 445.0M | 0.9824 | [0.9687, 0.9962] |
| 541.2M | 0.9830 | [0.9684, 0.9977] |
| 637.5M | 0.9827 | [0.9687, 0.9968] |
| 733.7M | 0.9665 | [0.9525, 0.9806] |
| 830.0M – 1.6B (9 windows) | 0.946–0.966 | each about ±0.016 |

The user's target, 1.35B raw relations with qmax/qmin ≤ 6.5 (`target.txt`):

| | tightest band | GPU days | rel/pair at qmin, qmax | ms/pair |
|---|---|---:|---|---:|
| union | 115.4M – 749.9M | 42.12 | 51.4, 35.5 | 114.5–111.8 |
| last2 | 113.7M – 739.2M | **41.62** | 56.7, 34.4 | 115.8–111.5 |

- **Over union's tightest band:** last2 yields **1.0096 [1.0044, 1.0147]** times as
  many relations, and needs **0.988** of union's GPU days. From the same qmin, 115.4M,
  last2 reaches 1.35B at 742.2M (ratio 6.43), against 749.9M.
- **Over the ropt job's band, 80M–500M:** 1.0347 [1.0287, 1.0408].
- **Over the whole sieved range, 60M–1.6B:** 0.9909 [0.9873, 0.9945]. The tool reports
  0.9911 [0.9875, 0.9946] with its own trapezoid weights.
- The least-time start with qmax/qmin ≤ 6.5 is each polynomial's tightest band, to
  within the grid: rel/s falls with q.

**What it means.**
- **last2 is the better polynomial for this job, by about 1% in sieving time.** Its
  lead is large at low q (+14% at 60M, +7% at 156M) and turns at about 350M. Above that,
  union leads by 2–5%. A 1.35B band at ratio 6.5 spends enough of its work below 350M
  for last2 to come out ahead.
- **The scales:** the window (the pipeline's lattice band model at 80M–500M) put last2
  ahead by 0.47%; the test sieve gives +3.5% over that band. The model had the right
  sign and understated the gap, as in all five msieve-s calibration cases (by
  +0.3% to +8.5%). MurphyE under the job's bounds (−3.6%) and skewopt (−6.4%) had the
  wrong sign.
- **The skew effect:** last2's skew (2.29e8) is less than half of union's (5.52e8). The
  shape, a low-skew lead at low q that fades with q, is the one msieve-s found: MurphyE
  overrates skews above about (I/J)·q under lattice sieving. So the skewopt yardstick
  (`../20261115_as3366/`, the tracker's scale) misranks these two.
- **Stage 1 above 2^32:** last2's polynomial came from a hit there (a_d 2882880,
  special-q 2^32..2^33). So the 55.7 GPU hours there gave about 1.2% of the sieving
  time, 0.5 GPU days of 42 at the user's settings. That is about 12 GPU hours saved, for
  55.7 spent.
- These are raw relations. Duplicates between the special-q of a full run aren't
  removed, and the two polynomials' bands are almost the same (ratio 6.50 and 6.43 from
  the same start), so the comparison isn't changed by them.

**Disk.** `runs/as3366_testsieve` is 246 MB: the relation files (193 MB, hashed in
`results.json`), the frozen binaries, logs and rows. Deleted: the two factor bases
`fb/union.m16` and `fb/last2.m16` (491 MB). `fb/*_fbgen.command.json` has the command
that rebuilds each, about a minute on the GPU.

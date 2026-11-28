# AS1464 and AS3270 with a_d 420 alone, past its bound (2026-11-25)

**Why.** The user wanted polynomials for two aliquot composites from the tracker's
`gnfs-candidates` feed (public, fetched 2026-11-25):
- AS1464: C158, index 2480 (`as1464_n.txt`);
- AS3270: C157, index 746 (`as3270_n.txt`).

polylocal's tier for under C159 is multiples of 420 up to 400,000 polynomials. The user
chose to search only a_d 420, with `--no-q-bound`, to about 400,000 polynomials on
November 25. The earlier C148 comparison went to at most 16 times the bound. Here 420
alone goes to 35 and 46 times its bound. The bounded multiple-coefficient controls
finished on November 27. [Earlier C148 comparison](../20261124_q_past_cap/README.md) · [AS1464 and AS3270 controls](../20261126_lambda_replays/README.md#3-as1464-and-as3270-allocation-controls)

**Sizing** (`build/qroots`, `../20261115_as3366/qroots.cpp`).

| | AS1464 (C158) | AS3270 (C157) |
|---|---:|---:|
| 420's size-formula bound | 168,907,918 (5,155,325 roots) | 134,276,071 (3,968,190 roots) |
| calibration, q 3.3e9 to 3.4e9 | 6,404 polys, 2,138,120 roots, 26.8 s | 6,255 polys, 2,088,195 roots, 24.5 s |
| polys per root | 2.995e-3 | 2.995e-3 |
| `--qmax` for 400,000 | 5,960,000,000 (35x the bound) | 6,240,000,000 (46x) |
| roots to it | 133,620,325 | 133,560,465 |

- The calibration ran with `polyselect stage1 --no-q-bound` on the GPU, into
  `build/cal420`.
- The calibration also counted roots up to the usual bounds for other coefficients.

  - AS1464: 840 7.9M, 1260 12.1M, 1680 22.0M, 2100 42.8M, 2520 38.2M;
  - AS3270: 840 25.6M, 1260 14.8M, 1680 12.5M, 2100 18.0M, 2520 10.5M.

**Method** (`run.sh`, its log `run.log`).
- Both runs are `polyselect run`, one after the other, into `runs/as1464_420` and
  `runs/as3270_420`.
- Each has `--coeff-list coeffs.txt` (420), `--no-q-bound --qmax` from the table and
  the user's C156 job parameters: `--params job:29,30,14,10000000 --lattice 14,8192
  --qband 10000000,25000000,7`. The funnel is the default, as for the C148.
- Each run waits for two quiet minutes and `tests/gpu_free.sh`. A watchdog stops it if
  CUDA linear algebra starts or `STOP` exists here; rerunning `run.sh` resumes.
- The user's msieve matrix build (`all_matbuild=1`, CPU only) was running beside it.
- The best polynomial of each run is for the user to submit; nothing is submitted from here.

**Results** (14:58–17:05; the RTX 5070 otherwise idle; one run each).

| | AS1464 (C158) | AS3270 (C157) |
|---|---:|---:|
| polynomials (predicted) | 395,375 (400,193) | 396,945 (400,014) |
| polys per root | 2.959e-3 | 2.972e-3 |
| stage 1 | 1,719 s, 77,700 roots/s | 1,600 s, 83,500 roots/s |
| rejected collisions | 0 | 0 |
| unique, into the e0 | 361,124 | 364,015 |
| whole run | 3,762 s | 3,727 s |
| winner | murphy s0017 (standard skew proposal) | murphy s0002 (declared) |
| window, MurphyE | 7.954e7, 6.396e-08 | 9.386e7, 7.632e-08 |
| tracker's E (skewopt) | 2.461e-12 at skew 1.347e7 | 3.188e-12 at skew 1.163e7 |
| records' line at log10 N | 2.695e-12 (157.567): 0.913 | 3.263e-12 (156.154): 0.977 |
| winner's special-q | 2,430,746,323 (14x the bound) | 5,170,743,223 (39x) |

- "Records' line" is `../20261115_as3366/tracker_fit.py`'s local fit on the records' own
  log10 N. Those records are mostly world records, scattered about x1.05 around the line.
- Each winner's special-q comes from its stage 1 hit (the hit with its Y1, which
  translation, rotation and the multiplier keep), with Y1 = p1·p2·q and p1, p2 in the
  coefficient's p range.
  - AS1464's Y1 splits one way: 1,503,899 · 1,535,857 · (19·5807·22031).
  - AS3270's splits two ways, and one of them has q = 9.6e9, past the window. The other
    is 1,118,569 · 1,373,633 · (233·1091·20341).
- AS1464's winner has c5 = −2100: it is a 420 hit, and size optimization returns
  a·f(x+k) + r(x)·g(x+k), here with a = −5.

**What it means.**
- **Stage 1 past the bound works as below it, at 35x and 46x too.** Every collision was
  valid, and polys per root at depth matched the calibration within 1.2%. So `--qmax` can
  be sized ahead from qroots and a 25-second window.
- **Both winners come from far past the bound,** at 14x and 39x. That is expected rather
  than evidence: 96% and 97% of the roots searched were past it.
- **Against the records,** AS3270's winner is 2.3% below the line and AS1464's 8.7% below.
  Both are within the records' scatter of world records.
- **Allocation controls, November 27.** Relative to the 420-only winners here, bounded
  multiples of 420 scored 3.37% higher on AS1464 and 3.96% lower on AS3270 in the
  lattice model. Finishing the last coefficient gave the controls 10.7% and 24.9%
  more written hits, respectively. The full sieve totals below belong to the 420-only
  winners. [Control runs and budget comparison](../20261126_lambda_replays/README.md#3-as1464-and-as3270-allocation-controls)

**Disk.** The two run directories were trimmed (each `DELETED.txt`) from 712 MB to 55 MB
each. `stage1/hits.ms` is kept as `hits.ms.xz`, which matches `summary.json`'s sha256
uncompressed, so the hits can be pooled with those from the default arm. `build/cal420` (the
calibration runs) was deleted; `polyselect stage1` reruns it in 25 s each.

## Sieve totals on 2026-11-26

Both sieves on the RTX 5070 used `logI=14`, `J=8192` and started at q=10M.
The first chunk targeted 74M raw relations for the C157 and 75M for the C158.
Each second chunk targeted an additional 5M, starting at q=24M for the C157 and
q=27.6M for the C158. Active sieve time sums the two sessions' logged elapsed times.

| Job | First chunk (raw relations / elapsed) | Second chunk (raw relations / elapsed) | Total raw relations | Active sieve time |
|---|---:|---:|---:|---:|
| AS3270-746 (C157) | 74,118,588 / 2h 34m 40s | 5,056,648 / 12m 45s | 79,175,236 | 2h 47m 25s |
| AS1464-2480 (C158) | 75,074,176 / 3h 17m 08s | 5,053,049 / 14m 48s | 80,127,225 | 3h 31m 56s |

The figures come from the two `band end` records in each job's `sieve.runlog`
under `~/code/cuda-sieve/work/`, using cuda-sieve build `334e4819-dirty`.

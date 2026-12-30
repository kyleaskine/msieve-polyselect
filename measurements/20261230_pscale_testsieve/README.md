# Test-sieve validation of `m48_s6.0` vs `m64_s2.4` on C170 and C208

**Status: complete.** Real GPU test sieving (`~/code/cuda-sieve/bench/testsieve.sh`) confirms the `20261227_pscale_sweep` model win on **C208** by **+22.4% more relations over `[80M, 500M)`** (`7.92e8` vs `6.47e8`, **−18.4% sieve time**: `8.18` vs `10.03` GPU days to 400M relations, matching the `+22.8%` band-model prediction to 0.4%) and confirms a modest **+0.6% yield win** (4 of 5 `q` points) on **C170** with zero rational-side norm pathology from smaller `Y1`.

## Conditions and method

- **Hardware:** RTX 5070 (`sm_120`, CUDA 13.5, WSL2). Every GPU run gated with `tests/gpu_free.sh` (`all_matbuild=1` CPU matrix build running in background on host; GPU utilization 0% at launch).
- **Binary:** Production `build/polyselect` using the new `--p-max-mult` / `--p-scale` CLI flags (`--p-max-mult 64 --p-scale 2.4` vs `--p-max-mult 48 --p-scale 6.0`).
- **Pipeline (equal Stage 1 GPU time budget per target):**
  1. Run `polyselect stage1` on fixed multi-coefficient + `q` windows:
     - **C170** (`runs/backups/c170`): 4 leading coefficients `15120, 30240, 45360, 60480`, `q ∈ [100M, 140M]`.
     - **C208** (`runs/as3366_c208`): 2 leading coefficients `360360, 720720`, `q ∈ [1.00e9, 1.05e9]`.
  2. Uniformly subsample the slower arm's `hits.ms` to the faster arm's Stage 1 wall time (`169.6 s` on C170, `302.9 s` on C208).
  3. Run identical `polyselect import --policy canonical-v1` + `polyselect ropt` (`--extract 400 --resopt-effort 50 --seeds 64 --budget 0.5 --depth-seeds 8 --murphy-seeds 4 --rerank 2048 --keep 64 --score-top 16 --finalists 16`) on both equal-time pools.
  4. Sieve both winners (`results/best.poly`) under **one fixed set of siever parameters** per target (no `--auto` per arm, matching `measurements/20261223_murphye_elasticity/`):
     - **C170:** `rlim=28M, alim=40M, lpbr=30, lpba=31, mfbr=58, mfba=62`, `logI=14, J=8192`, `--region 14`, band `[25M, 105M)`, 5 points × `width=50000`.
     - **C208:** `rlim=200M, alim=300M, lpbr=33, lpba=34, mfbr=64, mfba=96`, `logI=16, J=32768` (matching `runs/as3366_testsieve/manifest.json`), band `[80M, 500M)`, 5 points × `width=10000`, target `400M` relations.

---

## 1. Stage 1 + 64-seed `ropt` summary (equal Stage 1 GPU time)

| target | arm | Stage 1 s | total polys → eq-time | breadth `top5` | breadth `top10` | `top10` MurphyE | final winner (window / MurphyE) |
|---|---|---:|---:|---:|---:|---:|---|
| C170 | `m64_s2.4` | 169.6 | 23,723 → 23,723 | 177.35M | 168.78M | `3.001e-8` | `195.10M` / `3.475e-8` (5 rroots) |
| C170 | **`m48_s6.0`** | 203.1 | 103,671 → 86,571 | **189.35M (+6.8%)** | **180.10M (+6.7%)** | **`3.204e-8` (+6.8%)** | **`203.70M` (+4.4%) / `3.667e-8` (+5.5%, 3 rroots)** |
| C208 | `m64_s2.4` | 302.9 | 3,325 → 3,325 | 1.179B | 1.130B | `2.712e-9` | `1.236B` / `3.017e-9` (5 rroots) |
| C208 | **`m48_s6.0`** | 343.9 | 13,531 → 11,918 | **1.266B (+7.4%)** | **1.215B (+7.5%)** | **`2.907e-9` (+7.2%)** | **`1.517B` (+22.8%) / `3.615e-9` (+19.8%, 3 rroots)** |

---

## 2. Real GPU test-sieve results (`cuda-sieve/bench/testsieve.sh`)

### C208 (`[80M, 500M)`, `logI=16, J=32768`, 400M relation target)

| `q0` | `m64_s2.4` rel/pair | `m48_s6.0` rel/pair | ratio | `m64_s2.4` ms/pair | `m48_s6.0` ms/pair |
|---:|---:|---:|---:|---:|---:|
| 80M | 41.76 | **48.44** | **1.160×** | 72.58 | 74.06 |
| 185M | 32.13 | **38.87** | **1.210×** | 71.88 | 72.25 |
| 290M | 28.14 | **35.37** | **1.257×** | 71.59 | 72.14 |
| 395M | 25.42 | **32.22** | **1.268×** | 73.50 | 71.30 |
| 500M | 24.01 | **29.27** | **1.219×** | 113.61* | 70.94 |

*\*Pt 5 of `m64_s2.4` dipped to 177 W (`113.6 ms/pair` vs ~72 ms at 248 W on pts 1–4); pts 1–4 are clean (~245–249 W) and confirm identical cost per special-q (~72 ms/pair on both arms).*

- **Projected relations over `[80M, 500M)`:** `m64_s2.4` = `6.47e+08`, **`m48_s6.0` = `7.92e+08` (+22.4%)** — agreeing with the lattice-band model's `+22.8%` prediction to 0.4%.
- **Target 400M relations:** `m64_s2.4` reaches 400M at `q = 308.5M` (**10.03 GPU days**, `1650.8 rel/kJ`); **`m48_s6.0` reaches 400M at `q = 263.2M` (8.18 GPU days, `2053.6 rel/kJ`) — 18.4% less sieve time (1.85 RTX 5070 days saved) at identical 302.9 s Stage 1 GPU time.**
- **Norm check:** `m48_s6.0` has smaller algebraic norms (`med 249.2`, `p99 252.1` vs `249.5 / 254.3` bits) and slightly smaller rational norms (`med 150.8` vs `151.6` bits) despite 2.8× smaller `Y1`.

### C170 (`[25M, 105M)`, `logI=14, J=8192`)

| `q0` | `m64_s2.4` rel/pair | `m48_s6.0` rel/pair | ratio |
|---:|---:|---:|---:|
| 25M | 23.96 | **24.04** | 1.003× |
| 45M | **19.63** | 19.42 | 0.989× |
| 65M | 17.31 | **17.65** | 1.020× |
| 85M | 15.95 | **16.18** | 1.014× |
| 105M | 14.90 | **15.05** | 1.010× |

- **Projected relations over `[25M, 105M)`:** `m64_s2.4` = `8.11e+07`, **`m48_s6.0` = `8.16e+07` (+0.6%, winning 4 of 5 `q` points)**. (GPU power fluctuated 118–232 W during C170 sieving due to host CPU load, so `rel/pair` is the clean deterministic signal; algebraic norm median dropped `214.8 → 213.1` bits and rational norm was identical at `125.3` vs `125.5` bits despite 18× smaller `Y1`.)
- Consistent with `measurements/20261223_murphye_elasticity/`: inside a 5% band-model margin on a single-pair draw (especially 3 vs 5 real roots), real sieve yield can differ by a few percent from MurphyE, while across the 65-seed pool `m48_s6.0` sits **+6.7–6.8%** higher (`top5`, `top10`, `top10 MurphyE`).

## Practical takeaway for `polyselect-defaults.json`

- **Verified by real sieving:** `m48_s6.0` delivers genuinely faster-sieving polynomials per Stage 1 GPU-hour with zero rational-side or norm pathology.
- **Important `num_polys` coupling:** Because `polyselect-defaults.json` stops Stage 1 at a fixed `num_polys` target (not a fixed time), turning on `"p_max_mult": 48, "p_scale": 6.0` on a tier without adjusting `num_polys` stops Stage 1 ~3.5× sooner at lower per-hit quality. To convert `m48_s6.0` into faster runs at equal/better quality, raise `num_polys` by ~2× (roughly **~1.7× faster Stage 1** for equal/better finalists), or pair with M8 early stopping once implemented.
- **Defaults remain `64 / 2.4`** (`polyselect-defaults.json` unchanged); `--p-max-mult` / `--p-scale` and optional per-tier `"p_max_mult"` / `"p_scale"` keys are ready to enable whenever desired.

## Files and cleanup

- Kept here: `run_testsieve.sh`, `c170_m64_s2.4.testsieve.out`, `c170_m48_s6.0.testsieve.out`, `c208_m64_s2.4.testsieve.out`, `c208_m48_s6.0.testsieve.out`.
- Deleted after write-up: `build/pscale_testsieve/` (regenerable via `sh measurements/20261230_pscale_testsieve/run_testsieve.sh c170|c208`).

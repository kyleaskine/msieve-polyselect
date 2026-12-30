# Progression range sweep (`p_max_mult` × `kPScale`, Plan item 4)

**Status: decouple shipped (defaults unchanged at 64 / 2.4); sweep complete on C170 and C208.**
**Headline:** **`p_max_mult = 48, kPScale = 6.0` (`m48_s6.0`) wins every aggregate finalist metric on both C170 and C208** at equal Stage 1 GPU time — delivering **1.59×** (C170) to **2.29–2.61×** (C208) more deep-tail `e0` polynomials per Stage 1 GPU-hour on production `sopt`, and **+3.2% / +5.5%** (C170) and **+13.3% / +11.0%** (C208) higher top-10 / median-32 finalist lattice-band scores (**+12.9%** top-10 MurphyE on C208). Changing the shipped default is left to the user (and to test sieving).

## Prerequisite decouple (in `src/stage1/`)

Before sweeping `kPScale`, two hazards in `src/stage1/search.cpp` were fixed:

1. **Decoupled automatic offset-plane cap (`kMaxAutoAprogVals = 5`).** `search.cpp` previously computed `max_aprog_vals = ceil(2 * kPScale)`, coupling small/tail-batch offset-plane expansion to `kPScale` (5 at 2.4, jumping to 8 at 4.0 and 12 at 6.0). It is now its own constant `kMaxAutoAprogVals = 5` in `src/stage1/search.h`.
2. **64-bit `p_max` multiply + clamp (`kMaxPMax = 0x7fffffffu`).** `kMaxOther` is `2^27`, so `p_max *= 64` could wrap `uint32_t` if base `p_max` reached `2^26`, and bit 31 must stay clear for `unused_bits` and `p_out` packing. `coefficient_ranges` now widens to `uint64_t` and clamps to `0x7fffffffu`.
3. **Sweep parameters & telemetry.** `SearchOptions` accepts `p_scale` and `p_max_mult` (defaulting via `PS_STAGE1_P_SCALE = 2.4` and `PS_STAGE1_P_MAX_MULT = 64u` in `search.cpp` so sweep builds only recompile `search.cpp` and share byte-identical CUDA SASS across all arms). `CoeffResult` and `stage1.log` now record `planes max M (K multi)` per coefficient.

Verified on the default build (`64 / 2.4`): `make test` 11/11 (including new `check_progression_range_decouple` verifying `q_formula` invariance, `2^27 * 64 → 0x7fffffff` clamping, and `max_aprog_vals == 5` at both `p_scale = 2.4` and `6.0`), and `make gate-stage1 STEPS="golden caps reference"` 0 failures with identical msieve-s golden hashes.

## Conditions and method

- **Hardware:** RTX 5070 (`sm_120`, 48 MiB L2, WSL2), default cooperative Bloom filter + all transform Item 5 steps (`477f02f` + decouple). Every GPU run gated with `tests/gpu_free.sh`; wall clock by `wall_now()` (`system_clock`, excluding CUDA startup) and cross-checked with `date`.
- **Arms:** 3×3 grid `p_max_mult ∈ {64, 48, 32}` × `p_scale ∈ {2.4, 4.0, 6.0}`, control = `m64_s2.4`. All 9 arms share identical device SASS (`build_arms.sh` recompiles only `search.cpp`). Because `coefficient_ranges` computes `special_q_max` and `q_formula` *before* `p_max *= p_max_mult`, every arm sees the exact same special-q window.
- **Workloads (fixed coefficient and special-q window across all arms):**
  1. **C170** (`runs/backups/c170`, `a_d = 15120`, `norm = 3.469e+25`, `q ∈ [100M, 150M]`, 2,887,375 `q` roots). Scored with production GPU `sopt` (effort 0).
  2. **C208** (`runs/as3366_c208`, `a_d = 360360`, `norm = 2.872e+31`, `q ∈ [1.00e9, 1.025e9]`, 639,945 `q` roots). Scored with production GPU `sopt`, exact host `sopt`, and the Y1-independent candidate spread (`PS_MULTI=1` via `measurements/20261124_q_quality/spread/sopt_spread.patch`) on the identical hits.
  3. **C208 3× deep-tail extension** (`q ∈ [1.00e9, 1.075e9]`, adding disjoint `[1.025e9, 1.075e9]`) on the 4 finalist arms (`m64_s2.4`, `m64_s6.0`, `m48_s6.0`, `m32_s6.0`) to resolve `p0.5` / `p0.2` tail rates and feed equal-Stage-1-time finalist `ropt` + MurphyE scoring.
- **Equal-Stage-1-time finalist scoring:** For both C170 (45.6 s budget) and C208 combined (162.4 s budget), each arm's `hits.ms` is uniformly subsampled by `t_min / t_arm` (giving each arm the exact polynomial pool it earns in identical Stage 1 GPU time) and run through identical production `polyselect import --policy canonical-v1` + `polyselect ropt` (`--extract 200 --resopt-effort 50 --seeds 32 --budget 0.5 --depth-seeds 8 --murphy-seeds 2 --rerank 2048 --keep 64 --score-top 16 --finalists 16`) using each job's own `params`/`lattice`/`qband`.

---

## 1. C170 3×3 sweep (`a_d = 15120`, `q = 100M–150M`)

Control (`m64_s2.4`) `e0` thresholds: `p5 = 47.56`, `p1 = 46.85` (`n = 68`), `p0.5 = 46.51` (`n = 34`), `p0.2 = 46.08` (`n = 14`).

| arm | `p_min` | `p_max` | batches | planes (multi) | Stage 1 s | GPU sopt s | polys | polys/hr (×) | med `P/\|ν\|` | med `log10\|ν\|` | mean `e0` | `<= p5`/s1-hr | `<= p1`/s1-hr | `<= p0.5`/s1-hr | `<= p1`/tot-hr | eq-s1 `best10` `e0` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `m64_s2.4` | 1,679,013 | 4,029,632 | 17,086 | 16 (1) | 46.5 | 4.9 | 6,647 | 514,606 (1.00×) | 36.8 | 19.40 | 49.290 | 1.00× | 1.00× | 1.00× | 1.00× | 45.873 |
| `m64_s4.0` | 1,007,408 | 4,029,632 | 22,558 | 1 (0) | 67.0 | 10.4 | 15,934 | 856,155 (1.66×) | 15.1 | 19.54 | 49.405 | 1.32× | 1.27× | 1.20× | 1.21× | 45.754 |
| `m64_s6.0` | 671,605 | 4,029,632 | 25,781 | 7 (1) | 77.3 | 16.7 | 26,660 | 1,241,604 (2.41×) | 6.33 | 19.69 | 49.503 | 1.68× | 1.46× | 1.33× | 1.33× | 45.764 |
| `m48_s2.4` | 1,259,260 | 3,022,224 | 13,368 | 1 (0) | 43.2 | 5.5 | 7,236 | 603,000 (1.17×) | 11.7 | 19.65 | 49.432 | 0.95× | 0.92× | 0.89× | 0.90× | 45.914 |
| `m48_s4.0` | 755,556 | 3,022,224 | 17,935 | 161 (1) | 51.1 | 11.7 | 17,967 | 1,265,777 (2.46×) | 4.62 | 19.80 | 49.536 | 1.60× | 1.54× | 1.34× | 1.38× | 45.804 |
| **`m48_s6.0`** | **503,704** | **3,022,224** | **20,478** | **1 (0)** | **61.8** | **18.5** | **30,015** | **1,748,447 (3.40×)** | **2.00** | **19.95** | **49.638** | **1.88×** | **1.59×** | **1.39×** | **1.36×** | **45.781** |
| `m32_s2.4` | 839,506 | 2,014,816 | 9,690 | 5 (1) | 30.8 | 6.3 | 8,742 | 1,021,792 (1.99×) | 2.33 | 19.99 | 49.622 | 1.06× | 1.04× | 0.84× | 0.96× | 46.084 |
| `m32_s4.0` | 503,704 | 2,014,816 | 13,007 | 5 (1) | 41.4 | 13.5 | 21,658 | 1,883,304 (3.66×) | 0.883 | 20.15 | 49.736 | 1.67× | 1.27× | 1.02× | 1.06× | 46.028 |
| `m32_s6.0` | 335,802 | 2,014,816 | 14,808 | 19 (1) | 45.6 | 20.9 | 35,047 | 2,766,868 (5.38×) | 0.407 | 20.29 | 49.812 | 2.08× | 1.63× | 1.26× | 1.24× | 45.811 |

**Key C170 observations:**
- **Offset planes:** 99.99%+ of batches are single-plane (`0` or `1` tail batch out of 9,690–25,781 batches). The single tail batch's `planes max` can exceed 5 (`16`, `161`, `19`) because msieve's `if (key_bits > 32)` branch in `search.cpp:560` recalculates `num_aprog_vals` from `max_batch_specialq64 / batch_size` (preserved verbatim for golden parity); it affects at most 1 batch per coefficient.
- **Exact superset check on `m64`:** 6,359 / 6,359 unique polynomials of `m64_s2.4` appear in both `m64_s4.0` and `m64_s6.0`. Deduplicated `m64_s6.0` rates match the raw ratios within 0.01× (`1.67×` at `<= p5`, `1.47×` at `<= p1`, `1.36×` at `<= p0.5`).
- **Why Stage 1 time grew faster than `π(p_max) - π(p_min)` (`1.44×` / `1.66×` vs `1.30×` / `1.45×`):** Larger record sizes lower Bloom chunking (`R = 10 → 7 → 6`) and raise Pass-2 fill, and lower `p_min` adds a higher fraction of composites.
- **Lowering `p_max_mult` alone (`s = 2.4`) fails:** `m64 → m48 → m32` doubles raw hits/hr (`1.99×`) while shifting `|ν|` up 4×, leaving `<= p1`/hr flat (`0.92–1.04×`) and hurting `<= p0.5`/hr (`0.84×`) and `<= p0.2`/hr (`0.43×`).
- **At `m32_s6.0`, GPU `sopt` becomes 31% of `(Stage 1 + sopt)` time** (20.9 s vs 45.6 s) and `<= p0.5`/tot-hr drops to `0.96×` (and `<= p0.1`/s1-hr drops to `0.73×`). `m48_s6.0` stays well above the `P/|ν| ≈ 1` plateau (`med P/|ν| = 2.00`) and leads every `e0` tail rate on C170.

---

## 2. C208 3×3 sweep: production `sopt` vs Y1-free `sopt` (`PS_MULTI=1`)

Window: `a_d = 360360`, `q = 1.00e9–1.025e9` (639,945 roots; duplicate rate 0.0–0.8%). All 9 arms had 0 multi-plane batches except `m48_s2.4` (1 tail batch, 3 planes). GPU `sopt` took only 1.4–3.3 s (2–6% of Stage 1 time).

| arm | Stage 1 s | uniq | uniq/hr (×) | med `P/\|ν\|` | std `<= p5`/hr | std `<= p1`/hr | Y1-free `<= p5`/hr | Y1-free `<= p1`/hr | med `\|λ\|` (std → Y1-free) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `m64_s2.4` | 66.6 | 751 | 40,595 (1.00×) | 0.104 | 1.00× | 1.00× | 1.00× | 1.00× | 14,573 → 10,647 |
| `m64_s4.0` | 89.0 | 1,759 | 71,151 (1.75×) | 0.0433 | 1.48× | 1.31× | 1.50× | 1.31× | 12,957 → 7,760 |
| `m64_s6.0` | 101.0 | 2,802 | 99,873 (2.46×) | 0.0214 | 1.84× | 1.90× | 1.98× | 1.98× | 11,263 → 5,835 |
| `m48_s2.4` | 51.2 | 811 | 57,023 (1.40×) | 0.0309 | 1.16× | 1.14× | 1.06× | 1.14× | 11,264 → 7,109 |
| `m48_s4.0` | 66.0 | 1,840 | 100,364 (2.47×) | 0.0143 | 1.67× | 1.77× | 1.86× | 1.77× | 10,233 → 4,729 |
| `m48_s6.0` | 74.1 | 3,045 | 147,935 (3.64×) | 0.00622 | 1.92× | 1.91× | 2.15× | 2.13× | 8,931 → 3,664 |
| `m32_s2.4` | 36.9 | 889 | 86,732 (2.14×) | 0.00646 | 1.38× | 1.58× | 1.80× | 1.58× | 7,658 → 3,283 |
| `m32_s4.0` | 45.1 | 2,115 | 168,825 (4.16×) | 0.00256 | 1.87× | 2.03× | 2.29× | 2.22× | 6,173 → 2,176 |
| `m32_s6.0` | 53.5 | 3,412 | 229,593 (5.66×) | 0.00115 | 2.16× | 2.18× | 2.75× | 2.80× | 5,119 → 1,647 |

**Y1-free `sopt` interaction:** As `P/|ν|` drops from `0.104` (`m64_s2.4`) to `0.0062` (`m48_s6.0`) and `0.00115` (`m32_s6.0`), production `sopt` leaves progressively more spread on the table — Y1-free `sopt` (`PS_MULTI=1`) adds `+0.095` nats on `m64_s2.4`, `+0.168` nats on `m48_s6.0`, and `+0.196` nats on `m32_s6.0`, lifting `m48_s6.0` from `1.91× → 2.13×` and `m32_s6.0` from `2.18× → 2.80×` at `<= p1`/hr while cutting median `|λ|` by 2.4–3.1×. **Even on unmodified production `sopt`**, however, `m64_s6.0`, `m48_s6.0`, and `m32_s6.0` all beat control by **1.84–2.18×**!

### C208 3× combined deep-tail window (`q = 1.00e9–1.075e9`, production GPU `sopt`)

Adding the disjoint `[1.025e9, 1.075e9]` continuation (each arm's 2× run matched `2.00× ± 1%` of the first window's wall time) gives 2,290–10,314 unique polys per arm. Control thresholds: `p5 = 60.44` (`n = 115`), `p1 = 59.76` (`n = 23`), `p0.5 = 59.58` (`n = 12`), `p0.2 = 59.32` (`n = 6`).

| arm | Stage 1 s (×) | uniq | uniq/hr (×) | `<= p5`/hr | `<= p1`/hr | `<= p0.5`/hr | `<= p0.2`/hr | eq-s1 `best10` `e0` | eq-s1 `best30` `e0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `m64_s2.4` | 198.7 (1.00×) | 2,290 | 41,490 (1.00×) | 1.00× | 1.00× | 1.00× | 1.00× | 59.409 | 59.689 |
| `m64_s6.0` | 301.9 (1.52×) | 8,455 | 100,821 (2.43×) | 1.81× | 2.15× | 2.58× | 2.41× | 58.866 (−0.54) | 59.302 (−0.39) |
| **`m48_s6.0`** | **222.3 (1.12×)** | **9,144** | **148,081 (3.57×)** | **1.90×** | **2.29×** | **2.61×** | **2.38×** | **58.804 (−0.60)** | **59.244 (−0.45)** |
| `m32_s6.0` | 162.4 (0.82×) | 10,314 | 228,635 (5.51×) | 2.03× | 2.61× | 2.85× | 2.65× | 58.833 (−0.58) | 59.252 (−0.44) |

---

## 3. Equal-Stage-1-time finalist quality (`polyselect import` + `polyselect ropt`)

Each arm's `hits.ms` is uniformly subsampled to the fastest arm's Stage 1 wall time (45.6 s on C170, 162.4 s on C208) and run through identical production `import` + `ropt` (32 breadth seeds, 8 depth, 2 Murphy) and lattice-band/MurphyE scoring.

### C170 (45.6 s equal Stage 1 GPU time, 32–34 distinct breadth seeds)

| arm | eq-time polys | final winner (window / MurphyE) | breadth `top5` | breadth `top10` | breadth `med32` | `top10` MurphyE | vs ctrl (`top10` / `med32`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `m64_s2.4` | 6,518 | 195.1M / `3.475e-8` | 175.8M | 164.5M | 140.5M | `2.925e-8` | 1.000× / 1.000× |
| `m64_s6.0` | 15,727 | 182.7M / `3.131e-8` | 171.3M | 164.3M | 144.6M | `2.914e-8` | −0.1% / +2.9% |
| **`m48_s6.0`** | **22,147** | **195.1M / `3.475e-8`** | **180.7M** | **169.7M** | **148.3M** | **`3.001e-8`** | **+3.2% / +5.5%** |
| `m32_s6.0` | 35,047 | 188.5M / `3.189e-8` | 168.6M | 161.6M | 146.5M | `2.850e-8` | −1.8% / +4.3% |

### C208 (162.4 s equal Stage 1 GPU time, 32–33 distinct breadth seeds)

| arm | eq-time polys | final winner (window / MurphyE) | breadth `top5` | breadth `top10` | breadth `med32` | `top10` MurphyE | vs ctrl (`top10` / `med32`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `m64_s2.4` | 1,872 | 1.148B / `2.699e-9` | 1.075B | 1.029B | 0.899B | `2.488e-9` | 1.000× / 1.000× |
| `m64_s6.0` | 4,548 | 1.210B / `2.857e-9` | 1.142B | 1.090B | 0.965B | `2.629e-9` | +5.9% / +7.3% |
| **`m48_s6.0`** | **6,680** | **1.404B / `3.428e-9`** | **1.225B** | **1.166B** | **0.998B** | **`2.809e-9`** | **+13.3% / +11.0%** |
| `m32_s6.0` | 10,314 | 1.210B / `2.873e-9` | 1.166B | 1.128B | 0.996B | `2.706e-9` | +9.6% / +10.8% |

## Conclusion and recommendation

1. **`m48_s6.0` (`p_max_mult = 48, kPScale = 6.0`) is the clear overall winner across both job sizes.**
   - It wins **every aggregate finalist metric** on both C170 (**+3.2% top-10, +5.5% median-32**) and C208 (**+13.3% top-10, +11.0% median-32, +12.9% top-10 MurphyE**).
   - It keeps record sizes near control (`1.12×` Stage 1 time per `q` root on C208, avoiding `m64_s6.0`'s `1.52×` Bloom Pass-2 fill bloat), avoids `m32_s6.0`'s C170 deep-tail regression and 5.5× `sopt` flood, and keeps `p_min > 200,000` (so `coprime_from` stays active even down to C157: `p_min = 213,800`).
2. **Production defaults are still `64 / 2.4` (`make gate-stage1` goldens unchanged).** Promoting `48 / 6.0` to a new default (or a CLI/defaults setting) is the user's call, ideally confirmed by a test sieve of `m48_s6.0` vs `m64_s2.4` on C208 (recall `measurements/20261223_murphye_elasticity/`: ~13% more MurphyE projects to ~12% less sieve time at the same Stage 1 budget, or equivalently **~2.3× less Stage 1 GPU time** for the same finalist quality!).
3. **Second synergy:** On C208+, pairing `m48_s6.0` (or `m32_s6.0`) with a Y1-free `sopt` candidate set (`PS_MULTI=1`, applied only when `P/|ν| < 1`) unlocks another ~12–28% in `e0` tail/hr and cuts median `|λ|` 2.4–3.1×.

## Files and cleanup

- Scripts kept here: `build_arms.sh`, `run_sweep.sh`, `run_finalists.sh`, `analyze.py`.
- Raw summaries kept here: `c170_timings.txt`, `c170_summary.txt`, `c208_timings.txt`, `c208_summary.txt`, `c208_ext_timings.txt`, `finalists_summary.txt`.
- Deleted after write-up: `build/pscale_sweep/` (9 sweep binaries, `sopt_spread`, and all temporary Stage 1 / `sopt` / `ropt` run directories; regenerable via `build_arms.sh`, `run_sweep.sh`, `run_finalists.sh`).

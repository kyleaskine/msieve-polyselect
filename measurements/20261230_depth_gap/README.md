# Funnel sizing, `murphy_rerank` at C149–C214, C137 `m48_s6.0`, and `--depth-gap` (2026-12-30)

Three validation checks run on the RTX 5070 (gated with `tests/gpu_free.sh`) plus retrospective CPU audits across 24 saved runs (`C134–C214`) to ground the retune of `polyselect-defaults.json` and the `--depth-gap` depth cutoff.

## Conditions

- **Hardware:** RTX 5070 (`sm_120`, 12 GiB), CUDA 13.5, GPU idle gate before every GPU job (`tests/gpu_free.sh`).
- **Build:** `build/polyselect` on top of the 2026-12-30 CLI/progression commit.
- **Inputs:**
  - Saved depth pools (`depth/*.pool`, `checkpoints/murphy/*.json`, `murphy/*.poly`) from `runs/c149-6e4bf5ac6fa32cb0`, `runs/c164-a79caad4d3406c52`, `runs/c177-6b166ea6147c6257`, `runs/as3366_c208`, and `runs/c214` (20 Murphy families in all).
  - Saved C137 composite from `runs/c137-bb1a9628c05e27b6` (`coeff_mult = 420`, `qmax = 80000000`, `job:30,30,13,2500000`, `13,4096`, `2500000,12500000,7`).
  - Saved `scores/{breadth,depth,final}.json`, `pipeline/{top_input.ms,resopt_output.txt}`, and `seeds/` from 15 local runs (`C134–C214`) plus 9 RTX 5080 production runs (`C179–C208`, inspected and deleted to save disk).

## Check A: `murphy_rerank` on C149–C214 saved depth pools

**Method.** Replayed every Murphy family's saved `depth/<seed>.pool` via `build/polyselect ropt-search` using each seed's exact recorded `checkpoints/murphy/<seed>.json` argument list, changing only `-rerank R`, `-refine min(200, R)`, and `-out` (same protocol as `measurements/20261223_small_n_floor/tools/rerank_arms.py`). Reproduced `R = 4096` on `c149 s0001` and `c214 s0004` to confirm exact parity with the saved production `murphy/*.poly`, and ran `R ∈ {1024, 256, 64}` on all 20 seeds.

**Results.**

| Job | `R = 4096` (repro) | `R = 1024` | `R = 256` | `R = 64` |
|---|---:|---:|---:|---:|
| `c149` (4 seeds) | 27.02 s (1/1 exact) | 7.01 s (**4/4 exact**) | 2.12 s (**4/4 exact**) | 0.91 s (4/4 exact) |
| `c164` (4 seeds) | *(saved)* | 7.38 s (**4/4 exact**) | 2.17 s (**4/4 exact**) | 0.93 s (4/4 exact) |
| `c177` (4 seeds) | *(saved)* | 7.14 s (**4/4 exact**) | 2.18 s (**4/4 exact**) | 0.89 s (4/4 exact) |
| `c208` (4 seeds) | *(saved)* | 6.94 s (**4/4 exact**) | 2.07 s (**4/4 exact**) | 0.84 s (4/4 exact) |
| `c214` (4 seeds) | 25.88 s (1/1 exact) | 6.80 s (**4/4 exact**) | 2.04 s (**4/4 exact**) | 0.85 s (3/4 exact; `s0005` `0.99595`) |

- **20 / 20** families from `C149` to `C214` matched `R = 4096` byte-for-byte at `R = 256`, cutting solo wall time from `26–27 s` to `2.0–2.2 s` per family (~12.5× faster). Combined with `measurements/20261223_small_n_floor/`, **30 / 30** families across `C104–C214` are exact at `murphy_rerank = 256`.

## Check B: `m48_s6.0` vs `m64_s2.4` on small `N` (`C137`)

**Method.** End-to-end `build/polyselect run` on the C137 composite with `depth_seeds = 0`, `murphy_seeds = 2`, `murphy_rerank = 256`, `extract = 200`, `seeds = 40`, comparing `64 / 2.4` at `num_polys = 30,000` against `48 / 6.0` at `30,000` and `60,000`.

**Results.**

| Arm | Polys written | Stage 1 | `e0` stream | Total wall | Best window | Best MurphyE | Top-5 breadth mean | Top-10 `e50` mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m64_s2.4` (30k) | 49,075 | 35.1 s | 24.7 s | 145.2 s | `2.126e8` | `1.56125e-6` | `2.064e8` | `35.063` |
| `m48_s6.0` (30k) | 44,006 | **10.5 s** (3.3×) | 22.2 s | **125.4 s** | **`2.211e8`** (+4.0%) | **`1.63181e-6`** (+4.5%) | `2.054e8` (−0.5%) | `35.287` |
| `m48_s6.0` (60k) | 78,738 | **18.3 s** (1.9×) | 37.4 s | **136.8 s** | **`2.211e8`** (+4.0%) | **`1.63181e-6`** (+4.5%) | **`2.070e8`** (+0.3%) | `35.145` |

- Even at `C137`, where `e0` stream time exceeds Stage 1, `m48_s6.0` at `50k–60k` polys is faster end-to-end than `m64_s2.4` at `30k` while improving both best and top-5 finalist quality.

## Check C: Funnel width and `--depth-gap` sizing (`C134–C214`)

**Method.**
1. Audited `sopt -sopteffort 0` vs `pipeline/resopt_output.txt` (`effort 50`) across 9 runs (`C137–C214`), and checked how many `e0 > 500` inputs reached `e50 ≤ 100` on `C170`, `AS2664`, `C208`, and `C214`.
2. Audited `scores/breadth.json` vs `scores/depth.json` vs `scores/final.json` across 24 runs (`C134–C214`) to measure depth win rate by size, per-seed depth lift distribution, and `e50` rank origin of top-16 breadth seeds.
3. Ran `ropt-search` depth (`6e12` cells, 2 workers) on the extra breadth seeds within 12% of the post-depth leader beyond rank 16 on `runs/as3366_c208` (`#17–#19`, 3 seeds) and `runs/c214` (`#17–#22`, 6 seeds).

**Results.**
- **Effort-0 → Effort-50 (`resopt`):** median `Δexp_E = 0.000` on all 9 runs (`42–78%` byte-identical), `p99 = +0.22..+0.36`, `max = +0.39..+1.34` nats. Across `C170, AS2664, C208, C214`, **0 / 4** runs had any `e0 > 500` polynomial reach `e50 ≤ 100` (`extract = 1000` is already wide enough).
- **Breadth `seeds` (`e50` rank bins across 7 `C170+` runs, 112 top-16 / 35 top-5 breadth slots):**
  - `e50` `1..50`: **88.6%** of top-5 (`31/35`), **71.4%** of top-16 (`80/112`)
  - `e50` `51..100`: **5.7%** of top-5 (`2/35`), **18.8%** of top-16 (`21/112`) → **90.2% of top-16 in ranks `1..100`**
  - `e50` `251..300`: **0.0%** of top-5, **0.9%** of top-16 (`1/112`)
- **Depth payoff by size (24 runs `C134–C214`):**
  - **`< C170` (`C134–C164`, 8 runs):** depth beat breadth in **0 / 8** runs (`+0.00%` on all 8; `0/4` seeds improved on `C137`, `0/16` on `C149`).
  - **`≥ C170` (16 runs):** depth beat breadth in **7 / 16 (44%)** (`C170` `+4.98%`, `AS2664` `+5.46%`, `C186` `+2.54%`, `C190` `+0.72%`, `C191` `+4.28%`, `C208` `+0.61%`, `C214` `+0.87%`), with **6 of 7** coming from a non-`#1` breadth seed.
  - Across 112 depth seeds (`7 C170+` local runs): per-seed lift median `+0.00%`, `p90 = +1.45%`, `p95 = +5.73%`, **`max = +11.63%`** (`c170 s0223`, started `−6.0%`; `as2664 s0198` `+10.89%`, started `−4.9%`). On `as2664`, `s0198` jumping `+10.89%` at rank `#6` raised `live_best` by `+5.46%` and collapsed the `≤ 12%` eligible tail from **50 → 13 families**.
- **Extra depth past rank 16 (GPU replay):**
  - `as3366_c208` (`#17–#19`, 142.6 s wall): `rk#17 s0005` (`−11.7%`) jumped `+7.99%` → `−4.68%` vs live best; `#18` `+0.74%`; `#19` `+0.00%`.
  - `c214` (`#17–#22`, 306.5 s wall): `rk#20 s0017` (`−10.2%`) jumped **`+9.42%`** in 35 s → **`−1.70%`** vs live best (would rank `#2` overall on `C214`); `#18 s0066` (`−9.6%`) jumped `+4.76%` → `−5.31%`; none beat `#1`.

## What it means

1. **`murphy_rerank: 256`** is lossless across `C104–C214` (`30/30` exact) and saves `44–100+ s` per run (`512` on `C201+` leaves extra headroom at `~3.5 s/seed`).
2. **`depth_seeds: 0` through `C164`** removes 5–14 minutes of zero-yield work on `C145–C164`.
3. **`--depth-gap 0.11–0.12` with `depth_seeds 24–48` at `C165+`** matches the empirical `~11.6%` max single-seed lift: extends past 16 when breadth is tightly bunched, prunes hopeless tails when breadth has a runaway leader or an early depth seed jumps, and runs in deterministic waves of two (identical across `--workers 1` and `2`) while keeping GPU sessions open across waves.
4. **`p_max_mult: 48, p_scale: 6.0`** is validated from `C137` through `C208`, enabling `polyselect-defaults.json` to adopt it on all tiers while keeping every existing `coeff_mult` boundary (`144 / 158 / 164 / 172 / 186 / 200 / 210 / 220`).

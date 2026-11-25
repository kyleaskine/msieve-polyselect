# Special-q past msieve's size-formula bound (2026-11-24)

**Why.** Below about C198, msieve's size formula stops each coefficient's special-q
long before 2^32: q_max = 2·norm^(10/3)/m0^(7/3), about 7.4e7 for AS33733380's C148
at a_d 420. The user asked whether that bound has a reason, then for the plan a Claude in
another terminal suggested:
- an opt-in flag that makes an explicit `--qmax` absolute;
- a measurement of one small job's coefficient past its bound against the same
  coefficient below it;
- then a rerun of the C148 with the flag.

**The bound.** The formula comes from the stage 1 norm. The norm is msieve's table by
digits, or 1637.8·m0^0.7 if that is smaller (from about C198 up, where q_max is then a
constant 1.04e11, 24 × 2^32).
- From the norm: the minimum skew (m0/norm)^(2/3), Kleinjung's bound on c3
  norm·(norm/m0)^(1/3), and a bound on Y1 = p1·p2·q of norm²/m0.
- The p range is capped at √(0.5·m0/c3 bound), and q gets what is left of Y1's budget.
- But msieve-s widens p 64 times after the formula, so hits pass the Y1 bound by up to
  4,096 times; the C148's winner's Y1 is 2,200 times over. The check each hit must pass
  is the exact c3 bound and Kleinjung's check.
- So q_max is a budget for how much of a coefficient is searched, not a correctness
  limit.

**The flag: `--no-q-bound`** (`polyselect stage1` and `polyselect run`).
- With it, an explicit `--qmax` is absolute: each coefficient searches the whole
  window, past the formula's bound, and past 2^32 − 1 too if asked.
- It needs an explicit `--qmax`. The run's settings record it, so a resume with the same
  arguments but not the flag is refused, and one naming only the run directory keeps it.
  - The record is the window's top named `"qmax_absolute"` in `stage1/settings.json`'s
    `"audit"`, in place of `"qmax"`. A build from before the flag stops at the missing
    `"qmax"` (even with `--allow-other-build`), where an added key would have been
    ignored and the bound applied to the units left. The code review of 2026-11-24 found
    that.
  - The first record, `"bound": "none"` beside `"qmax"` (in `runs/as33733380_nobound`), is
    still read.
- The default is msieve's and writes nothing new, so older runs and the goldens are
  unchanged.
- Code: `SearchOptions::q_bound` and `coefficient_ranges` (`src/stage1/search.*`).
  Without the bound, the special-q factor base reaches min(q_hi, 200000) when the
  formula's bound is below 200000 (the default keeps msieve's min(bound, 200000)).
  `src/driver/stage1_cmd.cpp` parses and records the flag.
- Tests:
  - `test_stage1`'s `check_no_q_bound`: the C157 at a_d 420 to 10 times its bound and
    past 2^32, the default still stopping at the bound; at a norm whose bound is 44,307,
    a window past it searches the factory's count with factors past the bound, where
    the default skips the coefficient.
  - `crash_stage1.sh`, four new trials: no `--qmax` refused; a window past every unit's
    bound searched and recorded; a resume naming only the directory kept; one without
    the flag refused.
  - `gate_stage1.sh`'s new `nobound` step (in the default steps).
- Gates (`gate_stage1.txt`): `make test` 11/0, `make test-gpu` 3/0, the stage 1 crash
  tests 42/0, and `gate_stage1.sh` 0 failures.
  - `nobound_10x`: the C157 golden's a_d 420 over q 1,356,314,230–1,456,314,230 (10 to
    10.7 times its bound), 7,153 hits, every admitted collision valid.
  - `nobound_ref`: GPU and CPU reference identical at 10 times the bound (17 hits).

**Method** (`run.sh`, log `run.log`). The C166 of `../20261115_backups/` (AS9336,
log10 N 165.69, `c166_n.txt`; its corpus is gone, so both bands were searched here), at
a_d 2520 (polylocal's tier for C159–C172) and 5040. For each coefficient:
- **below:** msieve's default, q 1 to its bound (87,597,926 and 121,050,872);
- **above:** `--no-q-bound`, q from the bound to 10 times it.

Each band's hits went through `polyselect sopt -sopteffort 0` (GPU), compared with
`../20261115_as3366/band_e0.py` (lower exp_E is better). The script waited for the
user's linear-algebra tune to end, the RTX 5070 otherwise idle; one run each.

**Results.**

| a_d | band | q roots | hits | hits/root | roots/s | rejected |
|---:|---|---:|---:|---:|---:|---:|
| 2520 | below | 5,375,406 | 12,151 | 2.260e-3 | 43,600 | 0 |
| 2520 | bound to 10× | 38,630,543 | 88,640 | 2.295e-3 | 44,300 | 0 |
| 5040 | below | 6,411,341 | 14,814 | 2.311e-3 | 44,600 | 0 |
| 5040 | bound to 10× | 47,476,662 | 109,837 | 2.313e-3 | 44,700 | 0 |

"Rejected" is collisions not coprime, failing Kleinjung's check, over the c3 bound, or
failing expansion: 0 of 225,442 (`stage1_lines.txt`).

Quality (`band_e0_2520.txt`, `band_e0_5040.txt`): each band's share of the pooled best K
over its share of hits (1 = like all hits). With 12,000–15,000 hits below, its counts
in the best 100 and 1,000 are about 10 and 100, so ±0.3 and ±0.1.

| a_d | pooled best | below | bound to 10× |
|---:|---:|---:|---:|
| 2520 | 100 | 0.75 | 1.03 |
| 2520 | 1,000 | 0.80 | 1.03 |
| 2520 | 10,000 | 1.03 | 1.00 |
| 5040 | 100 | 0.93 | 1.01 |
| 5040 | 1,000 | 1.18 | 0.98 |
| 5040 | 10,000 | 1.06 | 0.99 |

- Over both coefficients, the band below the bound holds 20 of the pooled best 100
  against 23.9 expected (0.84), 237 of the best 1,000 against 239.4 (0.99), and 2,506
  of the best 10,000 against 2,394 (1.05, ±0.02).
- Quantiles (exp_E, below / above): 2520: 0.1% 45.00 / 44.91, 1% 45.83 / 45.72, 10%
  46.72 / 46.73, median 47.85 / 47.87. 5040: 0.1% 44.87 / 44.85, 1% 45.72 / 45.78, 10%
  46.74 / 46.77, median 47.85 / 47.89.
- The best single hit of each coefficient is from the band above (43.66 against 44.26,
  42.69 against 43.97), as expected with 7 times the hits.

**What it means.**
- **Past the bound, stage 1 works as below it:** the same hits per root (1.015 and 1.001
  times), the same roots per second, and nothing rejected. So the band gives the same
  number of hits per GPU hour.
- **Quality per hit is neutral within about 5%.** In the broad tail (best 10,000) the
  band below is about 5% richer (2.3 standard errors over the two coefficients); in the
  best 1,000 they are even; the best 100 lean to the band above but are too few to read;
  the quantiles differ by at most 0.11 in exp_E either way. On the C208, higher q was
  slightly better per hit (1.04); here the far band is slightly worse at the 10,000
  level. Neither is a strong effect.
- **Against the alternative:** a job that stops each coefficient at the bound moves on to
  larger coefficients. On the C208 and C214 the share of good hits per hit fell with
  a_d (`../20261117_c214/by_ad.txt`), so deeper q on small coefficients is at least as
  good per GPU hour as more coefficients, if that trend holds at this size (not
  measured here).
- e0 is a proxy. The end-to-end test is the C148 rerun (below), and a test sieve would
  decide. Changing the default allocation for small jobs is the user's call; nothing
  defaults to `--no-q-bound`.

**Disk.** `build/qcap` (387 MB: the four stage 1 runs, their e0 files and the gate's
runs) was deleted after this write-up. `run.sh` rebuilds it in about 55 minutes of GPU.

## AS33733380's C148 with `--no-q-bound` (2026-11-24)

`c148.sh`: a_d 420, 840 and 1260 (`c148_coeffs.txt`) to q 1.2e9 (16.1, 11.7 and 9.7
times their bounds) with the first run's job parameters and funnel, into
`runs/as33733380_nobound`.
- `qroots.cpp --window-nobound` (new) counts about 110 million special-q roots. At the
  first run's hits per root (3.8–4.0e-3 on these three) that is about 434,000 hits,
  against the first run's 443,476 from ten coefficients (420–4620) at msieve's bounds
  (`runs/as33733380`: window 2.520252e8, skewopt 1.0364e-11).
  - The counter matches stage 1's own count on the C166 at 2520 from the bound to 10
    times it (38,630,543).
- So the two runs compare about the same number of hits, from three small coefficients
  searched deep against ten at msieve's bounds.
- It runs first; the C214's band-only stage 2/3 (`../20261117_c214/q2.sh`) waits for it.

**Run** (17:29–18:08, log `runs/as33733380_nobound.log`; 2,371 s wall, against about
1,890 s for the first run's two sittings).
- Stage 1: 707 s. 438,880 hits from 109.6 million special-q roots: 420 180,342, 840
  125,221, 1260 133,317 (`qroots`' estimate was about 434,000), every collision valid.
  392,542 unique, against the first run's 397,088.
- The past band's share is the same at every step of the funnel: 89.8% of the hits (a
  hit is below the bound when the first run, which stopped there, has its Y1), 90.0% of
  the e0 best 1,000, 89.7% of the 300 seeds.
- **The winner is the first run's polynomial:** murphy s0017, window 2.520252e8,
  skewopt 1.0364e-11, the a_d 420 hit at q = 51,565,247, below the bound.

| rank | first run (10 coefficients to the bounds) | this run (3 coefficients to 1.2e9) |
|---:|---|---|
| 1 | 2.5203e8 (c5 1260) | 2.5203e8, the same polynomial (below) |
| 2 | 2.5063e8 (c5 840) | 2.5063e8, the same family's best (below) |
| 3 | 2.4193e8 (c5 840) | **2.4735e8** (c5 840, past the bound) |
| 4 | 2.3423e8 (c5 12600) | 2.4193e8, the first run's 3rd (below) |
| 5 | 2.3123e8 (c5 −18480) | 2.3966e8 (past) |
| 6 | 2.3063e8 (c5 1680) | 2.3857e8 (past) |

- **What it means:** on this number deeper q on the three smallest coefficients gave the
  same winner at about the same GPU time. The band past the bound was neutral through
  the funnel, as on the C166. Its best family is third, 1.9% below the winner, and it
  filled ranks 3 and 5–12 above the first run's 4th–6th. But the top two, from 420 and
  840 below their bounds, are in both runs. One number; model ranking only.
- **Watchdog:** at 17:55:59 `c148.sh`'s watchdog matched a 90-second process from
  another Claude session (`timeout 90 ...` under `msieve-nfsathome`) and sent SIGINT,
  which did nothing. sh starts a command run with `&` with SIGINT ignored, and polyselect
  run sets its own handler only over stage 1, the e0 and the rank step, so root
  optimization carried on. The run ended normally. The watchdogs in `c148.sh`, `run.sh`
  and `../20261117_c214/q2.sh` now send SIGTERM 30 s after the SIGINTs (a rerun resumes).
- **Disk:** trimmed as the first run (`runs/as33733380_nobound/DELETED.txt`).

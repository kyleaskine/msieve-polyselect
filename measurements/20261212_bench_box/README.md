# A stage 1 benchmark for GPU boxes (2026-12-12)

**Why.** The user rents GPU boxes (vast.ai) for stage 1. Until now a box's speed was known
only after a real job ran on it. `../20261201_stage1_rate/` gets each rented GPU's K from
that one job's `stage1.log` lines. The user asked for a quick test to run on a new
instance before committing a job to it.

**What it is.** `tools/bench_box.sh` runs three fixed stage 1 windows with
`polyselect stage1`, at the defaults a job uses (two lanes, polling waits, the default
batch sizes and stage 1 norm). For each window it reports:
- the coefficient's time, from its own line in `logs/stage1.log`. That time is wall clock
  (`wall_now`), and the CUDA start-up isn't in it;
- roots/s, and K = roots/s × p range width, as in `../20261201_stage1_rate/`;
- "vs 5070": the 5070's time over this box's, on the same work;
- the GPU's median SM clock, memory clock (since 2026-12-12, after the 5070 Ti below),
  power, temperature and utilization while it worked (`nvidia-smi` every 2 s, samples
  above 50% utilization);
- whether the hit set (`hits_sha256` in `stage1/summary.json`, and the polynomial count)
  matches the 5070's.

Before the runs it prints the build, the GPU (driver, power limit with the card's default
and maximum, maximum SM and memory clocks, PCIe link) and the CPU and its load. If the power limit is
below 97% of the default, it says the host has capped it (since 2026-12-12, after the
4070 below). It stops if the build's architecture can't run on the
card (an sm_120 build on an sm_89 card), naming the `make CUDA=` to use. It checks
`tests/gpu_free.sh` before each run. It runs on device 0 only, because that check reads
only the first GPU. Ctrl-C, a kill or a dropped SSH session stops the `nvidia-smi`
sampler too. The summary also goes to `build/bench/summary.txt`.

**The hit check.** Stage 1's hit set is the exact answer for the window. It doesn't
depend on the lanes, batch boundaries or arrival order (CLAUDE.md, "Rankings").
`make gate-stage1` checks the GPU against the exact CPU reference byte for byte. A box
whose hit set differs is computing something else (a bad card, a broken driver, a
miscompiled build), and its runs can't be trusted. The script then exits 1.

**The workloads.** Three jobs whose full-coefficient rates are already logged, at three
p range widths. `measurements/20261115_as3366/qroots.cpp --window` sized each window to
about 85 s on the 5070.

| name | job | a_d | q window | p range | roots | above 2^32 |
|---|---|---:|---|---|---:|---:|
| c172 | AS1734's C172 (the second rented 5080's job) | 2520 | 150,000,000–172,000,000 | 2,497,440–5,993,856 (3.5M) | 2,486,261 | none |
| c193 | AS1134's C193 (the 5070's) | 138600 | 4,270,000,000–4,320,000,000 | 6,094,400–14,626,560 (8.5M) | 1,245,275 | 50% |
| c217 | AS4788's C217 (the rented 5080's and the 5070's) | 360360 | 4,292,000,000–4,297,000,000 | 38,113,520–91,472,448 (53.4M) | 181,095 | 40% |

The c193 and c217 windows straddle 2^32, so both special-q kernel paths run, as they do in
a `--qmax 2^33` job. The c172 window lies in the top band of its coefficient's range
(1e8 to 195,623,479), which holds 46% of the coefficient's roots. Each root count equals
`qroots`'s count for the window.

**Results on the RTX 5070** (source hash 1e230eea3709, HEAD d5b0aaf plus the working tree;
WSL2; GPU idle, the CPU carrying three `ecm -pp1` processes, load 2–3 on 16 threads).
These are three runs of the full script, from 10:21 to 10:34 EST:

| name | seconds (3 runs) | roots/s | K | polys | polys per root | GPU median |
|---|---|---:|---:|---:|---:|---|
| c172 | 80.8, 80.8, 80.7 | 30,771 | 1.08e11 | 5,217 | 2.10e-3 | 2910 MHz, 221 W, 67 C, 97% |
| c193 | 87.8, 87.8, 87.7 | 14,183 | 1.21e11 | 1,869 | 1.50e-3 | 2910 MHz, 232 W, 69 C, 97% |
| c217 | 85.1, 85.1, 85.0 | 2,128 | 1.14e11 | 197 | 1.09e-3 | 2910 MHz, 216 W, 68 C, 99% |

- The script's reference times are the medians: 80.8, 87.8 and 85.1 s. The whole run
  takes 4.3 min, start-up included.
- The repeats agree to 0.1 s. A trial c172 run before them took 81.0 s, and a later c217
  run took 85.4 s. All runs of a workload found the same hit set.
- The hit sets: c172 `87566eaaae01…`, c193 `e77541ac4675…`, c217 `25dd81897c04…` (full
  sha256 in the script).
- Polynomials per root match the jobs' own rates: AS1734's 2520 had 2.14e-3 on the 5080,
  and AS1134's 138600 had 1.49e-3.
- Every run had no replays, hash caps or hash cuts, and every collision was valid.

**What the numbers mean.**
- **A window runs at its whole coefficient's rate.** On the second 5080 box (below) its
  windows matched its whole coefficients from AS1734 and AS4788 within 1% (c172 42,573
  roots/s against 2520's 43,004; c217 K 1.61 against 360360's 1.59e11; the same N and a_d
  each time). On the 5070, the c172 window and AS1734's whole 2520 coefficient, run
  back to back (the test below), came within 0.7%. Leaving out the small special-q
  doesn't make a window faster. So a box's window K projects its own jobs' hours.
- **But the 5070's whole jobs in `../20261201_stage1_rate/` read about 6% below its
  windows** (c193's K 1.21e11 against 1.14e11 for AS1134's whole 138600, the same N and
  a_d). I first put this down to the windows leaving out the small special-q; the
  points above rule that out. The cause is how those jobs ran: at nice 19 beside the
  user's sievers. Under a load of about 16, a nice-19 c172 window ran 7% slow (the test
  below). So "vs 5070" compares against the 5070 on a lightly loaded CPU, and reads about
  5% below the GPU ratios in `../20261201_stage1_rate/`, which are against the 5070's
  niced jobs (the 5080 box: 1.38–1.42x here, 1.45–1.5x there). The 5070's K values there
  stay right for projecting local jobs run the same way.

- **Reading a slow box:**
  - Power median at the power limit: the card is power-bound. At the card's default
    limit that is normal (the 5070 here runs a little below its 250 W). Below it, the
    host has capped the card, and it runs slower than a stock one would: the 4070 below.
  - SM clock well under the card's maximum, with power under the limit: a thermal or
    clock cap (cool and steady at one clock: a lock, the 5070 Ti and the 3070 below).
  - Memory clock under its maximum: the host has lowered it. That slows mainly the
    filter, about a quarter of stage 1's device time; the larger scatter is limited by
    the L2, which runs on the core clock (`../20261212_stage1_ncu/`).
  - Utilization well under 95%: the host thread is limiting. That is stage 1's CPU side:
    a slow or shared CPU, or a loaded one (the CPU line gives the load).
- **What it doesn't measure:** stage 2/3 (sopt, ropt), about 1/50 of a job's time
  (`STANDALONE_PLAN.md`, "After M7").

**The 5070 against itself, 2026-12-12** (`whole2520/`: `run.sh`, the whole run's
`whole_stage1.log`, its CPU load every 10 s in `load.txt` and GPU samples in
`whole.smi`, and the windows' coefficient lines in `windows.txt`). The c172 window, then
AS1734's whole 2520 coefficient (q to its bound, 195,623,479: the same 23,652,377 roots as
the 5080 box's run), back to back at nice 0. The user's `opn_benchmark.py` workers (a
dozen at nice 0) started about 2.5 min into the whole run and lifted the load from about
3 to 15–17. So two more c172 windows followed under that load, at nice 19 and nice 0.
Against the reference rate (30,771 roots/s, three windows at load 2–3):

| run | nice | load | seconds | roots/s | against the reference | GPU utilization (median) |
|---|---|---|---:|---:|---:|---:|
| c172 window | 0 | 2.4–3.9 | 81.3 | 30,581 | −0.6% | 97% |
| whole 2520 | 0 | about 3, then 15–17 for the last 80% | 778.6 | 30,378 | −1.3% | 96% (mean) |
| c172 window | 19 | 15.5–17 | 86.9 | 28,611 | −7.0% | 94% |
| c172 window | 0 | 16–17 | 84.7 | 29,354 | −4.6% | 96% |

- The whole coefficient ran at the window's rate (−0.7%), K 1.06e11, 50,492 polynomials
  (2.13e-3 per root; AS1734's 2520 had 2.14e-3 on the 5080), all valid, no replays.
- CPU load costs stage 1 a few percent here, more at nice 19: the host thread falls
  behind (GPU utilization 97% to 94%). One run each, under a load that came and went
  (the whole coefficient at nice 0 lost only about 1% under mostly the same load), so
  these are rough: nice 19 beside a full CPU costs about 5–7%, matching the 6% gap.

**Rented boxes** (`boxes.txt` has the output as pasted):

| date | GPU | power limit (median drawn) | c172 | c193 | c217 | GPU median clock, util | hits |
|---|---|---|---:|---:|---:|---|---|
| 2026-12-12 | RTX 4070 (sm_89, `CUDA=89`), i5-14400F | 150 W of a stock 200 (149 W) | 0.64x | 0.65x | 0.68x | 2580–2670 MHz of 3105, 100% | ok, all three |
| 2026-12-12 | RTX 5080 (sm_120), Ryzen 7 5700X; the second 5080 box | 250 W of a stock 360 (249–250 W) | 1.38x | 1.42x | 1.42x | 2625–2730 MHz of 3135, 100% | ok, all three |
| 2026-12-12 | RTX 4070 SUPER (sm_89), Xeon E5-2673 v4 (80 threads, load 48–50) | 200 W of a stock 220 (185–199 W) | 0.76x | 0.77x | 0.74x | 2745–2775 MHz of 3105, 99–100% | ok, all three |
| 2026-12-12 | RTX 5070 Ti (sm_120), i5-9400F (6 threads) | 250 W of a stock 300 (184–199 W) | 1.10x | 1.14x | 1.05x | 2595 MHz of 3090 on all three, 100% | ok, all three |
| 2026-12-12 | RTX 4070 Ti SUPER (sm_89), Ryzen 7 5700X | 210 W of a stock 285 (209 W) | 0.88x | 0.90x | 0.94x | 2670–2730 MHz of 3105, 100% | ok, all three |
| 2026-12-12 | RTX 3070 (sm_86, `CUDA=86`), EPYC 7352 | the stock 220 W (86 W) | 0.40x | - | - | 1200 MHz of 2100, 100% | ok (c172 only) |
| 2026-12-13 | RTX 5070 Ti (sm_120), Xeon E5-1650 v3 | 250 W of a stock 300 (91–100 W) | 0.63x | 0.62x | 0.60x | 1342 MHz of 3090 on all three, memory 13801 of 14001 MHz, 100% | ok, all three |
| 2026-12-13 | RTX 5080 (sm_120), Threadripper PRO 5975WX; `FORCE_GPU=1` | 250 W of a stock 360 (249–250 W) | 1.36x | 1.38x | 1.32x | 2602–2707 MHz of 3090, memory 14801 of 15001 MHz, 99–100% | ok, all three |

- **The RTX 4070, capped at 150 W** (vast.ai instance 65376233): 0.64–0.68x the 5070, so
  slower on stage 1 than the user's laptop 5070 Ti (0.75–0.85x on whole jobs,
  `../20261201_stage1_rate/`). It sat at its cap the whole time, clocks at 83–86% of the
  maximum, utilization 100%: the power cap limited it, not the CPU. A stock 200 W 4070
  would be faster; by how much this run can't say. The script now flags such a cap in
  its header.
- **The hit check held across architectures:** an sm_89 build found exactly the 5070's
  (sm_120) hit sets on all three windows, as stage 1's exactness says it should. The
  first run off this machine, and the first on another architecture.
- **The RTX 5080, capped at 250 W** (vast.ai instance 63576413, the "second 5080" that
  ran AS1734, AS19560, AS4788 and AS966, not the first 5080 of the late-November jobs,
  whose instance wasn't recorded). Run between two coefficients of a C198 job. K 1.49,
  1.72 and 1.61e11; 1.38–1.42x the 5070. It sat at its 250 W cap at 84–87% of its
  maximum clock, utilization 100%. Its windows match its whole coefficients from AS1734
  and AS4788 within 1% (above), so the box is as fast as during those jobs, and the cap
  was probably already in place then. Hit sets ok on all three.
- **The RTX 4070 SUPER, capped at 200 W** (vast.ai instance 64776431): 0.74–0.77x the
  5070, about 1.15x the 4070 capped at 150 W. Its 200 W cap (of a stock 220) bound on c193
  and c217 (198–199 W) but not quite on c172 (185 W); it ran at 80 C and 88–89% of its
  maximum clock. The host's CPU carried other tenants' load (about 49 on 80 threads), yet
  GPU utilization held at 99–100%: stage 1's host thread kept up even so. A second sm_89
  box (another driver) with every hit set equal to the 5070's.
- **The RTX 5070 Ti, with its clock held at 2595 MHz** (vast.ai instance 65524553;
  dropped): 1.05–1.14x the 5070. Not the power cap (250 W of a stock 300, but it drew
  184–199 W), not heat (62–63 C), not the CPU (utilization 100%). The SM clock sat at
  2595 MHz, 84% of its maximum, on all three workloads while the power varied: the host
  had limited the clock (a lock, `nvidia-smi -lgc`, or an offset; this run can't tell
  which). The 5070 runs these windows at 2910 MHz. At its clock the card did what its
  SMs, L2 and memory predict (`../20261212_stage1_ncu/`): 1.09x and 1.13x modelled, 1.10x
  and 1.05x measured. 70 SMs against 48 don't give 1.46x because half to two-thirds of
  stage 1's device time is in the L2-bound scatter and the filter, and a 5070 Ti has the
  5070's 48 MB of L2 (the 5080 has 64 MB). A stock 5070 Ti (about 2850 MHz) would be
  about 1.15–1.2x the 5070. (I first guessed its host had also lowered the memory clock;
  the second 5070 Ti below, its memory at full speed, fits the same model, so the L2
  accounts for it.)
- **The RTX 4070 Ti SUPER, capped at 210 W** (vast.ai instance 65530861): 0.88–0.94x the
  5070. Power-bound: 209 W of its 210 on all three workloads, at 51–57 C and 86–88% of
  its maximum clock. Its stock 285 W would raise the clock some way toward the top of
  its range, perhaps 5–10% more speed (not measured), about the 5070's. A third sm_89
  box with every hit set equal to the 5070's.
- **Ada against Blackwell, per SM and MHz** (this table's clocks; the 5070 has 48 SMs at
  2910 MHz): the three Ada cards (46, 56 and 66 SMs) deliver about 0.67–0.79 of the
  5070's, the two GB203 Blackwell cards about 0.81–0.90. A likely part of it: on wide p
  ranges the transform is integer-bound, and on the 5070 more than half of its simple
  integer operations ran on the FMA pipe's alulite subpipe, Blackwell's unified INT32
  path, which Ada lacks (`../20261212_stage1_ncu/`; no Ada card profiled). That covers
  the transform only; the Ada cards' memory systems differ too.
- **The RTX 3070, with its clock locked at 1200 MHz** (vast.ai instance 65534651; c172
  only, then dropped): 0.40x the 5070, drawing 86 W of its stock 220 at 42 C. An sm_86
  build with the 5070's hit set. Per SM and MHz (46 SMs) it delivers about 1.0 of the
  5070's, more than any card above: at 1200 MHz the memory runs at full speed against a
  slow core, which fits stage 1 leaning on memory at full clocks. 1100–1200 MHz core
  locks were the usual Ethereum mining tune on these cards.
- **A second RTX 5070 Ti, its clock locked at 1342 MHz** (vast.ai instance 65539592; the
  first run with the memory clock in the rows): 0.60–0.63x the 5070, at 91–100 W of its
  250 (capped from 300; the script's note fired) and 35–46 C, the memory at full speed.
  Against the first 5070 Ti (2595 MHz) it ran 1.75–1.84x slower for a 1.93x lower clock,
  so stage 1 follows the core clock almost in proportion, the L2-bound scatter
  included. With that, the model in `../20261212_stage1_ncu/` predicts it at 0.63x
  (c172) and 0.65x (c217).
- **A third RTX 5080, capped at 250 W like the second** (vast.ai instance 65541090):
  1.32–1.38x the 5070, within 1–3% of the second 5080 box at c172 and c193 and 7% under
  it at c217 (the model gives 1.39x and 1.42x). Its idle card read 100% utilization
  (`nvidia-smi dmon`: sm 100%, mem 0%, 2 MB of memory in use, 77 W at P0), so
  `tests/gpu_free.sh` refused and the run needed `FORCE_GPU=1`. A stuck reading, not a
  hidden tenant: no CUDA context can run in 2 MB, and the run was as fast as the other
  5080's. `polyselect` itself doesn't read utilization, so jobs run normally on such a
  box; only gated commands (this script, `make test-gpu`) need `FORCE_GPU=1`.

**Use on a box** (after `git clone`):

    make -j CUDA=<cc> && tools/bench_box.sh

`<cc>` is 120 on Blackwell (the default, so plain `make -j`) and 89 on Ada. `nvidia-smi
--query-gpu=compute_cap --format=csv` gives it. The script is executable (since
2026-12-12); `sh tools/bench_box.sh` works too. One workload alone:
`tools/bench_box.sh c193`.

**Files.**
- `tools/bench_box.sh` is the benchmark.
- `boxes.txt` holds the rented boxes' output, as pasted.
- `whole2520/` holds the 5070-against-itself test (`run.sh`, run from anywhere: it changes
  to the project root). Its run directories (41 MB, mostly hits) were deleted; `run.sh`
  remakes the window and the whole coefficient in `build/whole2520`.
- The reference runs (`build/bench_ref1`–`3`, about 5 MB each) and the trial runs were
  deleted. `sh tools/bench_box.sh` remakes them in `build/bench`.

## Superseded on 2026-12-22: the reference seconds are per selection pass

The 80.8 / 62.0-era figures in this directory were all measured with the packed filter
(the bucket scatter and per-bucket hash). The cooperative Bloom filter became stage 1's
default selection pass on 2026-12-22, and the same RTX 5070 then ran these three windows
in **62.9 / 62.0 / 75.6 s** against the 80.8 / 87.8 / 85.1 recorded here.

Nothing failed loudly, which is why it is worth stating: the polynomial counts and hit
sha256 are unchanged -- the two engines find exactly the same collisions -- so the only
symptom was that an identical 5070 scored **1.28x / 1.42x / 1.13x against itself** on the
"vs 5070" column. `tools/bench_box.sh`'s table now carries the new seconds.

**A box benchmarked before 2026-12-22 is not comparable with one after it.** The box
ratios in `STANDALONE_PLAN.md`'s table are against the old seconds and the old engine; to
place a new box beside them, divide out the 5070's own change on the same window (1.28x on
C172, 1.42x on C193, 1.13x on C217) or re-run the old boxes.

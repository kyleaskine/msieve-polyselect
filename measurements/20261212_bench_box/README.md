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
- the GPU's median SM clock, power, temperature and utilization while it worked
  (`nvidia-smi` every 2 s, samples above 50% utilization);
- whether the hit set (`hits_sha256` in `stage1/summary.json`, and the polynomial count)
  matches the 5070's.

Before the runs it prints the build, the GPU (driver, power limit, maximum SM clock, PCIe
link) and the CPU and its load. It stops if the build's architecture can't run on the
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
- **The windows read about 5% above a whole coefficient.** At c193 the window's K is
  1.21e11, against 1.14e11 for AS1134's whole 138600 on the same card. At c217 it is
  1.14e11, against 1.08e11 for the 5070's whole 332640 coefficient on AS4788 (another
  a_d, the same width). The windows leave out the small special-q, which cost more per
  root (`../20261201_stage1_rate/`). So use the "vs 5070" ratio to compare boxes, and
  `../20261201_stage1_rate/`'s K to project a job's hours.
- **What a 5080 should show,** if a window scales like a whole job: about 1.45–1.5x at
  c172 and c217, and 1.5–1.6x at c193 (`../20261201_stage1_rate/`). The first rented
  box will show whether it does. For example, AS1734's whole 2520 coefficient ran at
  43,004 roots/s on the second 5080. That is 1.47x the 5070's c172 window rate less
  the 5% (30,771 / 1.05 = 29,300).
- **Reading a slow box:**
  - Power median at the power limit: the card is power-capped, which is normal; the
    5070 here runs below its 250 W.
  - SM clock well under the card's maximum, with power under the limit: a thermal or
    clock cap.
  - Utilization well under 95%: the host thread is limiting. That is stage 1's CPU side:
    a slow or shared CPU, or a loaded one (the CPU line gives the load).
- **What it doesn't measure:** stage 2/3 (sopt, ropt), about 1/50 of a job's time
  (`STANDALONE_PLAN.md`, "After M7").

**Use on a box** (after `git clone`):

    make -j CUDA=<cc> && sh tools/bench_box.sh

`<cc>` is 120 on Blackwell (the default, so plain `make -j`) and 89 on Ada. `nvidia-smi
--query-gpu=compute_cap --format=csv` gives it. One workload alone:
`sh tools/bench_box.sh c193`.

**Files.**
- `tools/bench_box.sh` is the benchmark.
- The reference runs (`build/bench_ref1`–`3`, about 5 MB each) and the trial runs were
  deleted. `sh tools/bench_box.sh` remakes them in `build/bench`.

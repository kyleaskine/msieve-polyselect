# Stage 1's kernels under ncu: why it doesn't scale with SM count (2026-12-12)

**Why.** `tools/bench_box.sh` on rented boxes (`../20261212_bench_box/`) showed bigger
cards falling short of their SM count: the second 5080 box has 84 SMs against the
5070's 48 (1.75x; 1.62–1.64x with its lower clock) and runs stage 1 at 1.38–1.42x; a
5070 Ti (70 SMs) with its clock locked at 2595 MHz ran 1.05–1.14x. Per SM and MHz the
Ada cards did 0.67–0.79 of the 5070's, the GB203 Blackwell cards 0.81–0.90. This
profiles where stage 1's device time goes on the 5070, and what limits each kernel.

**Conditions.** The user's RTX 5070 (48 SMs, 48 MB L2, 192-bit GDDR7), WSL2, CUDA 13.5,
ncu 2026.4.0. Source hash 1e230eea3709 (HEAD 6588adf), `CUDA=120`. ncu ran with
`--clock-control none`, so at the card's own clocks (SM 2.91–2.93 GHz, DRAM 13.79 GHz)
rather than ncu's default base clock; `--set basic` plus ComputeWorkloadAnalysis and
MemoryWorkloadAnalysis; 300 kernels after skipping the first 400. ncu serializes kernels
and flushes the caches between passes, so the lanes' overlap is gone and each kernel
starts with a cold L2; the shares below are of device time, not of a run's wall clock.

Two slices of bench_box's windows (`run.sh`):
- c172: AS1734's C172, a_d 2520, q 150M–151M (970 batches, 32-bit q, a 3.5M-wide p
  range).
- c217: AS4788's C217, a_d 360360, q 4.2945e9–4.2955e9 (3645 batches, across 2^32, so
  both the 32-bit-q and the wide kernels; a 53M-wide p range).

**Results** (`summary.txt`; time-weighted % of each limit's peak):

| slice | kernel | device time | SM | L2 | DRAM | issue active | occupancy | what limits it |
|---|---|---:|---:|---:|---:|---:|---:|---|
| c172 | `scatter_roots_kernel` | 43% | 37 | 71 | 53 | 10 | 85 | L2 throughput |
| c172 | transform (`k_trans_pp64_r64`) | 31% | 50 | 28 | 54 | 36 | 47 | latency, half busy (3.5 waves per SM) |
| c172 | `filter_per_bucket_kernel` | 25% | 24 | 16 | 48 | 22 | 25 | memory latency at 25% occupancy (its shared-memory hash allows 3 blocks per SM) |
| c217 | `scatter_roots_kernel` | 33% | 37 | 72 | 53 | 10 | 86 | L2 throughput |
| c217 | transform (three variants) | 44% | 78 | 8–16 | 20–23 | 59–63 | 62 | the integer pipes |
| c217 | `filter_per_bucket_kernel` | 22% | 21 | 14 | 42 | 21 | 25 | as at c172 |

The cub sort and reduce and `emit_collisions_kernel` take under 1% together.

**What it means.**
- **Half to two-thirds of stage 1's device time is limited by the L2 and memory, not the
  SMs.** The scatter, the largest kernel, keeps the L2 at 71–72% of its peak while the SMs
  issue on 10% of cycles: it is the scattered writes the option B notes found limited by
  L2 throughput (`../20261115_option_b/`). The filter waits on memory at low occupancy.
  Only the transform, 31–44% of the time, is SM work, and only on wide p ranges does it
  load the SMs (78%).
- **The L2's throughput follows the core clock.** Two rented 5070 Tis, the same card with
  the core locked at 2595 and at 1342 MHz (the second with its memory at the full 13801
  MHz), ran 1.75–1.84x apart for a 1.93x clock ratio: nearly all of stage 1, the
  L2-bound scatter included, slows with the core clock.
- **A model from these shares predicts every Blackwell box measured.** It speeds the
  scatter up by L2 size times core clock (the L2's slices, against the 5070's 48 MB), the
  filter by DRAM bandwidth, and the transform by SMs times core clock (against 48 SMs at
  2910 MHz):

  | box | SMs | L2 | GB/s | core clock | c172 model / measured | c217 model / measured |
  |---|---:|---:|---:|---:|---|---|
  | the second 5080 box | 84 | 64 MB | 960 | 2700–2730 | 1.40 / 1.38 | 1.43 / 1.42 |
  | 5070 Ti, first box | 70 | 48 MB | 896 | 2595 (locked) | 1.09 / 1.10 | 1.13 / 1.05 |
  | 5070 Ti, second box | 70 | 48 MB | 896 | 1342 (locked) | 0.63 / 0.63 | 0.65 / 0.60 |

  Within 1–2%, except the 5070 Tis at c217, both 7% under (the filter's share of c217
  isn't bandwidth-bound, DRAM at 42%, so the model is rough there). SM count alone
  would have put the 5080 box at 1.62–1.64x. So the 5070 Ti falls short of its 70 SMs
  because it has the 5070's 48 MB of L2 (a cut GB203; the 5080 has 64 MB): its scatter
  runs no faster than the 5070's at the same clock. A stock 5070 Ti (about 2850 MHz)
  would be about 1.15–1.2x the 5070. An earlier reading of the first 5070 Ti, that its
  host had lowered the memory clock, was wrong: the L2 accounts for it.
- **Ada's weaker integer path is a likely part of the Ada gap.** On wide ranges the
  transform's integer work loads the FMA pipe to 67–69% of its peak: 28–29% integer
  multiply-adds and 38–41% simple integer operations on its alulite subpipe, beside the
  ALU pipe's own 32–37%. That alulite subpipe is Blackwell's unified INT32 path: here
  it carries more than half of the transform's simple integer operations. Ada has no such
  path, so on Ada those operations would all queue on the ALU pipe (as ncu's pipe model
  for Ada has it; no Ada card was profiled). This bears on the transform only; at c172,
  where it is half busy, Ada's gap was no smaller in bench_box, so something else
  (Ada's memory systems differ too) is in it as well.
- **For renting:** L2 size, SMs and the core clock set stage 1's speed on Blackwell, the
  memory bandwidth less. A locked core clock costs nearly in proportion, because the L2
  runs on it too.

**Files.**
- `run.sh` (from anywhere: it changes to the project root) profiles both slices into
  `build/ncu_probe/` (the `.ncu-repz` reports, about 6 MB each, were deleted; the run
  takes about 4 minutes). `ncu --import build/ncu_probe/c172.ncu-repz --page raw --csv >
  c172.raw.csv` exports all 877 metrics.
- `c172.csv`, `c217.csv`: the 19 columns used, per kernel, from those exports.
- `summarize.py c172.csv c217.csv` prints `summary.txt`: per kernel, its share of device
  time and the time-weighted throughputs. The pipe split above (the fmaheavy and alulite
  subpipes) came from the full exports.

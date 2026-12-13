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
- **Half to two-thirds of stage 1's device time scales with the memory system, not the
  SMs.** The scatter, the largest kernel, keeps the L2 at 71–72% of its peak while the SMs
  issue on 10% of cycles: it is the scattered writes the option B notes found limited by
  L2 throughput (`../20261115_option_b/`). The filter waits on memory at low occupancy.
  Only the transform, 31–44% of the time, is SM work, and only on wide p ranges does it
  load the SMs (78%).
- **That accounts for most of the 5080's shortfall.** A model that speeds the scatter up
  by the GB203's memory bus (256-bit against 192, 1.33x: L2 slices go with memory
  controllers), the filter by its bandwidth (960 against 672 GB/s, 1.43x) and the
  transform by SMs times clock predicts the second 5080 box at 1.44x (c172) and 1.47x
  (c217), against 1.38 and 1.42 measured; SM count alone would predict 1.64 and 1.62. It
  is a rough model: the filter isn't bandwidth-bound (DRAM at 42–48%), so with more SMs
  it may gain more than bandwidth alone gives, which would leave more of the gap
  unexplained. The measured ratios imply the memory-bound kernels ran about 1.28x the
  5070's on the 5080 box.
- **It doesn't account for the 5070 Ti box.** The same model gives 1.32x at its locked
  2595 MHz; it ran 1.05–1.14x. Its memory-bound kernels must have run about as fast as
  the 5070's (0.9–1.03x) despite a third more memory bus. That fits a host that lowered
  the memory clock along with the core's, to save power (mining tunes did the opposite,
  a low core and a raised memory clock); bench_box didn't sample the memory clock, so
  this is untested.
- **Ada's weaker integer path is a likely part of the Ada gap.** On wide ranges the
  transform's integer work loads the FMA pipe to 67–69% of its peak: 28–29% integer
  multiply-adds and 38–41% simple integer operations on its alulite subpipe, beside the
  ALU pipe's own 32–37%. That alulite subpipe is Blackwell's unified INT32 path: here
  it carries more than half of the transform's simple integer operations. Ada has no such
  path, so on Ada those operations would all queue on the ALU pipe (as ncu's pipe model
  for Ada has it; no Ada card was profiled). This bears on the transform only; at c172,
  where it is half busy, Ada's gap was no smaller in bench_box, so something else
  (Ada's memory systems differ too) is in it as well.
- **For renting:** memory bandwidth and L2 buy stage 1 speed about as much as SMs do. A
  card's memory clock is worth checking along with its core clock and power limit.

**Files.**
- `run.sh` (from anywhere: it changes to the project root) profiles both slices into
  `build/ncu_probe/` (the `.ncu-repz` reports, about 6 MB each, were deleted; the run
  takes about 4 minutes). `ncu --import build/ncu_probe/c172.ncu-repz --page raw --csv >
  c172.raw.csv` exports all 877 metrics.
- `c172.csv`, `c217.csv`: the 19 columns used, per kernel, from those exports.
- `summarize.py c172.csv c217.csv` prints `summary.txt`: per kernel, its share of device
  time and the time-weighted throughputs. The pipe split above (the fmaheavy and alulite
  subpipes) came from the full exports.

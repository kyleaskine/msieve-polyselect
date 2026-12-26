# K-wide ILP batching in k_filter_select (2026-12-25)

Suggested by Gemini as a cheap experiment after `20261225_transform_share/` put the
selection pass at 48.7% of stage 1 device time on C217 and 60.1% on C172, with ncu
reading 53.8% memory and 23.3% compute -- below 60% on both axes, which ncu's own rule
calls latency. The chain per entry is load key (global) -> hash (ALU) -> `atomicOr`
(global), so issuing K loads before any hashing should overlap K load latencies.

## The budget is registers, and it decides most of this

A cooperative launch needs every block co-resident. `bloom_filter_blocks()` sizes the grid
from `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, which returns 6 blocks of 256
threads an SM -- 48 warps, the hardware cap -- giving 288 blocks on 48 SMs. At 8-register
allocation granularity, 48 warps x 32 threads x 40 registers = 61,440 of the SM's 65,536,
so **40 registers a thread is the ceiling**. Over it the query returns 5, the grid
narrows to 240, and 12-19 measured a narrower grid losing more than ILP is likely to win.
The shipped kernel uses 35, so there are five registers to spend.

| arm | registers | spill | SASS lines | grid |
|---|---:|---:|---:|---|
| mark 1, select 1 (shipped) | 35 | none | 1696 | 288 |
| mark 2, select 1 | 40 | none | 1960 | 288 |
| mark 1, select 2 | 38 | none | - | 288 |
| mark 2, select 2 | 40 | none | 2632 | 288 |
| mark 4, select 4 (no launch_bounds) | **52** | none | - | **192** |
| mark 4, select 1 (launch_bounds) | 40 | none | 2432 | 288 |
| mark 8, select 1 (launch_bounds) | 40 | none | 3552 | 288 |

`__launch_bounds__(kThreads, 6)` is what makes the last two possible: told the occupancy
it must reach, nvcc fits K = 4 and K = 8 in 40 registers **without spilling**
(`STACK:0 LOCAL:0`), where unconstrained it spent 52 on K = 4 and would have cost the grid
a third of its width. It is not free, though: at K = 1 registers are 35 either way but the
instruction mix differs, 1696 against 1704 SASS lines, so it is measured below rather than
assumed.

## Method

K is a build-time constant, separately for the two scans (`PS_BLOOM_ILP`,
`PS_BLOOM_ILP_SEL`), and each arm is a whole build under `BUILD=build/ilp_<tag>`.
**K = 1 compiles to the shipped kernel's exact SASS** -- 1696 lines, instruction mix
identical by `diff` -- so the control isolates the batching rather than the rewrite.

Device time from nsys/CUPTI, not wall: the question is whether the kernel itself got
faster, and CUPTI start/end cannot absorb host contention. Arms rotate who runs first each
round. `bench_box.sh`'s C172 and C217 windows, two lanes, every run gated with
`tests/gpu_free.sh`. The statistic is the median of per-round paired ratios.

**Every run's hit set was checked.** All 78 runs across the five experiments produced
5217 polynomials / `87566eaaae01` on C172 and 197 / `25dd81897c04` on C217, matching
`bench_box.sh`'s recorded hashes: the batching is exactly result-preserving, as it must be
since the marks and appends stay in program order within a thread.

Occupancy was verified from the traces rather than inferred -- `CUPTI_ACTIVITY_KIND_KERNEL`
records the launch geometry, and every arm launched **288x1x1 blocks of 256 threads**, at
35 and 40 registers a thread. So no result below is an occupancy artefact.

## The two scans go opposite ways

Ratios are baseline / arm, so above 1 means the arm is faster. `k_filter_select` device
time; the second figure is whole-run device time.

| arm | C172 kernel | C172 all | C217 kernel | C217 all | pairs |
|---|---:|---:|---:|---:|---:|
| mark 2, select 1 | **1.0439** | 1.0268 | **1.0353** | 1.0149 | 5 |
| mark 1, select 2 | 0.8805 | 0.9281 | 0.8762 | 0.9390 | 2 |
| mark 2, select 2 | 0.9109 | 0.9452 | 0.9049 | 0.9554 | 3 |

Batching the **mark** scan gains 3.5-4.4%; batching the **select** scan loses 12-14%, and
dominates the combination, which is why the first thing tried -- both at once -- read as a
10% regression and would have closed the idea wrongly.

The shapes explain it. Mark is load -> hash -> `atomicOr` and its batch carries only the
key, 2 registers an entry, with each entry's state dead straight after its mark. Select is
load -> hash -> probe -> `append`, and its batch must hold `tid`, `survived` and `h` live
across a `__ballot_sync` and an `atomicAdd` -- lengthening live ranges exactly where a
long-latency collective sits -- while its probe reads the 64 KiB dup table, which is
L1-resident and has little latency to hide in the first place.

**The rule this gives, for the rest of the filter work:** batching pays on a chain whose
latency is not already hidden and whose per-entry state dies immediately, and costs on one
that must keep several values live across a warp-wide collective.

## Going wider, and what launch_bounds is worth

With `__launch_bounds__` holding the register ceiling, K = 4 and K = 8 keep the full grid.
The mark scan only, since the select scan is settled above.

| arm | C172 kernel | C172 all | C217 kernel | C217 all | pairs |
|---|---:|---:|---:|---:|---:|
| launch_bounds alone (K = 1) | 1.0083 | 1.0029 | 1.0128 | 1.0129 | 3 |
| launch_bounds, mark 4 | **1.0468** | 1.0260 | **1.0431** | 1.0199 | 3 / 5 |
| launch_bounds, mark 8 | 0.9955 | 0.9991 | 1.0050 | 1.0130 | 3 |

The C217 mark-4 row is a separate five-round run, because the four-arm round had a
baseline spread of **13.87%** -- one round's control took 32.3 s against 28.4 and 29.5 --
which inflated every ratio in it, mark 4 included, to 1.0820. The clean five rounds give
1.0431 with a spread of 1.60% and a range of 1.0423-1.0454. **The 1.08 figure was an
artefact of the control, not a gain**; it is recorded here because a single contaminated
round is exactly the thing a median of three hides and a median of five does not.

So widening past 2 buys almost nothing (1.0439 to 1.0468 on C172) and 8 gives it back:
with 48 warps an SM already resident, thread-level parallelism is doing this work and
per-thread ILP adds instructions more than it adds overlap.

## Verdict: do not ship the batching

The best arm is a real, reproducible **1.043-1.047x on `k_filter_select`** -- but that is
**1.020-1.026x of whole-run device time**, and at the 78-80% realization this build
measured, about **1.016-1.021x of wall time**. For that it spends all five registers of
headroom on the kernel that is half of stage 1's device time, where the next change to the
filter or to item 4's neighbourhood will want them, and where going over is silent.

Not worth it. The bar set before the numbers came in was 5% on the kernel; it came in at
4.3-4.7%, and the register cost is the whole margin rather than part of it.

## One thing worth taking from it

`__launch_bounds__(kThreads, 6)` measured neutral (1.008-1.013, inside the noise either
side) and costs no registers, and it turns a silent failure into a loud one. Today
`bloom_filter_blocks()` returning 240 instead of 288 is invisible: there is no log line,
no counter and no test for it, and this experiment showed how easily a kernel edit spends
five registers. With the attribute, nvcc must meet the occupancy or spill, and a spill
shows up as `STACK`/`LOCAL` in the build. That is the project's "no silent drops" rule
applied to occupancy, and it is one line. Proposed, not shipped -- the source is reverted.

`filter_bloom_ilp.patch` holds the experiment against the shipped file, so any of this can
be rebuilt with `make BUILD=build/ilp_x NVCCFLAGS="-O2 -DPS_BLOOM_LAUNCH_BOUNDS
-DPS_BLOOM_ILP=4 -DPS_BLOOM_ILP_SEL=1"`. The eight arm build trees and the traces
(`build/ilp*`) are deleted; `ilp_ab.sh` and `ilp_sum.py` regenerate them, about 20 minutes
of GPU for a three-arm, three-round pass.

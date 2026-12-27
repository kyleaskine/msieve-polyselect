# Stage 1's pp64 record step: scale the special-q root instead of reducing it

2026-12-19. RTX 5070 (sm_120), CUDA 13.5, WSL2. Host checks at nice 19 with the user's
sievers and an msieve `-nc` linear algebra run holding the CPU and the GPU.

## What changed

The pp64 transform's record step was, for each of p's `num_roots` roots,

    value = montmul64(start_roots[k] - (q's root mod p^2), inv)

with the root reduced per record by `root_lo % pp` (plus the wide high-word ladder).
`montmul64` distributes over the subtraction, so as residues mod p^2

    montmul64(start - root, inv) == montmul64(start, inv) - montmul64(root, inv)

which buys three things:

1. the `% pp` per record is gone — `montmul64` takes any 64-bit multiplicand, so the
   record's low word goes in unreduced;
2. `montmul64(root, inv)` is computed once per record and shared by all of p's roots,
   in place of one `montmul64` per root;
3. when p has a single root, `montmul64(start, inv)` is loop-invariant over the group's
   records, so it hoists out of the record loop. That is the group that matters: of the
   C217 transform's device time 87.5% is the 1-root progressions (grid 9279), 9.0% the
   5-root (645) and 3.5% the 25-root (2); at C172, 70.6% / 21.0% / 8.4%
   (`measurements/20261212_stage1_ncu/`).

The wide high word needs `root_hi * inv` with no factor of 2^-64 of its own, so it needs
no scaled 2^64: `root_hi <= 3` for every q below 2^33 (q^2 < 2^66), which is one to three
additions of the already-live `inv`, and above that the same doubling ladder `s1_mod_wide`
uses, with `inv` in its place.

The same step went into `trans_short.h`, and `use_short_q` lost its `wide &&` gate: the
short transform's batch shape (1-3 distinct q in a batch) is as common below 2^32 as above
it — 86-92% of the C217 narrow windows have it
(`measurements/20261209_stage1_short_transform/`) — but the kernel only had `Wide = true`
instances, so narrow batches fell back to the general transform. There are now six
instances, `k_trans_pp64_short<Groups, Wide>`.

The pp32 transforms are unchanged: they are msieve's code, they only run for small jobs,
and a 32-bit modulus with 64-bit roots would need more than this identity.

## Equality

`trans_ab.cpp`: HEAD's `trans.h`/`trans_short.h` copied into a second namespace and run
beside the working tree's on the same inputs. Build and run:

    sh make_old_headers.sh           # writes trans_old.h, trans_short_old.h from f186ec0
    g++ -O2 -std=c++17 -Wall -Wextra -I../../src -I. trans_ab.cpp -o /tmp/ab && /tmp/ab 400

**This no longer compiles as written, since 2026-12-26.** Transform item 4's step 2 added a
`PpInfo` argument to `trans_pp64_r64` and `trans_pp64_r64_short`, and this tool's
`ps::s1::` calls predate it (lines 95, 99, 103, 115, 119, 160, 163, 167); the `oldv::s1::`
calls are unaffected, using the vendored headers. It is left as it was rather than updated,
because adding the argument would not restore this measurement: the working-tree side has
since changed twice more (the 12-25 Hensel lift and 12-26's R2 precomputation), so the tool
would be comparing f186ec0 against today's code, not against what was measured here. To
reproduce the result below, check the tree out at the commit this row was written against.

Result:

    trans A/B: 108000 configurations, 19602754 slots (11380091 nonzero),
    158458 with a root past 64 bits (64110 with a high word above 3),
    64800 short-transform runs, 3251017 slots also through the one-plane instances
    and 1861721 through the hoisted-start ones: every slot identical to HEAD

Coverage: narrow and wide batches, `num_roots` 1/2/5, 1/2/3/5/9 distinct q, 1/2/3 offset
planes, the quarter window, tile sizes 1/3/64, q forced to share a factor with p (zero
slots), p with p^2 below and above 2^32, the new short instances against the general
transform, and all four arms against each other: HEAD, the general instances, the
`kOnePlane` ones and the `kNR = 5` ones.

`cpu_ab.sh`: HEAD's `polyselect` against the working tree's, both `--cpu-reference`, on
the windows `tests/gate_stage1.sh` uses for its reference step plus a quarter-window, two
wide-q and a no-q-bound window; `stage1/hits.ms` compared byte for byte. Build the other
one first, then:

    git archive f186ec0 | tar -x -C DIR && make -C DIR -j
    sh measurements/20261219_stage1_record_step/cpu_ab.sh DIR/build/polyselect

    c115_r32: identical, 9 polynomials       (pp32_r32, unchanged code)
    c115_r64: identical, 33 polynomials      (pp32_r64, unchanged code)
    c115_auto: identical, 179 polynomials
    c125_pp64: identical, 15 polynomials
    c125_aprog2: identical, 16 polynomials   (two offset planes)
    c125_quarter: identical, 16 polynomials  (the quarter window)
    wide_2_32: identical, 3 polynomials      (q just above 2^32)
    wide_3x: identical, 6 polynomials        (q at 3 x 2^32, where about 9 in 10
                                              roots pass 64 bits; a 50,000-wide
                                              slice of it found none, so this uses
                                              the gate's 150,000)
    nobound: identical, 1 polynomials        (--no-q-bound past the formula)
    cpu A/B: 0 failure(s)

Both arms run at nice 19 and take about 25 minutes with the CPU shared.

The host reference (`search.cpp`) deliberately keeps the general instances, so
`make gate-stage1`'s reference step is an independent check of the one-plane and
hoisted-start instances the GPU launches rather than a comparison of each against itself.

`tests/test_stage1.cpp`'s short-transform check is now parameterised on `Wide` and on
roots per p (1, 2, 5; `entries` went from 8 to 16 to fit five), so it runs 18
configurations rather than 3, each against the general transform, against the one-plane
and hoisted-start instances, and against exact 128-bit arithmetic.

## Two template parameters the record step needed

An outside review of the diff (Gemini, relayed by the user) found that the register
growth was not the record step at all, and that the five-root group was not getting the
hoist. Both checked out on the real kernels.

**kOnePlane.** The record step writes either one centred value or `num_aprog_vals` planes
`aprog_stride` apart. Keeping that choice as a runtime branch inside the record loop is
what costs the registers: with the multi-plane loop templated away, ptxas drops the
one-plane instances to 40-56 registers. A batch gets more than one plane only when its
special-q could not fill it (`search.cpp:484` tops every batch up to `max_batch_size`,
and `num_aprog_vals > 1` needs `batch_size < max_batch_size / 3`), so on a job big enough
for stage 1 time to matter every batch is single-plane; small jobs and the tail batch of
a q range take the `kOnePlane = false` instance at the old count.

**kNR.** `montmul64(start, inv)` was hoisted out of the record loop only for a
single-root p. With the root count a template parameter the five-root group hoists five
scaled starts into registers as well, turning six `montmul64`s a record into one. 1 needs
no template (the runtime branch already reaches 40 registers) and 25 would not fit, so
the only hoisted instance is five, and only together with `kOnePlane`: the two multi-plane
instances reached 128 registers for a third of the occupancy.

## Registers

ptxas `-v`, no spills anywhere. Occupancy is the ceiling at 256 threads a block on
sm_120 (65536 registers an SM, 48 warps).

| instance | HEAD | record step alone | with both | occupancy |
|---|---|---|---|---|
| `pp64_r64<false>` one plane | 64 | 80 | **48** | 66.7% → 83.3% |
| `pp64_r64<false>` one plane, 5 roots | 64 | 80 | **48** | 66.7% → 83.3% |
| `pp64_r64<true>` one plane | 64 | 80 | **56** | 66.7% → 66.7% |
| `pp64_r64<true>` one plane, 5 roots | 64 | 80 | **64** | 66.7% → 66.7% |
| `short<1,false>` one plane | — | 80 | **40** | → 100% |
| `short<1,false>` one plane, 5 roots | — | 80 | **40** | → 100% |
| `short<2,false>` one plane | — | 72 | **48** | → 83.3% |
| `short<3,false>` one plane | — | 80 | **48** | → 83.3% |
| `short<1,true>` one plane | 56 | 72 | **40** | 66.7% → 100% |
| `short<1,true>` one plane, 5 roots | 56 | 72 | **52** | 66.7% → 66.7% |
| `short<2,true>` one plane | 64 | 72 | **40** | 66.7% → 100% |
| `short<2,true>` one plane, 5 roots | 64 | 72 | **56** | 66.7% → 66.7% |
| `short<3,true>` one plane | 72 | 72 | **56** | 50% → 66.7% |
| `short<3,true>` one plane, 5 roots | 72 | 72 | **64** | 50% → 66.7% |
| any, several planes | 64-72 | 72-80 | 72-80 | cold path |

24 pp64 instances in all, and `stage1_gpu.cu` takes 18 s to compile.

Every hot instance is now at or above HEAD's occupancy class. One trade looked left for
the A/B to settle: **for a wide batch, hoisting the five roots costs occupancy** on
`short<1>` and `short<2>` (100% to 66.7%) in exchange for four fewer `montmul64`s a
record, where narrow batches get the hoist free.

**Measured, that trade does not exist** ("The three questions" below): achieved occupancy
on a wide window is 54-59% for every one of these instances, below even NR5's 66.7%
ceiling, and the NR5 instances achieve *more* than the NR0 ones. The percentages in this
table are ceilings from the register count at 256 threads, not predictions -- read them as
a guard against spilling and against dropping an occupancy class, and let ncu say what the
kernels actually reach.

An earlier version of the record step carried a scaled high word (`inv * 2^64`, from
`r2 = 2^128 mod p^2`) and reached 96 registers in `short<3, true>`; dropping it for the
`root_hi <= 3` additions brought that to 72, and `kOnePlane` to 56.

## Gain: instructions

`record_loop.cu`, an isolated record loop at `-arch=sm_120 --fmad=false` with
`#pragma unroll 1`, SASS counted between the loop's branch target and its backward
branch: 122 -> 40 instructions for 1 root, 261 -> 81 per record for 5 roots (3.0x, 3.2x).

In the real kernels the clean signal is the 64-bit division subroutine. nvcc's inline fast
path for `%` is guarded by `(a >> 32) | (n >> 32) != 0`, so every pp64 batch takes the
54-instruction `CALL.REL.NOINC` with its `BSSY`/`BSYNC` pair. Call sites:

| kernel | HEAD | now |
|---|---|---|
| `k_trans_pp64_r64<false>` | 8 | 4 |
| `k_trans_pp64_r64<true>` | 35 | 18 |
| `k_trans_pp64_short<1, *>` | 14 | 9 wide, 2 narrow |
| `k_trans_pp64_short<2, *>` | 27 | 14 wide, 3 narrow |
| `k_trans_pp64_short<3, *>` | 30 | 19 wide, 4 narrow |

Static code grows (2208 -> 2688 instructions in `pp64_r64<false>`) because the montmuls
inline where a division call used to stand; the executed path per record is what shrinks.

## The GPU: equality, then time

Run 2026-12-19 on the RTX 5070 (sm_120, CUDA 13.5, WSL2), every run gated with
`sh tests/gpu_free.sh &&`. The card had been held all session by msieve `-nc`; a VS Code
session then held about 2 GiB of it, which the gate's memory limit caught.

### Equality

`make test-gpu`: 3 test programs, 0 failed. `make gate-stage1`, all six steps, 13
minutes, **0 failures**:

- golden: `c157_420`, `c194_60060_q1e6_aprog2` and `c194_60060_q1e8` identical to the
  msieve-s goldens (`ef7d7676...`, `feffb0c3...`, `1b844cba...`). The `aprog2` window is
  the one that exercises `kOnePlane = false`.
- caps: identical under tiny capacities, with 2 bucket and 2 candidate replays taken.
- reference: `c115_r32`, `c115_r64`, `c115_auto`, `c125_pp64` and `c125_aprog2` identical
  to the CPU reference. The host reference stays on the general instances, so this
  cross-checks the specialized kernels rather than comparing each against itself.
- lanes: one lane and three lanes reproduce the golden hash.
- wide and nobound: 7892 admitted collisions at 2^32, 3 x 2^32 and 10x the formula's
  bound, none sharing a factor with q, none failing Kleinjung's check; both reference
  windows identical.

All ten runs of the timing A/B below also matched the 5070's committed `hits.ms` sha256
on all three workloads, so a value change would have voided the timing rather than pass
quietly.

### Transform kernel time

Wall clock cannot resolve this change: the CPU carried the user's `ecm` and PARI jobs at
load 5.5-22.6 on 16 threads, and the per-arm spread was 3-8% CV against an effect of a
few percent. Kernel durations are immune to that, so the measurement that settles it is
ncu, `--metrics gpu__time_duration.sum`, over the same launch window in both arms
(`--launch-skip 300 --launch-count 900`, one lane; both arms issue the same 300 transform
launches over the same 100 batches, so the windows are comparable):

    ncu --metrics gpu__time_duration.sum --launch-skip 300 --launch-count 900 --csv \
        build/polyselect stage1 --run-dir DIR --dev 0 --n "$n" --coeff-list FILE \
        --qmin 4292000000 --qmax 4292600000 --lanes 1

The engine kernels (`scatter_roots_kernel`, `filter_per_bucket_kernel`,
`emit_collisions_kernel`, the cub sorts) are untouched by this change, so their old/new
ratio is the control: it measures clock drift between the two profiling processes, and
without it two of these three numbers would be wrong.

| window | transform old | new | raw | control | corrected | transform share |
|---|---|---|---|---|---|---|
| c217, q below 2^32 | 219.32 ms | 178.23 ms | 1.23x | 1.004x | **1.22x** | 43.8% |
| c217, q above 2^32 | 145.88 ms | 128.96 ms | 1.13x | 1.000x | **1.13x** | 45.3% |
| c172 | 69.94 ms | 64.01 ms | 1.09x | 1.052x | **1.04x** | 30.3% |

c172's raw 1.09x is mostly drift. Note also that c217's advertised "40% of q above 2^32"
is spread over its whole 4.292e9-4.297e9 window: 2^32 is 4.294967e9, so a window taken
from the low end is entirely narrow. The first row above is that low end, the second a
window from 4.295e9.

### The three questions

1. **Does it pay on wall time? Yes: 1.054x on c217, 95% CI 1.047-1.062**, and it is
   capped low. The collision engine is 55-70% of stage 1 GPU time (c217 logs:
   `engine 94.292 s` summed over two overlapping lanes against 85.5 s wall), so the
   transform is a minority phase. Amdahl on the profiled mix gives a whole-GPU-time
   ceiling of **1.09x on c217 and 1.03x on c172**, and the measured wall-clock gain
   realizes about 57% of that -- the rest is host time and lane overlap. A 3x faster
   record loop inside a minority phase was always going to deliver single digits overall;
   the earlier "3-5x" framing was about transform time, not stage 1. The eight-pair
   counterbalanced run is in "The wall clock, measured quiet" below; the first five-pair
   run, taken under load 5.5-22.6, could not resolve it (c217 1.054x, c193 1.016x,
   c172 0.986x, at 3-8% CV an arm) and is kept in `gpu_ab_pairs.txt` only as the record of
   why a quiet rerun was needed.
2. **Do the narrow short instances pay?** Yes, and they are the larger half of the win.
   On the narrow c217 window the old build ran `k_trans_pp64_r64<0>` for every batch; the
   new build runs `short<2,0,1,0>`, `short<1,0,1,0>` and their NR5 variants, for 1.22x.
   That gain is Item 2's, not the record step's: c172, whose batches carry more than three
   distinct q and so keep the general kernel (4 short launches in 900), gains only 1.04x.
3. **Does the five-root hoist pay on a wide batch? Yes -- keep it.** The register table's
   worry does not survive contact with hardware. Achieved occupancy
   (`sm__warps_active.avg.pct_of_peak_sustained_active`) on the wide window:

   | instance | regs | ceiling at 256 threads | achieved |
   |---|---|---|---|
   | `short_wide` (HEAD) | 56 | 66.7% | 45.7% |
   | `short<1,1,1,0>` | 40 | 100% | 53.6% |
   | `short<1,1,1,5>` | 52 | 66.7% | **58.8%** |
   | `short<2,1,1,0>` | 40 | 100% | 54.8% |
   | `short<2,1,1,5>` | 56 | 66.7% | **59.4%** |

   Every instance achieves 54-59%, below even the NR5 ceiling of 66.7%, so the register
   count is not the binding constraint -- and the NR5 instances achieve *more* occupancy
   than the NR0 ones they were feared to undercut, having fewer memory operations a
   record. The one-line restriction to narrow batches is **not** wanted. The theoretical
   ceilings in "Registers" above are a guard against spilling, not a prediction of
   achieved occupancy; treat them that way.

### The wall clock, measured quiet

Eight counterbalanced pairs on c217 (odd pairs old-then-new, even pairs new-then-old),
load 2.1-6.5 throughout, every run's hit set matching the 5070 reference:

| pair | old (s) | new (s) | old - new |
|---|---|---|---|
| 1 | 87.1 | 83.0 | 4.1 |
| 2 | 87.6 | 83.4 | 4.2 |
| 3 | 87.4 | 83.3 | 4.1 |
| 4 | 86.7 | 82.5 | 4.2 |
| 5 | 88.2 | 84.5 | 3.7 |
| 6 | 88.8 | 82.9 | 5.9 |
| 7 | 89.1 | 84.1 | 5.0 |
| 8 | 87.9 | 82.9 | 5.0 |

Mean difference **4.53 s** (sd 0.72, se 0.25) on an 87.9 s baseline: **1.054x, 95% CI
1.047-1.062**, t = 17.9 on 7 df. All eight differences are positive, and the two arms'
ranges are disjoint (old 86.7-89.1, new 82.5-84.5), so the sign test alone gives p =
1/256. Contrast the first attempt under load, where the same 5% effect sat inside a 3-8%
CV an arm and c172 came out at 0.986x: **the pairing is what makes a few percent
measurable, and only once the machine is quiet.** Counterbalancing matters for the same
reason -- in pair 6 the load rose from 2.91 to 3.10 between the arms, and in pair 7 from
5.22 to 6.05; fixed old-then-new ordering would have charged all of that drift to the new
arm.

## Where the next work is

This measurement's most useful by-product is a bound on its own item. The transform is
30-45% of stage 1 GPU time and the collision engine 55-70%, so **the engine, not the
transform, is where the remaining stage 1 time is**, and `scatter_roots_kernel` alone
(165 ms of the c217 window's 500, L2-bound at 71-72% of peak per
`measurements/20261212_stage1_ncu/`) is larger than everything this change touched. The
cooperative chunked L2-resident filter is the item that can move stage 1 by more than
single digits.

### Where the transform's remaining time goes, measured

Asked after the fact, because a review argued the record loop is now a small slice and the
rest is per-p setup. It is, and by more than the review's estimate. On the wide C217 window
(`--launch-skip 300 --launch-count 300`, one lane), the transform runs at **13.0% of DRAM
peak and 44.5% of SM peak**, so writing `roots_out` is at most 13% of its time and ~87% is
per-p setup plus the record loop -- the review put that at ~70%. (`dram__bytes_read.sum`
and `dram__bytes_write.sum` are `n/a` on sm_120; the throughput ratios are what answer this.)

Issue-slot utilization then says what kind of limit each kernel is under:

| kernel | time (ms) | issue % of cycles | achieved occupancy | DRAM % of peak |
|---|---|---|---|---|
| `scatter_roots_kernel` | 53.61 | **11.0** | 85.1% | 53.1 |
| `short<2,1,1,0>` | 48.46 | 44.6 | 54.7% | 9.1 |
| `filter_per_bucket_kernel` | 35.81 | 22.1 | 24.6% | 38.9 |
| `short<1,1,1,0>` | 13.57 | 42.6 | 53.3% | 11.0 |
| `short<2,1,1,5>` | 3.85 | **63.9** | 59.4% | 56.6 |
| `short<1,1,1,5>` | 1.07 | 60.8 | 58.3% | 58.9 |

Three readings, in order of what they are worth:

1. **`scatter_roots_kernel` is the best target in stage 1**, and it is not the transform.
   It is the largest kernel here (53.6 ms of ~157 ms), holds 85% occupancy, and still
   issues on **11% of cycles** at 53% of DRAM peak: warps resident and waiting, the
   signature of a memory-latency bound. That agrees with
   `measurements/20261212_stage1_ncu/` (L2 at 71-72%, SMs issuing on 10% of cycles) and is
   exactly what an L2-resident cooperative filter is for.
2. **The transform's dominant instances issue on 43-45% of cycles**, so there is real but
   bounded headroom from cutting instructions (item 4's Hensel `modinv32`, precomputed
   R1/R2, `kAlwaysCoprime`). They are neither DRAM-bound (9-11%) nor issue-saturated.
3. **The five-root instances show what good looks like here**: 61-64% issue against the
   NR0 instances' 43-45%, more work per record with fewer dependent stalls. A third
   independent reason the hoist stays.

Sizing item 4 from this, with the realization factor this change measured (5.15% of wall
time for an 8.3% GPU-time saving, so 62%): a **1.5x** transform -- halving the setup
instruction count, which 43-45% issue makes the plausible end rather than 1.8-2x -- takes
15.1% of GPU time on wide C217 and about **1.10x off wall time**. A 2x transform would give
1.16x. Against that, `scatter_roots_kernel` at 34% of this window's GPU time and 11% issue
has more room in one kernel than the whole transform has left.

Two device attributes the cooperative filter needs, queried on this card (sm_120, CUDA
13.5, WSL2):

| attribute | value |
|---|---|
| `cudaDevAttrCooperativeLaunch` | **1** (supported under WSL2; no CUDA Graph fallback needed) |
| `cudaDevAttrL2CacheSize` | 50331648 (48 MiB) |
| `cudaDevAttrMaxPersistingL2CacheSize` | 31457280 (30 MiB) |
| `cudaDevAttrMaxBlocksPerMultiprocessor` | 24 |
| `cudaDevAttrMultiProcessorCount` | 48 |

**`cudaDevAttrMaxBlocksPerMultiprocessor` is not the cooperative grid bound.** A
cooperative launch needs every block co-resident, and the real cap is warps: 48 warps an SM
x 48 SMs = 73,728 threads. Smoke-tested with `cudaLaunchCooperativeKernel` and 32
`grid.sync()`s, on a kernel with no register pressure:

| threads a block | blocks an SM | cooperative grid |
|---|---|---|
| 128 | 12 | 576 |
| 256 | 6 | **288** |
| 512 | 3 | 144 |

288 blocks x 256 threads launched and synced correctly; 336 blocks returned `too many
blocks in cooperative launch`, so the limit is enforced rather than advisory, and WSL2 does
not get in the way.

**Two cooperative lanes share the GPU.** This was the open architectural question: a
cooperative grid needs every block co-resident, while stage 1 runs two lanes on separate
streams precisely so one lane's syncs leave the GPU to the other
(`measurements/20261114_stage1_gaps/`). Two cooperative launches of 144 blocks each, one per
stream, both return `no error`, co-reside and make progress together:

| arrangement | blocks | work | time (best of 3) |
|---|---|---|---|
| one half grid | 144 | W | 4.98 ms |
| two half grids, separate streams | 144 + 144 | 2W | **8.11 ms** |
| one full grid | 288 | 2W | 8.35 ms |

Two lanes do twice the work in 1.63x the time -- serialization would be 9.96 ms -- and the
two-lane arrangement is if anything cheaper than putting the same work in one grid. So a
cooperative filter does not break the lane design.

Two cautions on that number. The probe kernel is pure ALU and already saturates at 144
blocks (3 blocks an SM, 24 warps), which caps the gain; a filter bound by memory latency,
like `scatter_roots_kernel` at 11% issue, has idle issue slots and should overlap *better*
than this. And a first attempt at this measurement was worthless: with the inner loop
`v = v * 1664525 + 1013904223`, nvcc folded 20,000 compositions of an affine map into one,
so the kernel ran in 0.2 ms and the "result" was launch-overhead noise that read 1.14x on
one run and 1.82x on the next. The loop above uses xorshift, which is not collapsible. Check
that a timing probe's work survives the optimizer before trusting its verdict. `filter_per_bucket_kernel` is 40 registers and 1120 B of shared memory,
which still reaches 6 blocks an SM at 256 threads, so a cooperative filter in that budget
keeps the full 288 and the registers are not what binds. At most 30 MiB of the 48 MiB L2
can be pinned as persisting -- the window a chunked filter has to fit its working set into.

## Side probes, for the follow-up items

- `euclid.cpp`: `modinv64` mod p^2 at p about 2^27 takes 30.5 Euclid steps and 72.4
  subtracts; `modinv32` mod p takes 15.0 and 34.3. A Hensel lift from the 32-bit inverse
  is about 2x cheaper before divergence, which is the next transform item.
- `hensel_seed.cpp`: the division-free seed for that lift (`u_hi = u >> 32`, then
  `t + u_hi mod p`) is exact on 324,332 random (p, u) pairs with p from 2^16 to 2^27 and
  `gcd(u, p^2) = 1`: no `u_hi >= p`, no 32-bit overflow, no wrong seed. Writing the sum as
  `uint32_t s = t + u_hi; if (s < t || s >= p) s -= p;` removes the p < 2^31 precondition.
- `cudaDevAttrCooperativeLaunch` is **1** on this card, queried 2026-12-19: see "Where the
  next work is" above for it and the L2 figures the cooperative collision filter needs.

## Files and clean-up

`trans_ab.cpp` (the four-arm slot comparison), `cpu_ab.sh` (the nine end-to-end windows),
`gpu_ab.sh` (the paired GPU timing, counterbalanced, over `tools/bench_box.sh`'s three
workloads), `make_old_headers.sh` (writes the old transforms into namespace `oldv` for
`trans_ab.cpp`), `record_loop.cu` (the isolated record-loop SASS probe), `euclid.cpp` and
`hensel_seed.cpp` (the side probes). The generated `trans_old.h`/`trans_short_old.h` and
the HEAD build tree are not kept: regenerate them with `make_old_headers.sh` and the
`git archive` line above.

The per-instance register and occupancy tables come from the shipped binary, not a probe:

    cuobjdump -res-usage build/polyselect | grep -A1 k_trans_pp64

24 instances, all with `STACK:0 LOCAL:0`. The template arguments are in the mangled name:
`ILj1ELb0ELb1ELj0E` is `short<Groups = 1, Wide = false, OnePlane = true, NR = 0>`.

The GPU measurements keep their data, not their bulk: `gpu_ab_pairs_quiet.txt` is the
eight-pair counterbalanced c217 A/B that settled the wall-clock number,
`gpu_ab_pairs.txt` the earlier five-pair run taken under load (old-then-new ordering,
before `gpu_ab.sh` was counterbalanced; kept as the record of why the rerun was needed),
`ncu_kernels.txt` the per-kernel tables for all three windows, and `ncu_agg.py` the
aggregator that produced them from ncu's CSV (it finds the `"ID"` header after the
program's own stdout, decodes the template arguments, and prints the engine-kernel
control). The ncu CSVs themselves were not kept.

Scratch deleted after this was written: `build/cpu_ab`, `build/gpu_ab`, `build/ncu`, the
ptxas and SASS dumps, and `build/ab_old` (the `f186ec0` build) once the counterbalanced
rerun was done. Rebuild that tree with the `git archive` line above if it is needed again.

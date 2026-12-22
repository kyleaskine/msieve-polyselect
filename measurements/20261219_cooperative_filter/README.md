# The cooperative collision filter, step 1: the duplicate Bloom is exact, and its sizing rule

`measurements/20261208_stage1_collision_replay/` closed the collision-throughput experiment
because the 16 MiB two-bit table won engine device time and still lost stage 1 wall time
(C194 +22.49%, C217 +4.75%, all six pairs), mostly on launch count: 204,357 launches against
packed's 14,595 on C194, about 126 a batch. A cooperative launch collapses those to one a
batch, which is why the idea is worth reopening. Two measurements come first, before any
production code: `measurements/20261219_l1_bloom_probe/` showed a 64 KiB table is 100%
L1-resident and 6.71x cheaper a random probe than a 16 MiB one, and this one shows the
filter built on it loses nothing.

## What is prototyped

`bloom_proto.cu`, standalone, one cooperative launch:

- **`seen[]`**, 2^27 one-bit cells (16 MiB) in L2. Each entry does one `atomicOr`.
- **`dup[]`**, two 2^18-bit halves (64 KiB total) in L1. An entry that finds its `seen` bit
  already set -- a second arrival -- sets one bit in each half.
- **Select reads only the 64 KiB Bloom**, never the 16 MiB table. That is the point: the old
  Select pass probed 16 MiB at random for every entry.
- **Plain coherent loads, never `__ldg`.** `ld.global.nc` promises read-only for the
  kernel's life and is not invalidated at a `grid.sync()`, so it is unusable here; the L1
  probe showed coherent loads hit L1 at 100% anyway, so there is no cost.
- **Hash-range slicing.** For `P = 2^slice_bits` the kernel runs P passes over the record,
  pass `s` handling only entries whose top hash bits equal `s`.

Bit fields come from two mixers so they need no shared budget: `h = bl_hash(key, record)`
gives the slice (top bits) and the `seen` cell (bits [60:34], disjoint from the slice so a
slice still spans the whole table), and `g = bl_mix2(h)` gives two independent 18-bit Bloom
indices.

## Why slicing cannot lose a collision

Both members of a colliding pair have the same key and the same record, so the same `h`,
so the same slice and the same cells. `atomicOr` on a `seen` word is totally ordered, so of
any two entries in one cell exactly one sees the bit clear; the other sets both Bloom bits
before the grid syncs. Select then tests bits derived from `h`, which both members share, so
both survive. An unrelated entry aliasing the same `seen` cell can only add a false
positive. This rests on one invariant: **a pass covers one complete q-root record, all its
offset planes, never a part of one.** `replay.cuh`'s `select_full` already works that way
(`record_size = in.size / num_records`, cleared between records), so the production design
inherits it rather than adding it.

## Exactness

Every configuration below was checked against an exact host multiset -- every entry whose
key occurs more than once in the record must survive -- with pairs planted half a record
apart so they span the plane stride rather than sitting adjacent, and a second record present
so a failure to clear would show up:

| entries x planes | P | must survive | false negatives |
|---|---|---|---|
| 1,000 x 1 | 1 | 100 | 0 |
| 1,000 x 3 | 1 | 100 | 0 |
| 1,000 x 1 | 2 | 100 | 0 |
| 1,000 x 3 | 4 | 100 | 0 |
| 1,000 x 3 | 8 | 100 | 0 |
| 50,000 x 2 | 1 | 1,000 | 0 |
| 50,000 x 2 | 4 | 1,000 | 0 |
| 200,000 x 1 | 2 | 2,000 | 0 |

**Zero false negatives everywhere**, including at P = 8 and across three offset planes.

## The sizing rule, measured

Survivor rate against record size, 200 planted pairs so the rate is dominated by `seen[]`
aliasing, which is what the model predicts (second arrivals ~ N^2/2M, Bloom fill
1 - e^(-D/2^18), false positives fill^2):

| record | predicted P=1 | measured P=1 | measured P=2 | measured P=4 |
|---|---|---|---|---|
| 2.0M | 1.04% | 1.068% | - | - |
| 2.9M (C217 today) | 2.31% | 2.376% | - | - |
| 4.0M | 5.48% | 5.527% | 1.058% | 0.397% |
| 5.0M | 10.4% | 10.438% | 1.659% | 0.518% |
| 10.0M | 57.8% | **57.828%** | **10.457%** | 1.634% |

The model is right to three figures, and the cliff is real: a 10M-entry record at P = 1
returns 58% of its entries, which would be catastrophic.

**One correction.** The review's table put a 10M record at P = 2 at 5.48%; measured it is
10.457%. 10M at P = 2 is 5M a slice, and the 5M P = 1 rate is 10.438% -- the 5.48% figure is
the 4M row. The rule is therefore not "P = 2 above 3.5M" but

    P = 2 ^ ceil(log2(record_entries / kMaxSliceEntries)),  kMaxSliceEntries ~ 3.0M

which gives P = 2 at 4M and 5M, and **P = 4 at 10M** (2.5M a slice, measured 1.634% against
1.63% predicted). At the threshold itself the rates are 2.575% at 3.0M and 3.829% at 3.5M,
both still under the two-bit table's measured 4.59% on C217, so `kMaxSliceEntries` anywhere
in 3.0-3.5M is defensible; past 3.5M the fill-squared term takes over quickly (5.527% at
4.0M). Sizing P off the record rather than off a single threshold is what keeps
every slice under the cliff. This matters now because item 4's `kPScale` sweep (4, 6, 10) is
expected to push C217's record from 2.9M into the 3.8-4.6M range.

## What this does not settle

The survivor rates above are false-positive-dominated by construction (200 true pairs), so
they validate the model, not an end-to-end survivor count; C217's real figure includes its
true duplicates, which took the two-bit table to 4.59%. Timing here is meaningless -- 1.1 to
3.8 ms a record with the CPU carrying an msieve filtering run, and the kernel includes a full
16 MiB clear a slice that the production design should narrow. Nothing is wired into the
replay harness yet, so there is no device-time or wall-time comparison against packed, and
that comparison has to be **paired two-lane wall clock**, since device time is exactly what
misled the first experiment.

## In the replay harness, on real transform output

The engine is now a fourth arm in `measurements/20261208_stage1_collision_replay/`
(`bloom.cuh`, plus `ReplayMode::CountingBloom`/`CompareBloom`, a `counting_bloom` scratch and
the `count-bloom`/`compare-bloom` modes). It reuses that harness's
`replay_candidate_groups` + radix sort + `replay_emit_grouped` tail unchanged, so only
selection differs and the comparison is like for like. `seen[]` is the existing 16 MiB
`counts` buffer read as 2^27 one-bit cells; only the 64 KiB `dup` buffer is new.

**Building it needed one fix to the harness itself**: `generate.py`'s anchor
`const bool use_short_q = wide && ...` no longer existed, because commit a52c481 removed the
`wide &&` gate. The harness could not build against HEAD at all. It now accepts either
spelling.

### Correctness

- The harness's synthetic case: **17 exact pairs, matched**, with the slice cap forced to 8
  entries so its 27-entry record runs at **P = 4**.
- `compare-bloom` runs packed and the Bloom on every batch and compares the emitted
  collisions. C194 (`a_d` 60060, q 1e8-1.002e8): 19 collisions, identical. C217
  (`a_d` 332640, q 2^32-2^32+2e5): **282 batches, every one wide, 9,780,964,465 entries**, 2
  collisions, identical. Hit hash `1accb1ca20e5...` matches packed and the two-bit table.

### Survivors and device time, C217 window

| engine | engine ms | survivors | rate of 9.78 G entries |
|---|---|---|---|
| packed | 903.1 | - | - |
| count-full, the two-bit table | 711.9 | 449,215,977 | **4.59%** |
| count-bloom, cooperative | **704.5** | 69,295,270 | **0.709%** |

The 4.59% reproduces this harness's recorded C217 survivor rate exactly. **Survivors fall
6.48x**, much more than the 2x the review projected: `seen[]` has 2^27 one-bit cells against
the two-bit table's 2^26 two-bit cells, so half the aliasing, and the two-hash Bloom then
filters again.

**Warp-ballot compaction was not optional.** The first version appended each survivor with
its own `atomicAdd` on one counter -- 69.3M contended atomics -- and came in at 809.2 ms,
*slower* than the table it replaces. One `atomicAdd` a warp instead took it to 704.5 ms.

**The survivor count is nondeterministic; the output is not.** It moved between 69,294,048
and 69,295,998 across runs, because a false positive appears when an unrelated entry wins the
`atomicOr` race in a `seen` cell and sets Bloom bits for its own hash, which depends on
scheduling. Every run emitted byte-identical collisions, so the ordering policy is
unaffected, but survivor buffers must be sized against a bound rather than a repeatable count.

### In-kernel pass 2

Pass 2 re-runs the same filter over pass 1's survivors with an independent salt, inside the
same cooperative launch, and hands its output to the sort by swapping buffer handles rather
than copying up to 277 MB of indices. Records are mixed in pass 2, which costs nothing: a
pair shares key and record, so it shares the salted hash and the cells, and an alias across
records can only add a false positive. The record comes back from the entry's position.

| engine | engine ms | survivors | rate of 9.78 G entries |
|---|---|---|---|
| packed | 903.1 | - | - |
| count-full, the two-bit table | 711.9 | 449,215,977 | 4.59% |
| count-bloom, pass 1 only | 704.5 | 69,295,270 | 0.709% |
| **count-bloom with pass 2** | **678.1** | **425,658** | **0.00435%** |

**1,055x fewer survivors than the two-bit table**, with a peak of 1,699 a batch, and the same
hit hash throughout. The CUB sort now orders 425 thousand indices instead of 449 million.
That peak also settles the review's "bonus v2" question in advance: 1,699 is far inside the
65,536 it wanted for emitting collisions from an in-kernel chained hash table, so that step
is viable whenever it is worth building.

**A warp-synchronisation bug worth recording.** `bloom_append` first had every lane with a
non-empty ballot execute `__shfl_sync(mask, ...)`, including lanes not named in `mask`. That
is undefined, and only lanes in the mask may take part. It ran without complaint through
pass 1 and trapped as "an illegal instruction was encountered" as soon as pass 2 exercised
it. Guarding the whole shuffle behind `if (survived)` fixes it. A warp intrinsic that appears
to work is not evidence that its mask is right.

### What device time does not say

Device time is a near tie with the two-bit table, and that is not where the cooperative
design is supposed to win: it wins on *launches*, which is what cost the first experiment its
wall time (204,357 launches against packed's 14,595 on C194, and 66,919 on C217). The Bloom
issues one cooperative launch a batch plus the shared sort-and-emit tail. Pass 2 took it to 678.1 ms, 1.33x
packed. The remaining device time is not the sort or the clears -- roughly 110 ms of the 678
is the 16 MiB clear a record, and the floor is set by streaming `root_array` twice, once to
mark and once to select, about 78 GB a pass on this window, which a `grid.sync()` between the
phases makes unavoidable in this shape.

## The two-lane wall clock, the verdict the first experiment turned on

Wall time at two lanes is what closed the two-bit table's case: packed won all six of its
pairs. `wall_ab.sh` reruns that comparison on the same two windows with three arms, rotating
the arm order each round. Every arm emitted the same polynomials and the same hit hash in
every round (134 polys on C194, 12 on C217), so this is a throughput comparison between
engines that agree.

Five rounds, arm order rotating, two lanes:

| workload | engine | median | best | worst |
|---|---|---:|---:|---:|
| C194 | packed | 7.58 | 7.10 | 8.17 |
| C194 | the two-bit table | 9.46 | 8.53 | 11.64 |
| C194 | **cooperative Bloom** | **6.20** | **6.11** | **6.81** |
| C217 | packed | 14.81 | 14.27 | 19.50 |
| C217 | the two-bit table | 17.07 | 14.75 | 20.14 |
| C217 | cooperative Bloom | 14.81 | 12.93 | 23.47 |

**The two-bit table reproduces its recorded loss** -- 0.80x packed on C194 and 0.87x on C217 --
which is the control that says the method still measures what it measured in December. The
Bloom reverses it on C194: paired by round it beat packed **in all five**, at 1.228x, 1.154x,
1.163x, 1.165x and 1.209x, a median of **1.165x**. C217 was a tie with a suspiciously wide
spread, so it got eight more pairs of its own under steadier load.

### C217, eight more pairs, and the spread is not noise

| engine | median | best | worst | spread |
|---|---:|---:|---:|---:|
| packed | 14.511 | 13.830 | 14.910 | **1.08 s** |
| cooperative Bloom | 14.397 | 13.426 | 17.481 | **4.06 s** |

Per round the ratio ran 1.031, 0.843, 1.018, 0.964, 0.973, 1.091, 0.844, 1.061: a median of
0.996, a tie. But the Bloom's times are bimodal -- six rounds at 13.4-14.7 s and two at
16.4-17.5 s -- while packed's eight land inside 1.08 s of each other.

Load average does not line up with it: the worst Bloom round, 17.481 s, ran at the lowest
load of any Bloom run (6.00), and the best, 13.426 s, at the highest (8.99). From that I
concluded the spread was structural -- that a cooperative launch needs every block co-resident,
that 288 blocks of 256 threads is 73,728, which is 48 warps on each of 48 SMs and so the whole
card, and that two lanes each asking for the card must therefore serialize. **That conclusion
was wrong, and the next measurement is what showed it.**

### Grid size: the half grid is much worse, and the spread was noise

`REPLAY_BLOOM_BLOCKS` sets the cooperative grid explicitly, clamped to what the occupancy
query allows. If serialization between two full grids were the problem, half a grid each --
both lanes resident at once -- should help. Six rounds on C217, two lanes, arm order rotating,
all three arms emitting the same 12 polynomials and the same hit hash:

| engine | median | best | worst | spread |
|---|---:|---:|---:|---:|
| packed | 15.236 | 14.101 | 16.888 | 2.79 s |
| **Bloom, 288 blocks** | **13.547** | **13.221** | 15.629 | 2.41 s |
| Bloom, 144 blocks | 18.405 | 17.923 | 21.244 | 3.32 s |

**The half grid lost every round**, at 0.739, 0.840, 0.667, 0.698, 0.757 and 0.738 of the full
grid: a median of **0.738**. Halving the grid halves the warps available to hide latency over
9.78 G entries, and that costs far more than any overlap it buys. The full grid is the right
size, and "make both lanes co-resident" is a dead end.

It also settles the spread. **In this run it was packed that was bimodal** -- three of its six
rounds came in over 16 s (16.454, 16.204, 16.888) while the Bloom's six sat inside 2.41 s. In
the previous run the roles were exactly reversed. A disturbance lands on whichever arm is
running when it happens, so the asymmetry in the eight pairs was chance, and load average is
too coarse a proxy to have ruled that out. The spread is environmental: this machine was
filtering an msieve job throughout.

### What the three C217 runs say together

| run | pairs | packed median | Bloom median | Bloom/packed |
|---|---:|---:|---:|---:|
| five rounds, three arms | 5 | 14.81 | 14.81 | 1.000 |
| eight pairs | 8 | 14.511 | 14.397 | 0.996 median by round |
| six rounds, grid arms | 6 | 15.236 | 13.547 | 1.078 median by round |

Packed's own median moved 14.51 -> 14.81 -> 15.24 across the three, which is more than the gap
between the engines in any one of them. **C217 is a tie to a modest win, and this machine
cannot currently resolve which.** C194's 1.165x, won in all five rounds, is the result that
stands.

## The slice cap: a real misconfiguration that turned out not to matter (2026-12-20)

A review read the 0.709% survivor rate as the P = 2 curve rather than the P = 1 curve and
predicted the cap was misconfigured. **It was exactly right**, and the instrumented record size
matches its arithmetic to the digit:

```
C217  entries=3160247 plane=34762717 num_records=11 record_size=3160247 cap=3000000 slice_bits=1 P=2
C194  entries=680825  plane=34722075 num_records=51 record_size=680825  cap=3000000 slice_bits=0 P=1
```

`kBloomMaxSliceEntries = 3000000` against C217's 3,160,247-entry records ran **P = 2 on every
C217 record**: 22 clears a batch instead of 11, four scans of `root_array` instead of two, and
four hashes an entry. Every C217 number in this file above was measured doing double that work.

**Fixing it is a wash, and the predicted 2x is not there.** `REPLAY_BLOOM_SLICE_ENTRIES` sets
the cap; four interleaved reps each on the 1e6 C217 window:

| cap | P | engine ms | median | pass-2 survivors | peak a batch |
|---|---|---|---:|---:|---:|
| 3,000,000 | 2 | 3486.8, 3492.0, 3732.9, 3406.0 | **3489** | 2,198,719 | 1,702 |
| 3,500,000 | 1 | 3559.3, 3464.2, 3539.7, 3670.5 | **3550** | 7,611,737 | 5,573 |

**These survivor columns are pass 2's, not pass 1's** -- `select_bloom` swaps `count` with
`count2` before the tail reads it, so `survivors` is what pass 2 emitted. (The same correction
applies to nothing above: the 69,295,270 figure predates pass 2 and really is a pass-1 count.)
**Pass 1's count is not logged at all once pass 2 is on**, which is a gap: the quantity the
slice cap actually moves is invisible in these runs. Logging it needs a second device-to-host
copy a batch, so it is listed below rather than added untested.

P = 1 is 1.7% *slower* at the median, inside both spreads. The reason is in the kernel: **an
entry belongs to exactly one slice**, so the expensive work -- the random `atomicOr` into the
16 MiB table and the two Bloom probes -- happens once an entry whatever P is. P only duplicates
the cheap part (key load, hash, slice test) and one clear, and P = 1's higher table fill hands
pass 2 3.46x more survivors (2.20M against 7.61M). The two cancel. The same reasoning says
`seen[]` sizing, not slicing, is what sets this filter's cost.

### A bad experiment of mine, recorded

To price the clears I added `REPLAY_BLOOM_NOCLEAR` and skipped them. It ran **9x slower**
(31,226 ms against 4,237 ms on C194), because an uncleared table saturates, every entry reads
as a second arrival, and pass 1 stops filtering at all. The ablation measured nothing. The
filter's value *is* its selectivity, which is the same thing the P result says, and I should
have seen it before spending the run. The knob is kept, marked as timing-only and
output-wrong.

### The clears, priced properly

A standalone benchmark of one 16 MiB clear at the kernel's own 288x256 grid:

| method | a clear | bandwidth |
|---|---:|---:|
| 32-bit stores, as the kernel does it | 14.314 us | 1172.1 GB/s |
| **uint4 stores** | **12.521 us** | **1340.0 GB/s** |
| `cudaMemsetAsync` | 19.430 us | 863.5 GB/s |

1172 GB/s is well above this card's DRAM, so the clear is already L2-resident, and
`cudaMemsetAsync` is the slowest of the three. uint4 stores are a free 1.14x.

**This is what makes multi-record chunking the one proposal with a measured basis.** C194 runs
**1,622 batches of 51 records**, so 82,722 clears at 14.314 us = **1.184 s**, against a measured
engine time of 3.54-4.24 s: **about 30% of C194's device time is clearing the table.** Grouping
R = 4 records a clear would cut that to about 0.30 s. Unlike the P change it adds no scan of
the full record, only pass-2 work on the extra survivors its 4x table fill admits, so it is not
obviously the same wash -- but the P result is a warning that fill is expensive, and this has
to be measured rather than assumed.

## Carrying pass 1's hash into pass 2 (2026-12-20, compiled, not yet run)

Pass 2 was re-deriving everything it needed. Per survivor, **twice** (once to mark, once to
select), it did `(tid % plane) / entries` -- an integer division and modulo -- a `load_key`
gather at a random `tid` across a `root_array` far larger than L2, and `replay_hash` plus
`bloom_mix2`, four 64-bit multiplies. Pass 1 had already computed that hash and thrown it away.

`bloom_append` now stores it next to the index, and pass 2 reads `surv_h[i]` sequentially:

```
const uint64 h = bloom_mix2(a.surv_h[i] ^ kBloomPass2Salt);
```

**It loses no selectivity**, which is the part worth being sure of. `h` is a 64-bit function of
`(key, record)`: both members of a true pair share that pair exactly, so they share `h` and land
in the same cell, and two entries with *different* keys only ever shared the 27-bit cell, never
`h` itself. Keying pass 2 off `h` therefore separates exactly what rehashing the key separated.

Pass 2 also mixes with its own constant now (`bloom_mix_pass2`, `0xbf58476d1ce4e5b9`) rather
than reusing `bloom_mix2`'s, so its cell and its two Bloom positions are not a second
application of the same multiply-xorshift to a value that has just been through it. The salt
XOR already broke the linearity; this costs nothing on top.

Cost and status. `surv_h` is `DevBuf<uint64>`, so `bytes()` accounts it at 8 bytes an element,
and it is reserved at `in.size` because the survivor count is only known on the device -- 278 MB
on a 34.7M-entry batch of VRAM, though only the survivor prefix is ever touched, so the traffic
pass 2 sees is about 8 MB a batch, sequential and L2-resident. The kernel still shows
**REG:35, STACK:0, LOCAL:0, SHARED:0**, under the 42 registers that 6 blocks an SM needs, so the
grid stays 288 blocks. The `in.size` reservation is a property of the harness, not of the design: production's
collision engine already has `cand_cap` with an overflow replay (`EngineStatus::NeedCandidates`),
so a port would size `tids` and `surv_h` to a survivor cap of a few million entries rather than
to the batch.

**This is compiled and statically checked only; no GPU ran today**, so the
synthetic multiset, `compare-bloom` on C194 and C217, and the P = 2 against P = 1 rerun are all
still owed.

## Next

0. **Run what was written on 2026-12-20 but never executed**: the synthetic multiset,
   `compare-bloom` on C194 and C217, and the P = 2 against P = 1 rerun, which is now the real
   test of whether pass 2's random gathers were what made that comparison a wash. Also log
   pass 1's survivor count, which pass 2 currently hides.
1. Multi-record chunking, R records a clear, measured on C194 and C172, against the 1.184 s
   the clears cost there. The hash is salted by record, so grouping keeps the whole-record
   invariant; what has to be watched is the survivor rate its higher fill admits.
2. uint4 clears: a free 1.14x on whatever clearing remains.
3. The in-kernel chained-hash emitter, which peak survivors of 1,699 a batch (5,573 at P = 1)
   leave comfortably inside a 65,536-slot head table, to drop the CUB sort and one host wait a
   batch.
4. C217's wall clock re-measured on a quiet machine, with the cap set so P = 1, since every
   C217 figure here was taken at P = 2 and under an msieve filtering job.
5. Only then the port into production `stage1_gpu.cu`.

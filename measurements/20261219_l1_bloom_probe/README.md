# A 64 KiB bit table stays in L1; a 16 MiB one costs 6.7x per random probe

Asked before building anything, because the proposed rewrite of the collision filter's
Select pass rests entirely on one premise: that a 64 KiB Bloom filter probed at random
stays resident in L1, while the present 16 MiB table is served from L2. If that premise
were wrong the redesign would be pointless, and it is far cheaper to measure than to build.

## Conditions

RTX 5070 (sm_120, 48 SMs, 48 MiB L2), CUDA 13.5, WSL2, 2026-12-19. `probe.cu`, built with

    nvcc -std=c++17 -arch=sm_120 -o l1probe probe.cu

288 blocks x 256 threads (6 an SM, the cooperative-grid shape), zero shared memory, 4096
random probes a thread = 0.30 G probes a run, best of three. Each probe hashes with one
64-bit multiply, picks a random word in the table and tests one bit. **Plain coherent
loads, never `__ldg`**: `ld.global.nc` promises the compiler the data is read-only for the
kernel's life and is not invalidated at a `grid.sync()`, so it is unusable in a cooperative
filter whose table changes between chunks. Whether a coherent load still caches in L1 was
part of the question. Run while msieve was filtering on the CPU (`-nc`, no GPU work yet),
with that pid passed to `GPU_FREE_IGNORE_PIDS` so the idle check stayed live.

## Result

| table | L1 hit | L2 hit | time | probes/s |
|---|---|---|---|---|
| **64 KiB** | **100.0%** | 59.4% | 0.75 ms | **401.5 G** |
| 8 MiB | 0.3% | 99.5% | 5.04 ms | 59.9 G |
| 16 MiB | 0.2% | 99.8% | 5.05 ms | 59.8 G |

**6.71x** for 16 MiB over 64 KiB, and the same for 8 MiB.

## What it means

1. **The premise holds, with room to spare.** The proposal estimated 4-5x for replacing
   random 16 MiB probes with a 64 KiB Bloom; measured it is 6.71x.
2. **A coherent load caches in L1 perfectly** -- 100.0% hit across all six resident blocks
   sharing one copy. Avoiding `__ldg` for correctness costs nothing, so there is no trade
   to weigh.
3. **Shrinking `seen[]` from 16 MiB to 8 MiB buys nothing for probe throughput** (59.9
   against 59.8 G probes/s, L1 hit 0.3% either way). Both miss L1 and land in L2, so an
   8 MiB variant is worth testing only for its clear time and its L2 footprint, not its
   lookup rate.
4. **It explains the Select pass independently.** `measurements/20261208_stage1_collision_replay/`
   measured Select at 1.031 s for C217's ~46.5 G entries, about 45 G probes/s. Against the
   59.8 G/s ceiling measured here for exactly that access pattern, Select was running at
   75% of the hardware limit for random L2 probes -- it was not doing anything wrong, it
   was doing the wrong thing. That is the strongest argument for the redesign and it needs
   no projection.

## What this does not settle

The real Select pass also streams `keys_in` and recomputes a record salt, so 6.71x bounds
the probe component only. And a Bloom's fill, hence its false-positive rate, scales with
the record size: at 2.9M entries a record the fill is 11.2% and the false-positive rate
1.25%, but it goes as fill squared, so a 10M-entry record reaches 75% fill and 56%. Hash-range
slicing (P passes over the same record, partitioned on the top bits of the hash, which keeps
both members of a pair in one slice because identical key and record give identical hash)
is the proposed fix and is still unmeasured. Nothing here is a wall-clock result: the prior
experiment won collision-engine device time and still lost stage 1 wall time by 22.49% on
C194, so the verdict has to be paired two-lane wall clock.

## Clean-up

`probe.cu` is the whole measurement; it needs no fixtures and takes about 20 s to build and
run. No scratch directories were made.

## Correction, 2026-12-22: the probe was on the read-only path

Found in review. The kernel's comment said "plain coherent loads (never `__ldg`: `ld.global.nc`
is not invalidated across `grid.sync()`)", but its signature was
`const unsigned *__restrict__ table`, which is precisely what makes nvcc emit
`LDG.E.CONSTANT`. The SASS confirmed it: 45 loads, every one `LDG.E.CONSTANT`. So the 6.71x
was measured on the read-only cache path that the filter is not allowed to use, while
`replay_bloom_select`'s `a.dup[...]` compiles to plain `LDG.E`.

`__restrict__` is dropped, the SASS is now 45 plain `LDG.E`, and **the ratio does not move**:

| table | coherent `LDG.E` | as first published |
|---|---:|---:|
| 64 KiB | 401.1 and 403.4 G probes/s | 401.5 |
| 8 MiB | 60.0 and 59.9 | 59.9 |
| 16 MiB | 60.0 and 59.4 | 59.8 |
| **16 MiB / 64 KiB** | **6.69x, 6.79x** (6.92-6.97x on CUDA events) | **6.71x** |

Re-measured again on CUDA events rather than `steady_clock`, which CLAUDE.md records as
running 3-5% fast under WSL2 and which `clear_bench.cu` next door already avoided (the absolute
G probes/s here is quoted against clear_bench's, so the two must be timed alike): 64 KiB
420.2 and 420.6 G probes/s, 8 MiB 60.4 and 60.7, 16 MiB 60.3 and 60.7, a ratio of **6.92x to
6.97x**. The small table gains the ~4% the biased clock was taking off a 0.75 ms measurement
while the 5 ms ones barely move, so the ratio rises slightly and the conclusion does not.

Which is what should have been expected: the 64 KiB table is L1-resident and the 8 and 16 MiB
tables are not, whichever cache path the instruction names, so the choice of path changes
nothing here. The premise the Bloom design rests on is unaffected. Check the path with

```sh
nvcc -arch=sm_120 -O2 -c probe.cu && cuobjdump -sass probe.o | grep -o 'LDG\.E[A-Z.]*' | sort | uniq -c
```

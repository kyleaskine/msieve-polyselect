# Porting the cooperative filter into production (2026-12-22)

The selection pass measured in `../20261221_bloom_pass2/` lived only in the generated
harness (`../20261208_stage1_collision_replay/`), which is a copy of `stage1_gpu.cu` with
the experiment grafted in. `src/` had no Bloom code, so the measured 1.242x / 1.268x /
1.086x of stage 1 wall was validated and undelivered. This is the port.

## What it replaces, and what it does not

The packed path selects in two kernels and a grow-and-retry loop: `scatter_roots_kernel`
distributes entries into 2^14 buckets, then `filter_per_bucket_kernel` hashes each bucket
in shared memory, growing the bucket table and retrying whenever one overflows. The
cooperative filter replaces both with one launch: mark into a 16 MiB `seen[]`, raise a
64 KiB Bloom on the second arrival of a cell, select what the Bloom admits, then run the
same filter again over the survivors with an independent salt -- all inside one kernel,
with `grid.sync()` between phases.

**Everything after selection is unchanged.** Pass 2 writes its survivors straight into
`candidate_keys` and `candidate_tids`, which is what the existing sort and
`emit_collisions_kernel` already read, so the emit still checks every pair by exact key.
That is what makes a filter returning a superset safe, and it is why the port touches the
selection only.

## Why the filter is its own translation unit

`cg::this_grid().sync()` needs `-rdc=true`. The harness compiles its whole generated file
that way, so the obvious port was to add the flag to `stage1_gpu.cu`. **Measured, that is
the wrong move.** Compiling the production file both ways and comparing its 31 project
kernels with `-Xptxas -v`:

| | no-rdc | `-rdc=true` |
|---|---:|---:|
| total registers | 1746 | 1873 (**1.073x**) |
| kernels at 48 warps/SM | 7 | 6 |
| at 40 | 6 | 6 |
| at 32 | 9 | 5 |
| at 24 | 9 | 13 |
| at 16 | 0 | **1** |

Seven of the 31 drop an occupancy class, one from 24 warps to 16 (80 to 103 registers).
The record-step work of 2026-12-19 had moved the hot transform instances to 40-56
registers specifically to sit *above* HEAD's occupancy class, and `-rdc` gives part of
that back. Nothing about the filter requires the transform to pay for it.

So the filter is `src/stage1/filter_bloom.cu`, built with `-rdc=true` through a
target-specific variable in the Makefile, and `stage1_gpu.cu` is compiled exactly as
before. **Verified: its 31 kernels are register-for-register identical to the no-rdc
baseline**, and `k_filter_select` is REG:35 STACK:0 LOCAL:0, so the 288-block cooperative
grid holds (6 blocks an SM at 256 threads is set by the 48-warp limit, and 35 registers
allows 7, so there is room to spare).

Two things made this cheap. `nvcc` is the linker, so it device-links the mixed objects
with no extra step -- proven on a two-file test case before any of the port was written
(a cooperative kernel in an rdc TU, called from a non-rdc TU, linked and ran). And
`stage1_gpu.cu` has no `matched_log` user (`ropt_gpu.cu` and `sopt_gpu.cu` are the only
two), so the per-file log-variant rule that CLAUDE.md ties to `-rdc`-free compilation does
not apply here.

## What was dropped in the port

The harness reads nine environment variables to ablate and price the design. None are
ported; what survived measurement is fixed: `seen[]` at 2^27 bits, the Bloom at 2^18 x 2,
pass 2 always on, the hash carried forward in `surv_h` rather than re-gathered, the full
cooperative grid, and the slice cap and chunk target at their measured values. The
`pass1_survivors` instrumentation, a blocking 4-byte copy a batch, is gone with them.

## Capacity handling

Pass 1's `tids` and `surv_h` are sized to the batch's entry count rather than to the
measured peak (on C217 the peak batch produced about 1.0M survivors from its ~34.7M
entries, the 2e5 window's 9.78 G spread over 282 batches, so at 12 bytes an entry the
buffers are about 400 MiB a lane against the peak's 12 MB). A batch cannot produce more
survivors than it has entries, so at that size overflow is impossible by construction and
needs no detect-and-replay path. Pass 2 writes into the engine's candidate arrays, which *are*
smaller, so it bounds-checks its stores and sets an overflow flag while its counter keeps
counting past the end -- the caller then sees the true number, grows and retries, exactly
as the packed path's candidate overflow already did. No result is dropped silently.

The two engines have different capacity paths, which the gate had to learn: the packed
filter has five (bucket table, candidates, found array, hash-table word cap, hash-bit
cut), the Bloom has two (candidates, found), since it has no buckets and no per-slot hash
budget. `gate-stage1`'s `caps` step now runs once an engine and asserts each one's own
set, and it also asserts the Bloom reports *no* bucket replay or hash cap, which would
mean the packed path had run by mistake. Testing only the default would have left the
packed engine's bucket replay -- still the fallback on a device that cannot launch
cooperatively -- with no coverage at all.

`dedup` and `matched` are compared only within an engine. They count how the filter's own
grouping landed, not a property of the hit set: packed sorts by the slot's truncated hash,
so a run can hold unequal keys and `--test-caps` cuts its hash bits further (12,456 cuts
on the C157 window), while the Bloom sorts by the full 64-bit `filter_hash(key, record)`.
On the same window the packed run reports 17,344,960 / 35,196,261 and the Bloom
12,833,541 / 26,173,118 -- with identical hit sets.

## Results

`wall_ab.sh` runs the two arms against each other on bench_box's three windows, whose
polynomial count and hit sha256 are recorded, so a timing difference can never be a
difference in what was found. Six rounds, the arm order reversed on alternate rounds, wall
clock by `date`, every run gated with `tests/gpu_free.sh`, `nice -n 19`.

| window | packed median | Bloom median | paired packed/Bloom | rounds won |
|---|---:|---:|---:|---:|
| C172 | 86.84 s | 70.10 s | **1.2425x** | 6 of 6 |
| C193 | 93.07 s | 69.92 s | **1.3217x** | 6 of 6 |
| C217 | 89.53 s | 75.51 s | **1.1861x** | 6 of 6 |

Each window produced exactly one hit hash across all twelve runs -- `87566eaaae01`,
`e77541ac4675`, `25dd81897c04` -- each matching the sha256 bench_box records, with 5217,
1869 and 197 polynomials as expected.

Per-round ratios are tight where the machine was quiet and the paired design absorbs the
rest: C172 1.247 1.243 1.232 1.242 1.240 **1.585**, C193 1.313 1.320 1.331 1.323 **1.601**
1.321, C217 1.185 1.167 1.188 1.202 **1.060** 1.188. The three bold rounds are the ones
where load average went above 3 (to 5.05 in C172's sixth), and they move in both
directions -- two favour the Bloom and one the packed path -- which is why the median of
the per-round ratios is quoted and not the ratio of the medians.

**C217 gains more here than in the harness** (1.186x against 1.086x), which is what the
translation-unit split predicted. The harness measured both arms with the transform
compiled under `-rdc=true`, so both paid that penalty; it is a cost common to the two
arms, and inflating a common cost pulls the ratio toward 1. Production keeps the transform
at its tuned occupancy in both arms, so the common term is smaller and the filter's
advantage shows up more fully in wall time. The windows also differ from the harness's, so
these are not the same measurement -- but the direction is the one the split was done for.

## Gate

`make gate-stage1` passes all 21 steps with 0 failures: the three goldens byte-identical
to the msieve-s reference, both engines' capacity paths, the five CPU-reference windows
covering all three transform kernels, one and three lanes, special-q above 2^32, and
`--no-q-bound` past the size formula's bound. The `caps` step gained a cross-engine parity
check -- the same window under `--packed-filter` must give the same hit set -- which it
does (`ef7d7676615235c41caa228698940511`). Host suite 11 of 11.

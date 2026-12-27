# Transform item 4, step 2: precomputed R2 in place of montmul64_r and the 64-bit division

**Status: shipped.** `make gate-stage1` 26 steps / 0 failures, and the wall A/B is
**1.078x on C193, 1.055x on C217 and 1.012x on C172** over five interleaved rounds, every
hit set exact. The default build is arm 1; `-DPS_TRANS_R2=0` restores the old arithmetic.

## What changed

`begin_coefficient` precomputes `R^2 mod p^2` once per p, for the pp64 transforms only,
and passes it as `PpR2`. Two things follow from having it:

1. **`montmul64_r(pp, pp_w)` becomes a load.** It is a loop of `8 + clzll(p^2)` iterations
   plus three `montmul64`s -- **21 to 35 iterations** over the p ranges stage 1 actually
   runs (`src/stage1/trans.h`'s `montmul64_r`, measured against the p_min/p_max of
   bench_box's windows). It ran once per special-q tile per p in `trans_pp64_r64` and once
   per q *group* per p in the short kernel, where a group holds at most three q -- so on
   the path the biggest jobs run exclusively it was barely amortized. This is a direct
   substitution: `montmul64_r` already returns exactly `R^2 mod p^2`.
2. **`q.pp_lo % p^2` becomes one `montmul64`.** With `r1 = montmul64(R2, 1, pp, w)`, which
   is `2^64 mod p^2`, `montmul64(pp_lo, r1, pp, w)` is `pp_lo * 2^64 * 2^-64 = pp_lo mod
   p^2`. That division is a 64-bit one, which nvcc's inline fast path cannot take (it
   needs both operands in 32 bits), so it compiled to a 54-instruction subroutine call. It
   ran **twice per distinct q per p** in `trans_pp64_r64` -- once forward building the
   prefix product (`trans.h`'s two q loops), once backward peeling it off (the batch
   inversion's backward pass) -- and once per distinct q per p in `trans_short.h`'s
   `short_q_factor`.

`r1` is also exactly the old lazily-computed `two64`, so `s1_two64` leaves the pp64 path.

**Why it is exact for an unreduced `pp_lo`.** REDC's result is below `2n` whenever the
second factor is below `n`: the product is under `2^64 * n`, and REDC adds at most
`2^64 * n` before the shift. `r1 < p^2` by construction, so the single conditional
subtraction at the end of `montmul64` is enough for any 64-bit `pp_lo`. This is the same
property `s1_q_root_scaled` has relied on since 12-19 for an unreduced `root_lo`; it does
not need `p^2 < 2^62`.

**The pp32 transforms are untouched**, deliberately: they work in 32-bit arithmetic
(`uint32_t pp`, `montmul32_w(pp)`), where a 64-bit Montgomery word does not apply. Their
instances are byte-for-byte unchanged.

## Scope note

`kAlwaysCoprime`, item 4's other remaining step, was measured first
(`measurements/20261226_coprime_split/`) and deferred behind this one: R2 covers 100% of
p, composites included, where `kAlwaysCoprime` covers only the large-prime suffix (84-94%
of the single-root group, growing with N).

## Verification, all without the GPU

- **`r2_equiv.cpp`**: `s1_q_pp_mont` against `s1_q_pp`, calling the shipped functions and
  not copies of them, so it cannot drift. **1,019,280 cases, 0 mismatches** -- 891,870
  wide, of which **382,230 take the `hi > 3` doubling ladder**. It also checks
  `r1 == s1_two64(pp)` for every p. p covers 3 to 268435399 including the exact p_min of
  each bench window; `pp_lo` covers 0, 1, 2, `pp-1`, `pp`, `pp+1`, `2^63`, `2^32`,
  `~0ull`, `~0ull - 1` and 300 random per p.
- **`make test` 11/11 on both arms.** The suite calls the transforms directly, so adding
  the parameter was a compile error in `tests/test_stage1.cpp` until the tests were given
  the same table -- which is itself evidence they reach this code.
- **Negative control**: poisoning `s1_q_pp_mont`'s return (`^ 1u`) makes exactly 1 test
  fail. Reverted and rebuilt, `grep -c POISON` is 0 and the suite is 11/11 again. So the
  11/11 is not vacuous.
- **End to end on the host reference**, the gate's own pp64 windows, arm 0 against arm 1:
  `c125_pp64` and `c125_aprog2` are **byte-identical** (sha256 over `hits.ms` and
  `hits.log`), 15 and 16 polynomials -- the same counts `make gate-stage1` reports for
  those two steps on the GPU.
- **Six architectures, both arms, zero warnings and zero stack frames.** `sm_75`, `sm_80`,
  `sm_86`, `sm_89`, `sm_90`, `sm_120`.

## Registers: the cost, reported because it cuts against the change

No arch spills, but arm 1 is dearer on some instances. Per arch, over the 24 pp64
instances (`registers_by_arch.txt`, `registers_sm120.txt`):

| arch | worse | same | better | worst instance |
|---|---:|---:|---:|---|
| sm_75 | 3 | 18 | 3 | `r64<kValues=0,Wide=1,NR=0>` 50 -> 55 |
| sm_80 | 2 | 21 | 1 | `r64<kValues=0,Wide=1,NR=0>` 40 -> 47 |
| sm_86 | 1 | 21 | 2 | `r64<1,1,NR=5>` 56 -> 58 |
| sm_89 | 1 | 21 | 2 | `r64<1,1,NR=5>` 56 -> 58 |
| sm_90 | 3 | 19 | 2 | `short<1,Wide,OnePlane,NR=0>` 38 -> 40 |
| **sm_120** | **6** | 18 | 0 | **`short<1,Wide,OnePlane,NR=0>` 40 -> 48** |

Every affected instance on sm_120 is `Wide = true`; every `Wide = false` instance is
unchanged. The worst of them matters: 48 registers at 256 threads allows 5 blocks an SM
where 40 allows 6, and `short<1, Wide, OnePlane, NR=0>` is what C217's bench window runs
(q 4.292e9-4.297e9, above 2^32). **sm_120 is the dearest of the six, and is the card this
will be measured on**, so the A/B sees the worst case rather than a flattering one.

The cost is `r1`: the first group factor needs it, so unlike arm 0's `two64` -- which was
computed lazily and only when a wide q had a nonzero high word -- it cannot be deferred.
Re-reading R2 at the inversion instead of holding it was tried to free a register and
**changes nothing**: ptxas common-subexpressions the two reads back into one live value,
and every instance's count is identical either way. The comment in `trans_short.h` says
so, rather than claiming a saving it does not deliver.

Whether this binds is open and cannot be settled by reading. The 12-19 ncu run measured
achieved occupancy at **54-59% on a wide window, below even the five-root 66.7% ceiling**,
which argues the block ceiling is not the limit. But that is an argument, not a
measurement, and the saving and the cost pull opposite ways on exactly the window where
the saving should be largest. If C217 regresses, the next thing to try is
`__launch_bounds__` on the pp64 short kernel -- arch-conditioned from the start, as the
12-26 review's Turing finding requires.

## Files

- `r2_equiv.cpp` -- the equivalence probe. Build:
  `g++ -O2 -std=c++17 -Isrc -o /tmp/r2_equiv measurements/20261226_transform_r2/r2_equiv.cpp`
- `registers_sm120.txt`, `registers_by_arch.txt` -- raw `cuobjdump -res-usage` output.

## Correctness on the GPU

`make gate-stage1`: **26 steps, 0 failures.** Goldens unchanged
(`ef7d7676615235c41caa228698940511` on seven steps, `1b844cba...`, `feffb0c3...`), GPU and
CPU reference identical on `c115_r32` (9), `c115_r64` (33), `c115_auto` (179),
**`c125_pp64` (15)** and `c125_aprog2` (16), both wide windows and the 10x-no-bound window
clean on Kleinjung's check, and the cooperative filter opened and ran every batch.

## Wall time

Five rounds, three windows, two arms: **30 runs, 0 mismatches, 0 failures.** Arms reverse
on alternate rounds; every run gated with `tests/gpu_free.sh`, wall clock by `date`
(`steady_clock` runs 3-5% fast under WSL2). Each run's polynomial count and `hits.ms`
sha256 checked against the values `tools/bench_box.sh` records, so a timing difference can
never be a difference in what was found.

| window | median paired | ratio of minima | per-round | arm 0 mean | arm 1 mean | saved |
|---|---:|---:|---|---:|---:|---:|
| C172 | 1.0115 | 1.0115 | 1.0006 - 1.0237 | 63.84 s | 63.12 s | 0.72 s |
| **C193** | **1.0782** | 1.0874 | 1.0776 - 1.0881 | 60.78 s | 56.24 s | 4.54 s |
| C217 | 1.0549 | 1.0472 | 1.0428 - 1.0584 | 55.04 s | 52.33 s | 2.71 s |

C193's five ratios span 1%, which is the tightest of any A/B in this tree; C172's are the
noisiest, as befits the smallest effect.

**The register cost did not bite.** C217 runs `short<1, Wide, OnePlane, NR=0>`, the
instance that goes 40 -> 48 registers and so from 6 blocks an SM to 5, and it still gains
1.055x with all five rounds agreeing. That is the 12-19 occupancy reading confirmed rather
than merely argued: achieved occupancy on a wide window was 54-59%, below even the
five-root 66.7% ceiling, so the block ceiling was not the binding constraint and giving
one block back cost nothing measurable. `__launch_bounds__` on the pp64 short kernel is
therefore **not** needed, and was not applied.

**The ordering across N is not step 1's, and that is the useful part.** The Hensel lift
gave 1.24x on C217 against 1.05x on C193 and 1.02x on C172, because it attacked a per-q
inversion that only the short path leaves unamortized. This change gives its best on
**C193**, and the likely reason is that it removes a different count of divisions per
path:

- A **wide** window (C193, C217: q above 2^32) loses *two* divisions per p per tile --
  `pp_lo % p^2` and `s1_two64(p^2)`, the latter itself a `(0 - m) % m` that the old lazy
  `two64` paid the first time a wide q had a nonzero high word. A **narrow** window (C172,
  q below 2^32) loses only the first.
- The **r64** path takes `pp_lo % p^2` *twice* per distinct q (forward building the prefix
  product, backward peeling it off); the **short** path takes it once per q group.

So the gain should fall off where a window is both narrow and short-path, which is what
C172 shows. Attributing the C193-over-C217 margin exactly would need an instance split
like `measurements/20261225_transform_item4/instance_split.py`, which has **not** been
run here -- the above is a mechanism consistent with the numbers, not a measured
decomposition.

## Combined with step 1

Against the pre-12-25 arithmetic, the two steps together are about **1.31x on C217**
(1.2396 x 1.0549), **1.13x on C193** (1.0476 x 1.0782) and **1.03x on C172**
(1.0165 x 1.0115), the two factors being measured on the same windows and harness.

## Cleanup

`build/r2_0`, `build/r2_1` and `build/r2_wall_ab` deleted after the numbers above were
taken; `wall_results.txt` and `wall_summary.txt` hold the raw rows. Rebuild either arm
with, for example,
`make -j BUILD=build/r2_0 CXXFLAGS="-O2 -g -DPS_TRANS_R2=0" NVCCFLAGS="-O2 -DPS_TRANS_R2=0"`,
and rerun with `sh measurements/20261226_transform_r2/wall_ab.sh 5`.

# 64-bit special-q: stage 1 above msieve's 2^32 − 1 (2026-11-15)

**Why.** On AS3366's C208 (`../20261115_as3366/`), hits come at the same rate per
special-q root at every q up to the clamp. The share of good hits (e0's best 10,000)
rises with q and falls with a_d. So searching above 2^32 on the small coefficients
should beat starting new ones, by roughly 40–50% more good hits per GPU hour. msieve and
msieve-s stop at MAX_SPECIAL_Q = 2^32 − 1. msieve's size formula would allow more
(24 × 2^32 on that C208), but msieve-s's ×64 p range makes that formula no real bound
(`../20261115_funnel/`). How far up hits keep paying has to be measured.

**The change** (`src/stage1/`).
- **Option:** an explicit `--qmax` above 2^32 − 1 lifts the clamp up to it.
  `coefficient_ranges` cuts such a window at the formula's bound (`q_formula`) instead of
  msieve's min(2^32 − 1, the formula), which stays `special_q_max`. Nothing else
  changes, so every default run and every golden is msieve-s's. `--qmin`/`--qmax` take
  values to 2^62.
- **`SpecialQ`:** q is 64-bit; q² and q's root mod q² have high words, zero below 2^32.
  `Found` carries q and the root's high word.
- **Kernels** (`trans.h`, all three, device and host reference): they use q² and the
  root only mod p², through `s1_mod_wide`. That is `lo % pp` when the high word is 0,
  exactly msieve's instruction. Otherwise it calls out of line, so the narrow path's
  inlined code is only the test of the high word:
  - 2^64 mod p² is computed once per thread, on first need, and kept in a register;
  - below 2^32, (hi mod p²)·(2^64 mod p²) + lo mod p² fits one 64-bit product;
  - above, it is a double-and-add over the high word's bits, with no 128-bit division.

  q enters only through its gcd with p (`s1_gcd_q`: msieve's `gcd32` below 2^32, else
  of q mod p, or p when p divides q, since `gcd32(p, 0)` is undefined). The value
  comparisons that group a q's roots now use a 64-bit variable; the 32-bit `q` stays
  as the kernels' index.
- **Factory** (`factory.cpp`): products, bounds and `cofactor_max` are 64-bit. The CRT
  accumulates in 128 bits, since above 2^32 the products pass 64 bits; below, each sum
  stays under p², as with msieve's 64-bit accumulator. Roots mod q² are 128-bit
  (`lift_roots` through GMP, both limbs). The end marker is 2^64 − 1.
- **Host:** `handle_collision` takes the root as 128 bits for its exact check;
  `check_batch`'s double filter reads it as hi·2^64 + lo, msieve's value below 2^32.
  The conversions between 128 bits and GMP are `mpz_set_u128`/`mpz_get_u128` in
  `core/mpz.h`.
- **Driver:** a window with `--qmin` above `--qmax` is refused before any settings are
  written. Before, `--qmin` couldn't pass 2^32 − 1. Now `--qmin 4294967296` alone would
  have made every coefficient's window empty and committed it with no hits.

A `/code-review xhigh` of the change found no correctness bug and 12 smaller items,
all fixed:
- The gate's CPU-reference window moved from just above 2^32, where almost no root
  needs the high word, to 3 × 2^32, and must have hits.
- The gate also requires 0 "not coprime": a wrong `s1_gcd_q` would show up there, not
  in Kleinjung's check.
- The empty-window refusal above.
- The wide reduction moved out of line, with the cached 2^64 mod p².
- One shared u128 conversion, in place of three copies.
- The comments, the Makefile help and `qroots.cpp`'s formats.
- This plan entry and its status row.

**Host tests** (`tests/test_stage1.cpp`, in `make test`):
- `s1_mod_wide` and `s1_gcd_q` on 600,000 random cases against 128-bit `%` and
  `std::gcd`, including moduli near 2^64 and q that p divides.
- The ranges on the C194 golden's number at a_d 60060 (formula 3.54 × 2^32): the default
  stays 2^32 − 1, an explicit qmax lifts it, and the formula still caps it.
- The factory on two windows of 400,000:
  - just above 2^32: 1,781 q, 11,085 roots, 1 past 64 bits;
  - at 3 × 2^32: 1,565 q, 10,565 roots, 9,428 past 64 bits.
  - Every root r satisfies (r + trans_m0)^5 ≡ trans_N mod q² (GMP), the roots of a q
    are distinct, and the pair count equals `count()`.
- The three transform kernels on 120 batches of q above 2^32 (48 entries, 1–3 roots a
  q, one and two offsets) equal the same kernels on the equivalent narrow batch: q²
  and the roots reduced with 128-bit `%`, q replaced by a 32-bit value with the same gcd
  with p. That is msieve's path, which the goldens cover. 11,479 of 16,629 entries
  are nonzero; the rest are q that p divides.
- `make test`: 11 programs, 0 failed.

**First search above 2^32** (CPU reference, before the GPU checks):
- C194, a_d 60060, q 4294967296..4295267296: 8,270 special-q roots in 625 s.
- 10 collisions, all admitted, all passing Kleinjung's exact check, none over the
  norm: 10 polynomials.
- 7 of them split cleanly: Y1's 200,000-smooth part is q, in the window, and the rest
  is p1·p2 in the p range. The other 3 have one p that is itself a product of small
  primes.

**GPU checks** (`run_gates.sh`, 2026-11-15 22:04–22:22, after the wide-funnel ropt;
log in `run_gates.log`). The first attempt (`run_gates_first_try.log`) never ran the
gate: the GPU check right after `make test-gpu` refused while that step's utilization
faded, and the chain didn't retry. It now retries for up to 3 minutes before each GPU
step.
- **`make test-gpu`:** 3 programs, 0 failed.
- **`make gate-stage1`:** 0 failures.
  - golden: the three msieve-s goldens identical (C157 12,739, C194 aprog2 314, C194
    q1e8 631 polynomials).
  - caps: identical, with every replay path and the same dedup/matched counts.
  - reference: five CPU-reference slices byte for byte.
  - lanes: 1 and 3 lanes identical.
  - wide: 2^32..2^32 + 1e7 gave 368 polynomials, and 3·2^32..3·2^32 + 1e7 gave 371.
    All admitted collisions passed Kleinjung's check and none shared a factor with q.
    At 3·2^32..3·2^32 + 1.5e5, the GPU and the CPU reference were identical
    (6 polynomials).
- **A/B, the C194 slice** (a_d 60060, q 1e8..1.1e8; five interleaved pairs at load
  about 9, the user's yafu and ecm running; `ab_times.tsv`):

  | | runs (s) | mean |
  |---|---|---:|
  | committed tree | 32.40, 32.49, 32.80, 32.58, 32.67 | 32.59 s |
  | this change | 32.77, 32.80, 33.45, 32.80, 32.92 | 32.95 s |

  - Slower in every pair by 0.22–0.65 s: **+1.1%** (+0.36 s) below 2^32.
  - The hits were identical in all five pairs (631 polynomials).
  - The cost is probably the special-q records (24 → 40 bytes, read in the transform's
    walks) and the high-word tests.
  - Not fixed yet: stage 1 above 2^32 is running on this build. A layout that keeps the
    high words in a separate array, read only for wide batches, would likely restore
    the narrow path exactly.

## Second review, and the split layout (2026-11-17)

A second `/code-review xhigh` (the user's) found no correctness bug and 10 smaller
items. Each was checked against the code before any change.

**Fixed:**
1. **Linkage.** `s1_two64` and `s1_mod_wide_hi` are non-template `PS_HD_CALL` functions
   in a header. Under nvcc that is `__host__ __device__ __noinline__` without `inline`,
   so `nm` showed strong symbols (`T`) in `stage1_gpu.cu.o`. A second .cu file including
   `trans.h` would not have linked. They are now `PS_HD_CALL_INLINE` (`core/hd.h`, the
   same plus `inline`). `PS_HD_CALL` itself is unchanged.
3. **+1.1% on every default run: the split layout.**
   - `SpecialQ` is msieve's 24 bytes again: `p`, `pp_lo`, `root_lo`.
   - The high words are a separate `SpecialQHi` array, cut with the batch only when
     one is nonzero (`Batch::q_hi`, null otherwise).
   - The three transforms take `template <bool kWide>`. `kWide = false` reads
     `q.pp_lo % p^2`, msieve's expression; `kWide = true` goes through `s1_mod_wide`.
     The GPU launches, the host reference and the collision store (the root's high
     word, 0 without the array) choose by `Batch::q_hi`.
   - Block sizes are queried for each instance.
   - Timing: as the committed tree (+0.1% ± 0.3%, "GPU checks" below).
4. **The read rule, enforced.** The fields are `pp_lo` and `root_lo`, and device code
   reads them through `s1_q_pp` and `s1_q_root`. msieve's `curr_q->pp % pp` no longer
   compiles.
5. **The window refusals tested.** `tests/crash_stage1.sh` now runs `--qmin 4294967296`
   alone (status 1, with the `--qmax` hint) and `--qmin 6000 --qmax 5000` (status 1).
   It also runs `--qmin 0` and `--qmax 2^62 + 1` (the usage error, status 2). None may
   write settings. 37 trials, 0 failed.
6. **One 128-bit root in `check_batch`.** The root is built once; its double is
   `(double)root`, one rounding. That equals msieve's `(double)qroot` when the high word
   is 0, so the goldens are unchanged.
7. **Stale line numbers.** `search.cpp:253` and `coeff.cpp:58` in the plan and in
   `../20261115_funnel/README.md` are now the function names, with the clamp qualified
   ("an explicit `--qmax` above it lifts it").
8. **The factory below 2^32.**
   - `combine_roots` accumulates in 64 bits for p < 2^32: msieve's accumulator, where
     each sum is under p^2. In 128 bits only above.
   - `mpz_set_u128` is one `mpz_set_ui` when the high word is 0.
9. **One generator.** The two wide tests share `XorShift64` with their old seeds. They
   give the same cases: 11,479 of 16,629 entries nonzero, as before.
10. **`special_q_max` is the coefficient's again:** msieve's min(2^32 − 1, formula),
   whatever the window. The formula's own bound is `CoeffRanges::q_formula`. `q_hi` is
   cut at `q_formula` when `--qmax` passes 2^32 − 1, otherwise at `special_q_max`, so
   the clamp is applied once. The skipped-unit log names both. `qroots.cpp`'s bands use
   `special_q_max`, so they keep their meaning.

**Measured, not changed:**
2. **The factory's walk is not stop-checked.** `count()` and the first `next()` visit
   every smooth product below `q_hi`. But `q_hi` is always cut at the formula's bound
   (about 24 × 2^32 ≈ 1.0e11 on the C207–C210), whatever `--qmax` says.
   - Timed with `qroots --window` on AS3366's C208, a_d 360360: 0.96 s to 2^33, and
     5.69 s for a window at 8.5e10.
   - So a coefficient spends at most about 11 s in walks, where its search takes hours.
   - A window between 2^53 and 2^62 can't reach the kernels: the formula is about 1e11.
     The comparisons are now in integers (item 10), not in double.

**Checks so far:**
- `make`: clean (the ptxas stack-size warnings are the sopt/ropt kernels', unchanged).
- SASS against the first 64-bit build (`cuobjdump -sass`, addresses stripped): the 23
  functions outside stage 1 are identical, so `hd.h` changed none of them.
  `filter_per_` and `scatter_roots` are identical too.
  - The three narrow transforms are 4,640–5,280 lines, where the 40-byte versions were
    5,712–5,920.
  - The three wide instances are 5,712–5,952.
  - `emit_collisions` grew from 960 to 1,392 lines (the high word's null test). It
    runs once per candidate run, not per entry.
- `make test`: 11 programs, 0 failed. The wide transforms are checked three ways:
  wide with high words, msieve's narrow kernels, and the wide kernels with all-zero high
  words, as a batch straddling 2^32 has.
- `tests/crash_stage1.sh`: 37 trials, 0 failed.
- The resume of AS3366's stage 1 (2882880 and 3243240) keeps the build that started it.
  Its run directory records source 503d579d…, and another build is refused. The build is
  kept as `runs/bin/polyselect-503d579d` (22 MB), which `../20261115_as3366/stage1_hi.sh`
  now runs. That build has the old layout and its +1.1%.

**GPU checks** (`split_gates.sh`, log `split_gates.log`). Queued at 19:31 behind the
user's GPU work; the GPU was quiet from 21:09, and the checks ran 21:11–21:33.
- `make test-gpu` (`split_test_gpu.txt`): 3 programs, 0 failed.
- `make gate-stage1` (`split_gate_stage1.txt`), 0 failures:
  - golden: the three msieve-s goldens identical (12,739, 314 and 631 polynomials);
  - caps: identical, with the same replays and hash cuts;
  - reference: five CPU-reference slices identical;
  - lanes: 1 and 3 lanes identical;
  - wide: the same 368 and 371 polynomials at 2^32 and 3·2^32 as the first build, all
    passing Kleinjung's check, none sharing a factor with q. GPU and CPU reference
    identical at 3·2^32 (6 polynomials).
- **A/B, the C194 slice**, three builds in each of five rounds (`split_ab.tsv`; load
  about 9 → 7, the user's yafu and ecm running; the order within a round was fixed:
  base, wide1, split):

  | | runs (s) | mean | against base |
  |---|---|---:|---:|
  | committed tree (base) | 32.55, 32.67, 32.73, 32.66, 32.63 | 32.65 s | |
  | first 64-bit build (wide1, 40-byte records) | 32.87, 32.88, 32.57, 32.82, 33.01 | 32.83 s | +0.18 s (+0.6%), 4 of 5 slower |
  | split layout (this one) | 32.78, 32.81, 32.72, 32.30, 32.78 | 32.68 s | +0.03 s (+0.1%), 3 of 5 slower |

  - The hits were identical across all three builds in every round (631 polynomials).
  - The paired differences have a standard deviation of about 0.22 s, so each mean is
    ±0.1 s (one standard error).
  - The split layout is indistinguishable from the committed tree: +0.1% ± 0.3%.
  - The 40-byte build cost +0.6% ± 0.3% this time, against +1.1% in the first A/B. The
    split layout is 0.15 s (0.5%) faster than it, slower in 1 round of 5.

**Scratch.** `build/split_ab` (7 MB, the 15 runs) and `build/base_src` (78 MB, the
committed tree built for the A/B) are deleted. `split_ab.tsv` keeps the times and
counts. Rebuild the base with `mkdir -p build/base_src && git archive c6fe105 | tar -x
-C build/base_src && make -C build/base_src`.


## Third review (2026-11-18)

A third `/code-review xhigh` (the user's) found no correctness bug and 11 smaller items:
an altitude issue, efficiency, test gaps and doc drift. Each was checked against the code.

**Fixed:**
1. **A window that misses a unit was silent.**
   - The run-wide refusal (`--qmin` above `--qmax`) left the per-unit case: a unit whose
     special-q range ends below `--qmin` was committed with no hits, and stdout said only
     "found 0 polys".
   - Now a new run is refused (status 1, before its settings are written) when the
     window misses every unit's range. The scan stops at the first unit it reaches.
   - In a run where it reaches some units, each one it misses gets a stdout line
     ("skipped: the q window ... misses its special-q range (1 - S, or to the formula's
     F ...); committed with no hits"), and the run ends with a count.
   - Committing such a unit is still right: the fixed settings would give it the same
     empty window on any rerun.
   - Tried on the crash test's C125: `--qmin 2^32 --qmax 2^33` is refused ("the widest
     reaches 370700976"). `--qmin 370000000 --qmax 370100000` skips a_d 60 (its range
     ends at 268565014), names it, searches the other 5, and prints "1 unit skipped".
   - `tests/crash_stage1.sh` has the first as a new trial: 38 trials, 0 failed.
3. **The tile index was untested on the host.** `check_wide_transforms` now also runs
   every side in tiles of 1 to 11 special-q (1,385 tiles), against the one-tile result.
   - A mutation that read the high words by the tile's own index (`i - specialq_start`)
     fails it; the old test passed it.
4. **No independent check of the wide kernels' grouping.**
   - The narrow batch now replaces each distinct q by a distinct 32-bit value with q's
     residue mod p (q mod p plus p times the q's place in the batch). So both sides
     group the same way, and the old filter on neighbours congruent mod p is gone.
   - One q in four is now placed next to a q with the same residue mod p (q + k p) or
     the same low word (q + k 2^32): 750 such neighbours over the 120 batches.
   - A mutation that grouped the wide pp64 kernel's q by the low word fails it.
   - Counts: 11,634 of 16,812 entries nonzero (the cases changed).
5. **Unsequenced draws.** `rnd() >> (rnd() % 64)` and `(u128)rnd() << 64 | rnd()` called
   the generator twice in one expression. `XorShift64::shifted` and `wide` now draw in a
   fixed order, so the cases no longer depend on the compiler.
6. **The high words on every default run.** `q_hi_array` is now kept only when the
   window passes 2^32 − 1 (`keep_hi`). A default run pushes, scans and erases nothing
   for it.
7. **The wide flag is a batch with a q of 2^32 or more.** It was `pp_hi || root_hi`.
   That is the same thing: q^2 < 2^64 exactly when q < 2^32, and the root is below q^2.
   But the old test suggested a case that can't happen.
8. **"msieve's code" was not quite true, and plan item 4a was stale.**
   - `s1_gcd_q` tested `q >> 32` in every kernel, narrow ones included. It is now
     `s1_gcd_q<kWide>`: the narrow instance is msieve's `gcd32(p, q)`.
   - SASS against the second review's build: the three narrow transforms are 240–256
     lines shorter (4,404–5,028). The 26 functions outside the transforms are
     identical, and the wide transforms barely changed (5,716–5,956).
   - Plan item 4a now describes the split layout and its measured cost, and the
     accessors that read msieve's `pp % pp`.
9. **`mpz_get_u128` truncated silently.** It now throws `std::range_error` for a negative
   value or one of 2^128 or more. `check_wide_arith` checks the round trip on 1,000
   values and that −1 and 2^128 are refused.
10. **`funnel.py`'s depth border.** The last deepened family is now found from
    `depth.json`'s families, not this script's own breadth ordering, and the first
    family not deepened from the same. The C214 and last2 outputs are unchanged.
11. **`geometry.py`'s default norm.** It now raises outside 100–220 digits, where
    `coeff.cpp`'s `default_stage1_norm` returns 0 and stage 1 refuses the input. Its
    self-check passes. `geometry.txt` can't be regenerated, since its inputs, an
    msieve-s backup directory, are gone. All six of its jobs are 155–210 digits, so
    the change can't affect it.

**Not changed:**
2. **`s1_mod_wide_hi`'s doubling loop** (wide pp64 batches).
   - The loop runs once per bit of the high word, not 64 times. The formula caps q near
     1e11 (< 2^37), so q^2 < 2^74 and the high word is below 2^10.
   - On 2^32..2^33 it is at most 2 bits: 2 to 4 modular additions.
   - The Montgomery step the review proposes (hi times 2^128 mod m) is a 64-bit
     Montgomery multiply, about 30 multiply-adds, and it needs 2^128 mod p^2 before
     the forward pass. That costs more at these sizes.
   - The comment in `trans.h` now says so.

**Host checks:**
- `make`: clean.
- `make test`: 11 programs, 0 failed.
- `tests/crash_stage1.sh`: 38 trials, 0 failed.
- Both mutations above fail the new test, and `trans.h` was restored from a copy.

**GPU checks** (`review3_gates.sh`, log `review3_gates.log`). Queued at 17:20 behind the
user's msieve `-nc2 -nc3`; `tests/gpu_free.sh` passed at 17:37, and the checks ran
17:39–17:59.
- `make test-gpu` (`review3_test_gpu.txt`): 3 programs, 0 failed.
- `make gate-stage1` (`review3_gate_stage1.txt`): 0 failures.
  - The three msieve-s goldens, caps, the five CPU-reference slices, and 1 and 3 lanes
    are all identical.
  - The wide step gave the same 368 and 371 polynomials as before. GPU and CPU
    reference were identical at 3·2^32.
- **A/B, the C194 slice** (`review3_ab.tsv`; five rounds in alternating order, load
  about 10):

  | | runs (s) | mean |
  |---|---|---:|
  | second review's build | 32.86, 32.89, 33.01, 32.31, 32.81 | 32.78 s |
  | this one | 32.34, 32.79, 33.03, 32.56, 32.77 | 32.70 s |

  - The difference is −0.08 s (−0.2%) ± 0.13 s, faster in 3 of 5 rounds: no
    measurable change.
  - The hits were identical in all five rounds (631 polynomials).

**Scratch.** `build/review3` is deleted: the second review's binary (22 MB, kept for
the A/B), the A/B runs and the copy of `trans.h` the mutations were undone from.

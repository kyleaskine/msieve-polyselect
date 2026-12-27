# How each p group splits between composite and large-prime p (2026-12-26)

Sizing probe for transform item 4's remaining steps, run before writing any kernel code,
because 12-25 showed that sizing a transform change against the wrong path gets the
answer wrong by an order of magnitude.

## The question

`kAlwaysCoprime` would skip `s1_gcd_q` and the `write_val == 0` branches when every p in
a launch is provably coprime to every special-q. That is **not** the same as `p > 200000`.
`src/stage1/factory.h:2` says each p is either a product of small prime powers or a large
prime, and the small factors come from p_i in [100, 5000] (`search.cpp:354`). A composite
p shares a factor with any q divisible by that p_i however large p is, so only
**large-prime p** can be proven coprime. Two things therefore had to be measured:

1. What fraction of each group is large primes, since that bounds the win.
2. Whether the composites really are a contiguous prefix. `AprogFactory::next`
   (`factory.cpp:279`) drains `kAlgoEnum` to exhaustion before it starts `kAlgoPrime`, so
   they should be -- and if they are, the change is one index per group and two launches
   over the same arrays, with the entry layout untouched. That matters because CLAUDE.md
   lists four places the layout is mirrored, `record_tid` in `filter_bloom.cu` among them.

## Method

A temporary diagnostic in `search.cpp`, after the groups are filled and before `active` is
chosen, classifies every p by trial division against the primes in [100, 5000]: a
`kAlgoEnum` p always has a factor there, a `kAlgoPrime` p never does. It reports the
counts, the index of the first prime, the suffix's smallest p, and how many composites
appear *after* that index. `probe.patch` is the diagnostic; apply it and build with
`-DPS_SPLIT_PROBE=1`.

Host only -- `--cpu-reference` builds the groups without touching the GPU, so this needed
no GPU time and no idle window. bench_box's own three windows, its exact N, a_d and q
ranges. `split.txt` is the raw output.

    make -j BUILD=build/split_probe CXXFLAGS="-O2 -g -DPS_SPLIT_PROBE=1"
    build/split_probe/polyselect stage1 --run-dir <rd> --n <N> --coeff-list <rd>.coeffs \
        --qmin <qmin> --qmax <qmax> --cpu-reference

## Results

`q_fb_max` is 200000 in all three windows.

| window | p range | group | p | composite | large prime | suffix min p |
|---|---|---:|---:|---:|---:|---:|
| C172 | 2497440 - 5993856 | 1 root | 204668 | 32433 (15.8%) | **172235 (84.2%)** | 2497447 |
| | | 5 roots | 16905 | 5277 (31.2%) | 11628 (68.8%) | 2497511 |
| | | 25 roots | 306 | 306 (100%) | 0 (0%) | - |
| C193 | 6094400 - 14626560 | 1 root | 441152 | 44190 (10.0%) | **396962 (90.0%)** | 6094489 |
| | | 5 roots | 32029 | 5810 (18.1%) | 26219 (81.9%) | 6095021 |
| | | 25 roots | 185 | 185 (100%) | 0 (0%) | - |
| C217 | 38113520 - 91472448 | 1 root | 2375384 | 146433 (6.2%) | **2228951 (93.8%)** | 38113529 |
| | | 5 roots | 165087 | 16798 (10.2%) | 148289 (89.8%) | 38113741 |
| | | 25 roots | 459 | 459 (100%) | 0 (0%) | - |

**The prefix/suffix claim holds exactly**: `composite_after_boundary` is 0 in all nine
groups, so the composites are a contiguous prefix in every one. The boundary index equals
the composite count, as it must if the split is clean.

**The 25-root group is 100% composite in all three windows**, which is forced rather than
incidental: `trans_N - x^5` has at most 5 roots mod a prime, so 25 roots needs a product
of two primes with 5 roots each. It is also negligible -- 459 p of 2.54M on C217, 0.36% of
entries -- so `kAlwaysCoprime` simply never applies to it and nothing is lost.

**The suffix clears the gate by three orders of magnitude.** The test is
`suffix_min > special_q_fb_max`, i.e. 2497447 > 200000 on the tightest window. Across the
397 windows in this tree's logs, 379 (95.5%) have p_min above 200000; the 18 that do not
are small-N, where the template falls back to the gcd path.

## What this means for the two remaining steps

**The prime fraction grows with N** -- 84.2%, 90.0%, 93.8% on the single-root group --
so `kAlwaysCoprime` covers more of the work exactly where stage 1 costs most, the same
direction as the 12-25 Hensel lift. Weighting by the 12-19 device-time shares (the
single-root group is 87.5% of the C217 transform and 70.6% of the C172), it covers about
**93% of C217's transform time and 80% of C172's**.

Unlike the Hensel lift it is **not** amortization-asymmetric: the gcd is guarded by
`if (qv != curr_q->p)` at `trans.h:921` and `trans.h:939`, and by the single test in
`short_q_factor` (`trans_short.h:49`), so it costs one gcd per *distinct q per p* on both
paths. The win should appear on C172 and C217 alike, and it removes branches as well as
arithmetic: with coprimality proven, `write_val` can never be zero, which also retires the
first loop's search for the first coprime q, the per-entry zero test, and the zero-fill
inner loop.

**Precomputing R2 = 2^128 mod pp per p is the better first step even so**, because it does
not depend on this split at all -- it works on 100% of p, composites included -- and it is
larger. `montmul64_r(pp, pp_w)` (`trans.h:370`) is a loop of `8 + clzll(pp)` iterations
plus three `montmul64`s, which is **21-35 iterations** over these p ranges, and it runs
once per tile per p in `trans_pp64_r64` and once per q *group* per p in the short path --
so on C217, where a group holds at most three q, it is barely amortized. It is also
exactly what a precomputed R2 is: `montmul64_r` already returns R^2 mod pp. And
`R1 = montmul64(R2, 1, pp, w)` = 2^64 mod pp replaces the remaining 64-bit divisions,
`q.pp_lo % pp`, which `trans.h` takes **twice** per distinct q per p (once forward at
`trans.h:921`/`939` building the prefix product, once backward at `trans.h:983` peeling it
off) and `trans_short.h:51` once. `montmul64(a, R1, pp, w)` is exact for unreduced
64-bit `a`: REDC gives `a*b/2^64 + n < 2n` whenever `b < n`, so the one conditional
subtraction at the end of `montmul64` suffices, and `s1_q_root_scaled` already relies on
this with `q.root_lo`.

Order, then: R2/R1 first (100% of p, both paths, kills the last division), then
`kAlwaysCoprime` (93%/80% of transform time, one index per group, layout untouched).

## Cleanup

`build/split_probe` (79 MiB) deleted; `src/stage1/search.cpp` reverted to HEAD. Rebuild
with the command above after applying `probe.patch`.

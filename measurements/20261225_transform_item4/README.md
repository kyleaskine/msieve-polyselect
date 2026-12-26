# Transform item 4, step 1: a Hensel lift in place of modinv64

Status: **shipped.** `PS_TRANS_HENSEL` defaults to 1 since 2026-12-25. It is worth
**1.24x of wall time on the C217 window**, 1.05x on C193 and 1.02x on C172, with hit sets
identical to the goldens on every run.

## What changes

`STANDALONE_PLAN.md`'s item 4 opens with "a Hensel lift of `modinv32` in place of
`modinv64`". Two call sites compute the same thing -- the inverse of a running product mod
p^2, converted to Montgomery form -- as the one inversion of Montgomery's batch-inversion
trick, once per (p, special-q tile):

- `src/stage1/trans.h`, in `trans_pp64_r64` (the `k_trans_pp64_r64` instances)
- `src/stage1/trans_short.h`, in the short-q factor path (the `k_trans_pp64_short` instances)

Both read `montmul64(modinv64(x, pp), montmul64_r(pp, w), pp, w)`. `modinv_pp_mont` in
`trans.h` replaces both, behind `PS_TRANS_HENSEL`. **It defaults to 1 as shipped**, so a
plain `make` builds the Hensel arm; the pre-12-25 arithmetic is the one that now needs a
define, `-DPS_TRANS_HENSEL=0`, in `CXXFLAGS` *and* `NVCCFLAGS` both (the host reference in
`search.cpp` runs this same code, so a define given to one compiler alone builds a tree
whose host and device transforms disagree). While it was being measured the default was 0,
which is what the arm names in the table below refer to.

### The arithmetic

The seed takes `a` mod p with no division, which is the part verified on 2026-12-19
(`../20261219_stage1_record_step/hensel_seed.cpp`): `montmul32(a_lo, 1)` is
`a_lo * R32^-1 mod p`, and `a / 2^32 = a_hi + a_lo / 2^32`, so adding `a_hi` completes
`a * R32^-1 mod p`; `modinv32` inverts that and a second `montmul32` removes the `R32`.
`a_hi < p` holds for every `a < pp`.

One Newton step then lifts an inverse mod p to one mod p^2, `V = v(2 - a*v)`, arranged so
the result is already `V * R`:

    vm = montmul64(v, pp_r)      /* v * R          */
    av = montmul64(a, vm)        /* a * v, plain   */
    t  = modsub64(2, av, pp)     /* 2 - a*v        */
    V  = montmul64(vm, t)        /* a^-1 mod pp    */
    out= montmul64(V, pp_r)      /* a^-1 * R       */

Two points decide whether this is worth anything:

- **The callers' second line disappears.** Landing in Montgomery form is what makes this
  four `montmul64`s rather than five; the naive arrangement (convert `a` as well, keep
  `2*R` around) needs five and gives the Euclid saving straight back.
- **`pp_r = montmul64_r(pp, w)` is not an added cost.** The sequence being replaced needs
  it too, for its own conversion. That matters because `montmul64_r` is itself a loop.

So the trade is: **half of a 64-bit Euclid, for three extra branch-free `montmul64`s.**
By the 12-19 side probe (`euclid.cpp`), `modinv64` mod p^2 at p about 2^27 takes 30.5 Euclid
steps and 72.4 subtracts where `modinv32` mod p takes 15.0 and 34.3. On instruction count
alone that trade is roughly a wash. The reason to expect a win is **divergence**: the
Euclid's trip count is data-dependent, so a warp pays its slowest lane over 32 different p,
while the multiplies that replace the other half are uniform. That is a hypothesis about
the shape of the win, and only the A/B settles it.

## Verified so far, all without a GPU

| check | result |
|---|---|
| `hensel_pp.cpp`, calling the shipped `modinv_pp_mont`, against the exact sequence it replaces | **468,974 cases, 0 mismatches** |
| `a_hi >= p` (the seed's precondition) | **0 occurrences** |
| `make test`, old arm (`PS_TRANS_HENSEL=0`) | 11/11 |
| `make test`, Hensel arm (`PS_TRANS_HENSEL=1`) | 11/11 |
| negative control: poison the helper's return, Hensel arm | **1 test fails** |
| transform registers, both arms | **identical on all 28 instances, STACK:0** |
| static SASS, all `trans_pp64*` instances | 53,008 -> 53,512 lines (+0.95%) |

`hensel_pp.cpp` covers p from 2^16 to 2^27 at random plus edges at p in
{3, 5, 7, 65521, 65537, 134217689, 134217727, 268435399}, with `a` at 1, 2, pp-1, pp-2,
p+1, pp/2, 2^32 and 2^32+1 and 20,000 random values per edge p.

Two of these deserve a note on what they are worth:

- **The negative control is why 11/11 means something.** The host reference calls
  `trans_pp64_r64` (`src/stage1/search.cpp:124`), but if its test windows used only small p
  the pp64 path would never run and both arms would pass vacuously. Poisoning the helper's
  return (`^ 1u`) makes a test fail, so the host tests do reach it.
- **Static instruction count is the wrong predictor here** and is reported only so it is not
  mistaken for one later. The +0.95% is whole-kernel-body size; the Euclid it shrinks is a
  *loop*, so static size cannot see the halved trip count. Registers unchanged is the result
  that carries: no occupancy confound, so the A/B reads the arithmetic alone.

### Why the probe's domain is the production domain

The two routines agree only where `a` is invertible mod pp, and a random probe that draws
`gcd(a, pp) = 1` can never discover that production violates it. They do in fact disagree at
`a = 0`: `modinv64(0, pp)` returns 1, so the old sequence yields `R`, while the lift yields
`2 * R32^-1 * R`. So the guards are load-bearing, and both hold:

- `trans.h`: an explicit `if (write_val == 0) return;` stands between the first q loop and
  the inversion. In the second loop a non-coprime q zeroes `write_val` only -- `qq_prod`
  keeps its last value -- so what reaches the inversion is a `montmul64` chain of factors
  each admitted under `s1_gcd_q(p, qv) == 1`, hence nonzero and coprime to pp.
- `trans_short.h`: `short_q_factor` returns 0 exactly when the range is empty or
  `s1_gcd_q(p, q) != 1`, those factors are skipped by the `if (qb)` / `if (qc)` tests, and
  the call itself is guarded by `product ? ... : 0`.

Equivalence on `gcd(a, pp) = 1, a >= 1` is therefore equivalence everywhere the function is
reached, and the zero case is unreachable rather than merely untested.

## What it measured

`make gate-stage1` on the Hensel arm: **0 failures**, the same goldens
(12,739 polynomials, `ef7d7676615235c41caa228698940511`), and GPU/CPU reference identical on
all five reference windows, `c125_pp64` and the two wide ones among them.

### Device time (nsys/CUPTI, `hensel_ab.sh`, `hensel_sum.py`)

| window | transform | all device | paired rounds |
|---|---:|---:|---:|
| C217 | **1.79x** (1.7913, 1.7938) | 1.284x | 2 |
| C172 | 1.037x | 1.025x | 3 |

### Wall time (`wall_ab.sh`, `wall_sum.py`, five rounds, three windows, 30 runs)

| window | median paired ratio | ratio of minima |
|---|---:|---:|
| C172 | 1.0165 | 1.0129 |
| C193 | 1.0476 | 1.0355 |
| **C217** | **1.2396** | **1.2376** |

Two estimators because the noise is one-sided -- contention only ever makes a run slower.
They agree to within 1%, so the result is not carried by the contended rounds, of which
there was one clear case: round 4 slowed *both* arms on C217 (88.3 and 88.5 s against a
55-69 s norm) and gave a ratio of 0.9975.

The wall figure is *higher* than the device number projected. 1.284x of device time at the
62-80% realization measured on earlier changes predicted 1.16-1.22x; 1.2396x implies about
87%, which is what a stage 1 this GPU-bound should give.

## Why the win grows with N, which is the useful part

The size of the win tracks one thing: **how little the inversion is amortized.** Splitting
the C217 traces by template instance shows two independent effects, and neither is visible
in the aggregate.

| instance family | C217 | C172 |
|---|---:|---:|
| `short<..., NR=0>` | **1.84x - 2.25x** | 1.06x - 1.08x |
| `short<..., NR=5>` | 1.02x - 1.03x | -- |
| `r64<..., NR=0>` | -- | 1.078x |
| `r64<..., NR=5>` | -- | 1.008x |

- **Path.** `trans_pp64_r64` inverts once per special-q *tile*, and the tile spans many q
  through Montgomery's batch trick. The short-q path inverts once per q *group*, which is
  at most three. So the Euclid is a far larger share of the short path -- and C217 runs it
  exclusively: 54,330 `k_trans_pp64_short` launches and not one `r64`.
- **Roots.** `NR=5` does five roots of record work per inversion and gains 2-3%; `NR=0`
  does one and gains up to 2.25x.

This is why the pre-measurement estimate in this file's first draft -- "a few per cent" --
was wrong. It sized the change against the `r64` tile, which turns out to be the C172 case
only. The honest general statement is that the change is worth most exactly where stage 1
costs most.

## Still to do

Item 4's remaining steps, unchanged by this one: precomputed per-p reductions, and skipping
the gcd for proven prime p above the q factor-base ceiling.

## Files

- `hensel_pp.cpp` -- the host equivalence probe (468,974 cases against the old sequence).
- `hensel_ab.sh`, `hensel_sum.py` -- the device A/B and its summary; raw in
  `device_runs.txt`, summary in `device_results.txt`.
- `instance_split.py`, `instance_split.txt` -- the per-instance split, which is where the
  result actually lives. Needs the traces, so the output is kept.
- `wall_ab.sh`, `wall_sum.py`, `wall_results.txt` -- the 30-run wall A/B and its summary.
  `wall_ab.sh` verifies every run's polynomial count and hit sha256 against bench_box's
  table, so a timing difference can never be a difference in what was found.

The trace directory `build/hensel_ab` (2.5 GB of nsys output) and the two scratch build
trees are deleted; `instance_split.txt` and `device_results.txt` are everything that was
read from them. To regenerate, rebuild both arms and rerun `hensel_ab.sh`.

`hensel_pp.cpp` builds and runs with:

    g++ -O2 -g -std=c++17 -ffp-contract=off -fno-fast-math -Isrc \
        measurements/20261225_transform_item4/hensel_pp.cpp -o /tmp/hensel_pp && /tmp/hensel_pp

The two scratch trees are deleted; rebuild the arms with

    make -j8 BUILD=build/hensel1 CXXFLAGS="-O2 -g -DPS_TRANS_HENSEL=1" NVCCFLAGS="-O2 -DPS_TRANS_HENSEL=1"
    make -j8 BUILD=build/hensel0 CXXFLAGS="-O2 -g -DPS_TRANS_HENSEL=0" NVCCFLAGS="-O2 -DPS_TRANS_HENSEL=0"

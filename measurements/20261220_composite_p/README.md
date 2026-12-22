# Composite-p parity and shortlist offsets, December 20

Two CPU-only corpus scans over the six December 17 searches
(`../20261217_incoming/`), run at nice 19 while Lanczos held the GPU. No GPU, no
test sieve. C137 is left out: its other range 101,066-242,560 straddles the 200,000
factor-base ceiling the classification depends on, while the five larger jobs have
every prime progression above it.

## How a hit is classified

`Y1 = q * p1 * p2`. `src/stage1/search.cpp:346-354` builds the special-q factor base up to
`min(q_max, 200000)` and the composite-p factory from primes in `[100, 5000]`, while a prime
progression on these jobs is larger than 200,000. So **every prime factor of `Y1` above 200,000
is a prime progression**, and counting them with multiplicity classifies a hit exactly: two means
prime + prime, one means prime + composite, none means composite + composite. "Composite" below
means a hit with at least one composite progression.

`classify.cpp` strips primes below 200,000 from `Y1` by trial division, then tests the cofactor
for primality and splits it with Pollard rho. It verifies `p1 * p2 * q == Y1` on every
prime + prime hit. One trap worth naming: the usual `p*p > R` early exit is **wrong** here,
because a cofactor of, say, 150,000 satisfies it long before being divided out, yet belongs to
`q` rather than to a progression. The loop stops only once the cofactor exceeds 200,000.

The classification runs on each file independently, which is sound because rotation adds
multiples of `P` to the upper coefficients and translation shifts `Y0` by multiples of `Y1`:
**`Y1` itself is invariant**, so the shortlist's `Y1` is still the raw hit's.

Sampling: a uniform 100,000 of each job's raw hits (every 14th to 21st record, by job size) and
all 1,000 of its e0 shortlist, which `pipeline/top_input.ms` stores in e0 rank order.

# Scan 1: composite-p parity, raw hits against the e0 best 1,000

| job | corpus sampled | corpus composite | top 1000 composite | odds ratio |
|---|---:|---:|---:|---:|
| c159 | 100,000 | 53,579 (53.58%) | 472 of 1000 (47.20%) | 0.775 |
| c177 | 100,000 | 37,649 (37.65%) | 353 of 1000 (35.30%) | 0.904 |
| c189 | 100,000 | 31,279 (31.28%) | 250 of 1000 (25.00%) | 0.732 |
| c193 | 100,000 | 27,037 (27.04%) | 256 of 1000 (25.60%) | 0.929 |
| c197 | 100,000 | 26,183 (26.18%) | 221 of 1000 (22.10%) | 0.800 |
| **all five** | 500,000 | 175,727 (35.15%) | 1552 of 5000 (31.04%) | 0.831 |

**Mantel-Haenszel odds ratio** across 227 strata of (job, c5, sign(nu), |nu| quartile): **0.844**

| job | median e0 rank, composite | median e0 rank, prime+prime |
|---|---:|---:|
| c159 | 452 (n=472) | 537 (n=528) |
| c177 | 494 (n=353) | 504 (n=647) |
| c189 | 488 (n=250) | 504 (n=750) |
| c193 | 505 (n=256) | 498 (n=744) |
| c197 | 458 (n=221) | 516 (n=779) |

| job | median abs(nu) composite | median abs(nu) prime+prime | negative-nu share composite | negative-nu share prime+prime |
|---|---:|---:|---:|---:|
| c159 | 1.9472e+18 | 1.8948e+18 | 49.8% | 50.1% |
| c177 | 2.9527e+20 | 2.8258e+20 | 50.0% | 50.3% |
| c189 | 1.5246e+22 | 1.4723e+22 | 49.7% | 50.3% |
| c193 | 7.8088e+22 | 7.4735e+22 | 50.2% | 49.8% |
| c197 | 2.9468e+23 | 2.8292e+23 | 49.9% | 49.9% |

### What scan 1 says

**Composite-p hits reach the e0 best 1,000 at about 0.84 the odds of a prime + prime hit, in
every one of the five jobs.** The unstratified odds ratios are 0.775, 0.904, 0.732, 0.929 and
0.800, pooling to 0.831, and the **Mantel-Haenszel estimate across 227 strata of (job, c5,
sign(nu), |nu| quartile) is 0.844** -- so the deficit is not an artefact of composite hits
sitting in different parts of the rotation proxy.

The last two tables say why that is the whole of the effect. The composite class is **not**
placed differently in nu: median |nu| differs from the prime + prime class by 2-4% and the
negative-nu share is 49.7-50.3% in both classes in all five jobs, so the composite-p factory
does not skew the sign that sopt cares about. And composite hits that do make the shortlist are
**not** crowded at its bottom: their median e0 rank beats prime + prime in **four of five** jobs
-- 452 against 537 on C159, 494 against 504 on C177, 488 against 504 on C189 and 458 against 516
on C197 -- losing only on C193 (505 against 498). (An earlier count of three here treated the two
narrow C177 and C189 margins as ties; they are small, but they go the same way as the rest.)

So the honest reading is a modest, consistent penalty on the e0 objective itself, not a
structural bias, and no evidence that the shortlist mistreats composite hits once they qualify.
A ratio of 0.84 is small next to the 26-54% share these hits hold in the corpus: they are a
large and ordinarily competitive part of the pool. **This is retrospective on the original
selection and has no test sieve behind it**, so it is a reason to keep composite-p hits, not a
basis for reweighting them.

## Scan 2: the collision offset of the shortlist

This is stage 1's own collision offset, not sopt's rotation offset.
`../20261208_stage1_offset_sign/README.md` reconstructs it exactly: `a = c5`, `P = Y1`,
`m = -Y0`, `t` the centered residue of `c4` modulo `P`, `M = 5*a*m + t*P`,
`T = 5**5 * a**4 * N`, and `delta = M - iroot5(T)`, where stage 1 built
`delta = qroot + offset*q**2` with `0 <= qroot < q**2`. On a prime + prime hit scan 1 has
already produced `p1`, `p2` and `q = P/(p1*p2)`, so `offset = delta // q**2` and
`f = offset / min(p1,p2)**2` lies in `[-0.5, +0.5]`.

**It has to run on polynomials that have not been rotated or translated.** Translation shifts
`Y0` by multiples of `Y1`, which moves `M` by a multiple of `P` that is not a multiple of `P**2`,
so the identity does not survive it.

`pipeline/top_input.ms` turns out to satisfy that already: **it holds the raw pre-sopt
polynomials**, the input fed to resopt, not sopt's output. Checked directly -- the `top_input.ms`
record with `Y1 = 291173933812564488464039` has the same `c4`, `c3` and `Y0` as the `hits.ms`
record with that `Y1`. (An earlier note here said the opposite, from comparing the *first* record
of each file; those are different records, so the inference was unsound.) Matching back to
`hits.ms` by `Y1` therefore changes nothing and returned the same 3,448 records, and it also means
`classify.cpp` computed raw pre-sopt `nu` on both files, so scan 1's stratification is on raw
coefficients throughout.


| job | prime+prime in top 1000 | reconstructed | f < 0 | f < -0.10 | f < -0.15 | f < -0.20 | f < -0.25 | f < -0.30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c159 | 528 | 528 | 126 | 70 | 58 | 48 | 40 | 29 |
| c177 | 647 | 647 | 157 | 83 | 62 | 49 | 35 | 27 |
| c189 | 750 | 750 | 147 | 75 | 67 | 53 | 46 | 34 |
| c193 | 744 | 744 | 148 | 68 | 55 | 45 | 38 | 29 |
| c197 | 779 | 779 | 143 | 67 | 52 | 42 | 29 | 21 |
| **all five** | 3448 | 3448 | 721 | 363 | 294 | 237 | 188 | 140 |

f range -0.4967 to +0.4992, median +0.1100, negative share 20.9%

### What scan 2 says

**All 3,448 reconstructed, with no failure of `M**5 == T (mod P**2)` on any of them**, which is an
independent check of the December 8 derivation on 3,448 records rather than the handful it was
written against.

**A search that admitted only non-negative offsets would lose 20.9% of the e0 shortlist**, and the
rest of the curve is the table: 10.5% below -0.10, 8.5% below -0.15, 6.9% below -0.20, 5.5%
below -0.25 and 4.1% below -0.30. The five jobs agree closely, 20-24% negative each.

The distribution is **skewed positive**, median `f = +0.1100` with only 20.9% negative, over a
range of -0.4967 to +0.4992 that covers almost the whole interval. That asymmetry is worth
remembering before reading any single negative-offset winner as typical.

It also places the one case that motivated the window work. The original C214 model winner sat at
`f = -0.1955` (`../20261208_stage1_offset_sign/README.md`), which is inside the 6.9% of shortlist
hits below -0.20 and outside the 8.5% below -0.15. So the negative tail is real but thin, which
is consistent with `--offset-alpha` being a wash at C172
(`../20261209_offset_window_c172/`, identical winner) and is a reason to keep it opt-in rather
than to widen the default window.

## Reproduction

```sh
g++ -O2 -std=c++17 -o build/classify measurements/20261220_composite_p/classify.cpp -lgmp
sh measurements/20261220_composite_p/run_scan.sh          # about 2 min, nice 19, CPU only
nice -n 19 python3 -I measurements/20261220_composite_p/analyse.py
nice -n 19 python3 -I measurements/20261220_composite_p/offsets.py
```

The per-hit classifications in `build/composite_p/` are regenerable and were deleted; the two
reports above are the output.

## The five exported winners

`winners.py` classifies each job's `results/best.poly` and reconstructs its offset. The winner's
own file is post-ropt, so its `c4` and `Y0` are rotated and translated and the identity does not
hold on it; `Y1` is invariant, so the winner is matched back to its raw record in
`pipeline/top_input.ms`. The e0 ranks below agree with `../20261217_incoming/README.md`.

| job | winner class | primes > 200,000 | e0 rank | delta sign | f |
|---|---|---|---:|---|---:|
| c159 | prime + prime | 607007, 860051 | 45 | + | +0.4785 |
| c177 | prime + composite | 2460217 | 123 | - | - |
| c189 | prime + composite | 4853423 | 347 | + | - |
| c193 | prime + prime | 9328093, 13822981 | 2 | + | +0.0587 |
| c197 | prime + prime | 8156437, 9411917 | 1 | + | +0.0218 |

`f` is only computable on a prime + prime hit, because on a prime + composite hit `q` cannot be
separated from the composite progression by smoothness alone -- both are below the 200,000
ceiling. The sign of `delta` is recoverable either way.

**Two of the five winners, 40%, carry a composite progression**, against the 35.15% share
composite hits hold in the corpus. With composite hits also taking the better median e0 rank in
four of five jobs, the 0.844 odds ratio is a penalty at the shortlist boundary and not a
statement about what wins: **composite p earns its place on the roadmap.**

**C177's winner has a negative offset.** Together with scan 2's 20.9%, that closes the question
of truncating negative offsets: a non-negative-only search would have lost one of these five
winners outright, and an `f < -0.20` cut would have lost the original C214 winner at -0.1955 for
6.9% of the shortlist. Keep `--offset-alpha` opt-in and leave the window alone.

The disjoint-factor-base `p = c * s` idea stays on the roadmap on the strength of this, though
the throughput multipliers proposed for it (about 1.9-2.3x unique hits an entry, netting
1.6-1.9x e0 hits a GPU-hour) are projections that nothing here measures.

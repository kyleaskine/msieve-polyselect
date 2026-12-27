# Transform item 4, step 3: skipping gcd(p, q) for proven-coprime p

**Status: implemented, verified, and measured at 1.022x on C217 and nothing on C193 or
C172.** Whether that is worth its complexity is a judgement call, set out at the end rather
than assumed. `-DPS_TRANS_COPRIME=0` disables it.

## What changed

The pp64 transforms skip `s1_gcd_q(p, q)` for the p that `search.cpp` has proved coprime
to every special-q of every batch. Only **large-prime p** qualify: `factory.h` builds each
p as either a product of small prime powers, every factor in [100, 5000], or a large prime,
and a composite p shares a factor with any q carrying one of its own however large p is.
They are a contiguous suffix of each group because `AprogFactory::next` drains `kAlgoEnum`
before `kAlgoPrime`, so one index per group describes them: `PpInfo::coprime_from`.

The proof is `p_min > special_q_fb_max`. Every prime factor of every special-q is at most
`special_q_fb_max` (`q_fb` is initialised with `fb_only = true`, `search.cpp:348`) and every
p of a group is at least `p_min`, so no p of the suffix can divide any q, and being prime it
shares no factor either. Sizing and coverage were measured first, in
`measurements/20261226_coprime_split/`.

**One launch per group, a runtime flag, not a `kAlwaysCoprime` template.** Each thread
computes `coprime = p_index >= coprime_from` once and the gcd sites became
`if (coprime || s1_gcd_q(...) == 1)`, which short-circuits. Splitting each group into a
composite launch and a prime launch -- what this tree's plan originally proposed -- would
have about doubled the launch count, some 54,330 to 109,000 on a C217 window, against a
saving that had not yet been shown to exist. The A/B below has since shown it: 1.12 s on
C217, against an estimated 0.3 s for the extra launches, so the choice still looks right,
but it was made without that number and the estimate has not itself been measured.
Threads take consecutive p, so exactly one warp a group straddles the boundary and
diverges, out of roughly 74,000 on C217's single-root group. The cost of the choice is
that only the gcd is skipped: the zero-product bookkeeping stays compiled in and is simply
never taken on the suffix. It was
worth checking what that costs, and the answer is **nothing**: all 24 pp64 instances have
identical register counts with the flag and without, and no stack frames.

## Safety

`search.cpp` tracks a `mixed` flag and falls back to `coprime_from = num_p`, disabling the
skip, if a composite ever arrives after a large prime. The contiguity holds today and was
checked on nine groups across three windows, but a future change to the factory's emission
order would otherwise turn into wrong polynomials instead of a failure.

`coprime_from` was validated against the composite counts from
`measurements/20261226_coprime_split/`, which were obtained by an unrelated method (trial
division against the primes in [100, 5000]). On C217:

| group | `coprime_from` | composites measured independently | mixed |
|---|---:|---:|---:|
| 1 root | 146433 | 146433 | 0 |
| 5 roots | 16798 | 16798 | 0 |
| 25 roots | 459 (= `num_p`, so off) | 459, i.e. 100% composite | 0 |

The 25-root group disables itself, as it must: a degree-5 polynomial has at most 5 roots
mod a prime, so 25 roots needs a composite.

## Verification

- **`make gate-stage1`: 26 steps, 0 failures**, goldens unchanged. The relevant step is
  `c125_pp64`: its `p_min` is 27760-35253 against a `special_q_fb_max` of 5000, so the skip
  **is** active on the GPU, while `HostBackend` passes `coprime_from = num_p` on purpose
  and computes the gcds. The two agree on 15 polynomials, so the gate compares skipped
  gcds against gcds actually performed, on real data, every run.
- **`make test` 11/11**, including a new `check_coprime_skip` over both pp64 transforms,
  narrow and wide q.
- **The test's control had to be corrected, and the reason is worth recording.** The first
  version used a *prime* p dividing a q and failed: there `p^2` divides `q^2`, so the skip
  computes `q^2 mod p^2 == 0` and writes the same zero the gcd path writes. The arms only
  diverge for a p that shares a factor with q **without dividing it**, which is exactly a
  composite p -- the case `coprime_from`'s restriction to large primes exists to exclude.
  The control now uses p = 196611 = 3 * 65537 and asserts both preconditions (something
  shares, nothing divides) rather than trusting that arithmetic.
- **The boundary is tested**: `coprime_from = 1` leaves the composite p[0] on the gcd path
  and lets only the two primes skip, and must equal the gcd path exactly. Note the
  asymmetry: an off-by-one the safe way (`>` for `>=`) cannot be caught, the gcd path
  always being correct; one the unsafe way lets the composite skip and shows as a
  difference.
- **Both arms compile byte-identical device SASS** (one sha256 for both), the switch being
  on the host-side proof rather than in the kernels. So the A/B below measures the skipped
  gcds and nothing about codegen.

## Wall time

Five rounds, three windows, two arms: **30 runs, 0 mismatches, 0 failures.** Arms reverse
on alternate rounds; each run gated and its hit set checked against bench_box's values.

| window | median paired | ratio of minima | per-round | arm 0 mean | arm 1 mean | saved |
|---|---:|---:|---|---:|---:|---:|
| C172 | 1.0060 | 1.0060 | 0.9837 - 1.0097 | 62.52 s | 62.37 s | 0.15 s |
| C193 | 1.0017 | 1.0016 | 1.0004 - 1.0075 | 55.71 s | 55.54 s | 0.17 s |
| **C217** | **1.0216** | 1.0216 | 1.0166 - 1.0262 | 51.85 s | 50.73 s | 1.12 s |

**Only C217 is a result.** Its five rounds all fall in 1.0166-1.0262 and never cross 1.
C193 at 1.0017 and C172 at 1.0060 are not measurable: C172's round 5 came out at 0.9837,
arm 1 slower by 1.6%, which is the scale of the noise on that window and larger than the
median it is being asked to support.

**C217 leading was the prediction, and it is step 1's shape rather than step 2's.** The
bar was set before the numbers: if C217 had not led, the gcd would have been cheaper than
94% coverage of its single-root group implied and the step would not have been worth
keeping. The mechanism is the same amortization that set step 1's profile: on the short
path a tile holds at most three q, so a per-p-per-q gcd is a visible share of the kernel,
while `r64` spreads it across a tile of many q whose records dominate. That `r64` performs
*more* gcds per p per tile and still gains less is the point -- what matters is the share,
not the count.

## Combined with steps 1 and 2

| window | step 1 | step 2 | step 3 | together |
|---|---:|---:|---:|---:|
| C217 | 1.2396 | 1.0549 | 1.0216 | **1.336x** |
| C193 | 1.0476 | 1.0782 | 1.0017 | 1.131x |
| C172 | 1.0165 | 1.0115 | 1.0060 | 1.034x |

## Is it worth shipping?

For: 1.022x on the window that matters most, consistent across all five rounds; no
regression anywhere; **zero registers**, so none of the silent-occupancy risk that kept
the 12-25 ILP batching out of the tree at a comparable 1.016-1.021x of wall; and a `mixed`
guard that makes the one maintenance hazard fail safe rather than silently wrong.

Against: it is 1.002x and 1.006x on two of three windows, and it adds a field to `PpInfo`,
an accessor to `AprogFactory`, and roughly twenty lines of proof and bookkeeping to
`search.cpp` whose correctness argument spans three files.

The judgement here is that the register-cost difference is what separates this from the
ILP case -- that one was refused for a risk this one does not carry -- and that 1.022x on
C217 is worth twenty lines. It is a close call and the user's to make; nothing about the
change is hard to revert, and `PS_TRANS_COPRIME=0` turns it off without touching code.

## Cleanup

`build/cop_0`, `build/cop_1` and `build/cop_wall_ab` deleted after the numbers were taken.
Rebuild with
`make -j BUILD=build/cop_0 CXXFLAGS="-O2 -g -DPS_TRANS_COPRIME=0"` and rerun with
`sh measurements/20261226_transform_coprime/wall_ab.sh 5`.

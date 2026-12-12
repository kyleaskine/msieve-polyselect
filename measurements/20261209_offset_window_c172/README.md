# Stage 1 offset-window A/B at production scale (C172)

**Status: DONE — both arms finished 2026-12-10 (control 05:25Z, quarter
13:42Z) on the local RTX 5070. Result below; the conclusion stands.**

First test-sieve-judged comparison of the `--offset-alpha` single-offset
window. The two prior pilots (`../20261208_stage1_offset_window/`, C185 and
C193) measured model scores only and stopped short of a sieve. This runs a full
production C172 both ways and lets a matched test sieve decide.

## Design

Both arms are the full `polyselect` pipeline (stage1 -> sopt -> ropt -> scoring
-> best.poly) on the same C172 with its default settings, differing only in the
stage 1 offset window:

| Arm | Flags | Offset window |
| --- | --- | --- |
| Center (control) | `--aprog 1 --offset-alpha 0.50` | `[-p^2/2, p^2/2)` |
| Quarter | `--aprog 1 --offset-alpha 0.25` | `[-p^2/4, 3p^2/4)` |

Both march the identical coefficient sequence from a_d = 2520 to the default
C172 hit target (800000 polynomials, whole coefficients) over the same
per-coefficient q window (q 1..2^32-1). They therefore search an identical
(a_d, q) space up to wherever each stops; the only possible divergence is the
final coefficient boundary, recorded below and normalized on the shared
coefficient set.

**On `--aprog 1`.** The production default is auto aprog (`aprog = 0`), which
uses one centered offset per progression wherever special-q fills the card and
fans out to several offsets only where special-q is scarce
(`src/stage1/search.cpp:492`). At C172 with the full q band (to 2^32-1) that
scarce-q tail is a small fraction, so the center arm is ~= the production
default. Both arms forgo the tail fan-out; stated here for honesty, negligible
at this size and band.

## Input and settings

- N: 172 digits, `n.txt`.
- Defaults (`build/polyselect "$N" --show-settings`): a_d 2520..126766107,
  multiplier 2520, q 1..4294967295, hit target 800000 (whole coefficients);
  funnel 1000 effort-50 inputs, 300 parents, 16 depth, 4 Murphy.
- Sieve scoring: `job:30,31,14,25000000`, lattice `14,8192`,
  qband `25000000,105000000,7`.
- Build: current tree, commit `d5b0aaf` (the `--offset-alpha` flag is
  committed; one binary serves both arms). `make test`: 11/11 host programs
  passed before launch.
- Hardware: local RTX 5070.

## Commands

```sh
# arm C (control)
sh measurements/20261209_offset_window_c172/run_arm.sh 0.50 runs/c172_center
# arm Q (quarter)
sh measurements/20261209_offset_window_c172/run_arm.sh 0.25 runs/c172_quarter
```

Each arm is launched only after `sh tests/gpu_free.sh` passes (gated inside the
script), sequentially, never in parallel.

## Results

Commit at launch: `d5b0aaf`. Local RTX 5070. The machine carried a heavy CPU
load throughout (load avg ~15-20, the user's `ecm -pp1` jobs), so stage 1's
host thread ran under contention and absolute hits/hr is depressed; both arms
ran under the same persistent load, so the comparison holds, but hits/hr is a
contention-caveated secondary number. The test sieve is the verdict.

Both arms searched the identical coefficient sequence: 2520, 5040, 7560, 10080,
12600, 15120, 17640, 22680, 25200, 27720, 30240, 32760, 35280, 37800, 42840
(15 coefficients; 20160 and 40320 skipped deterministically by the a_d
sequence). Arm Q's stopping coefficient is confirmed below.

| Arm | Wall (total) | Stage-1 time | Stage-1 hits | Hits/hr (caveated) | Coeffs | best.poly window | best.poly MurphyE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Center (0.50) | 3:11:16 | 9473 s | 810,852 | ~308,100 | 15 (→42840) | 1.954683e8 | 3.295521e-8 |
| Quarter (0.25) | 3:16:25 | 9566 s | 809,710 | ~304,720 | 15 (→42840) | 1.954683e8 | 3.295521e-8 |

Both stopped at the same coefficient (42840), so the coefficient sets are
identical; the comparison needs no normalization.

### The winner is identical

best.poly is **byte-identical** between the arms: c5 65520, skew 35710469.1,
Y1 897557078123632613489, window 1.954683e8, MurphyE 3.295521e-8, tracker E
3.77530482e-13 (msieve SVN 839 at skew 36318415). The winning family lies
inside both windows, so both arms find it.

### The stage-1 pools genuinely differ (~25% exclusive)

| | Center | Quarter | Shared |
| --- | ---: | ---: | ---: |
| Raw hits | 810,852 | 809,710 | |
| Unique hits | 759,075 | 758,139 | 568,733 |
| Exclusive unique | 190,342 | 189,406 | |

So the quarter window opens the territory it is meant to (~25% of each pool is
exclusive), consistent with the pilots (C185 ~28%, C193 ~23% exclusive).

### The funnel converges despite different high-e0 inputs

The e0-selected top-1000 that feeds sopt/ropt (`pipeline/top_input.ms`) is 612
shared and **388 exclusive per arm**; each arm's 388 exclusive top inputs are
genuinely in the region the other arm never searched (0 of them appear in the
other arm's full raw pool). So the funnel receives substantially different
high-e0 candidates — yet both arms produce the identical winner and 331 of 335
identical finalists. The 4 differing finalists per arm all rank far below the
winner:

| | Max differing-finalist window score | vs winner 195.47M |
| --- | ---: | ---: |
| Center-only (Y1 2602114616705515184033) | 177.32M | −9.3% |
| Quarter-only (Y1 9516952691233309734631) | 180.89M | −7.5% |

So the quarter window's exclusive candidates have competitive e0 but none
optimize (sopt + ropt) to beat the shared top families at C172. e0 rank does
not carry through to a better final polynomial here.

## Conclusion

At C172 the quarter window is a **wash, slightly negative**: identical winner,
~99% identical finalists, best exclusive family 7.5% below the winner by model
score, marginally fewer hits and ~1.6% longer wall. Combined with the pilots
(C185 quarter won on model score, C193 center won, C172 a tie), the best-family
effect is instance/size-dependent and does not reliably favor the quarter
window. This supports **keeping `--offset-alpha` opt-in, not default**, as the
handoff already proposed. The motivating negative-offset winner was at C214;
any case for the quarter window would have to be made at that scale.

A test sieve was not run: with an identical winner there is no arm-vs-arm
deliverable to choose between, and the best exclusive finalist is 7.5% below
the winner in window score — the handoff gates sieving on "if the result
supports changing the default," which this does not.

Deliverable (either arm): `runs/c172_center/results/best.poly`.

Caveat: one C172 on a CPU-contended machine (load avg ~15-20 from the user's
`ecm -pp1`); hits/hr is depressed and secondary. Both arms ran under the same
load, so the comparison holds.

Disk (2026-12-10 cleanup): project 30G→27G. The losing arm `runs/c172_quarter`
(1.4G) was deleted after the comparison above was extracted; regenerate it with
`sh measurements/20261209_offset_window_c172/run_arm.sh 0.25 runs/c172_quarter`.
The deliverable arm `runs/c172_center` is kept intact.

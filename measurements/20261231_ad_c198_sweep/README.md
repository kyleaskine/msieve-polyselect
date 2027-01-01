# Leading coefficient at C198: the per-hit tail law, and what throughput does to it

2026-12-31. RTX 5070, CUDA 13.5, g++ 13.3.0, `build/polyselect` at `02471dc` plus the
uncommitted skew-note change. Four leading coefficients searched over one fixed special-q
window on one C198 composite, then an interleaved control for the hit rate.

## Question

Which leading coefficient should stage 1 use? Two earlier findings pointed opposite ways.
`20261230_ad_tail_law` found that per hit the best tail sat at or near the *smallest* a_d in
5 of 6 runs, while the C208 by-coefficient data found the share of the best 10,000 per hit
falling 1.20 -> 0.81 from 360360 to 3243240 and read msieve's log as showing flat throughput.
Neither separated the two things that move together when a_d grows: projective alpha improves
(more small primes dividing a_d) while the coefficient itself gets larger.

## Method

`N.txt` is the C198. Every arm ran `polyselect stage1` over the identical window
q in [1e9, 2.1e9] at `--stage1-norm 1.0041708600864063e+30`, then `polyselect sopt
-sopteffort 0` over its `hits.ms`, and kept one `a_d exp_E` line per hit (`expE_<a_d>.txt`).

No ropt. A first attempt used the full `polyselect run` pipeline and spent 31 of its 33
minutes in Stage 3 breadth, which a tail measurement does not use. Dropping to
stage 1 + effort-0 sopt cut the cost about tenfold.

Arms, chosen to separate alpha from size:

| a_d | factorisation | why |
|---|---|---|
| 55440 | 2^4*3^2*5*7*11 | matched pair with 60060: 1.083x in size, alpha_proj 0.055 nats apart, opposite sign |
| 60060 | 2^2*3*5*7*11*13 | the other half of the pair |
| 180180 | 2^2*3^2*5*7*11*13 | 3x the size of 60060 |
| 720720 | 2^4*3^2*5*7*11*13 | 12x the size of 60060 |

`sweep.sh` ran them; `sweep_timeline.txt` is its log. `analyze.sh` rebuilds the table through
`20261230_ad_tail_law/summarize_e0.py` and `tail_law.py`. alpha_proj is the closed form
`-sum (log p/(p-1))(1 - p^-e)` over p^e || a_d, checked against the per-arm measurements.

## Results

Ranked at equal rank fraction (top 0.2%), so differing hit counts compare fairly.

| a_d | alpha_proj | n | mean exp_E | f0.002 | delta | hits/s |
|---|---|---|---|---|---|---|
| 55440 | -1.9560 | 31,749 | 58.983 | **55.640** | — | 25.14 |
| 60060 | -1.9012 | 47,308 | 59.051 | 55.710 | +0.070 | 25.19 |
| 180180 | -2.0233 | 78,673 | 59.023 | 55.710 | +0.070 | 30.04 |
| 720720 | -2.1533 | 58,397 | 58.994 | 55.750 | +0.110 | 34.70 |

**Per hit, a two-parameter law fits all four:**

    exp_E tail  =  const + alpha_proj + 0.1185 * ln(a_d)

R^2 = 0.99936, residuals -0.0017 / +0.0040 / -0.0040 / +0.0017 nats over a 13x range of a_d.
Two things follow. alpha_proj carries into the tail at about 1:1, unlike in the mean, where
`20261230_ad_tail_law` found it almost entirely cancelled by the compensating rest term
(27720: d alpha_proj -0.3552 but d mean exp_E only -0.0178). And the size penalty is 0.1185
nats per nat of a_d, against the 0.046 the C208 data suggested.

**The hit rate rises with a_d, and that is real.** The four arms ran in chronological order
and their rates rose monotonically with time, which CPU contention easing overnight would also
produce (CLAUDE.md warns about exactly this). Five interleaved back-to-back pairs over
q in [1e9, 1.05e9] (`rate_ab.sh`, `rate_ab.tsv`) separate a_d from the clock:

| a_d | hits | hits/s | sd |
|---|---|---|---|
| 55440 | 1,521 every repetition | 24.69 | 0.20 |
| 720720 | 2,677 every repetition | 33.13 | 0.17 |

Ratio 1.342, against 1.380 from the arms hours apart: the rate difference belongs to the
coefficient, not the time of day. 55440 also ran at 24.69 hits/s here against 25.14 in the
arm two hours earlier, so ambient drift over the sweep was about 2%. Hit counts were identical
in all five repetitions, as the determinism invariant requires.

So rate ~ a_d^0.115, and at theta = 0.41 that volume is worth 0.0470 nats per nat of a_d:

    net cost of size  =  0.1185 - 0.0470  =  0.0715 nats per nat of a_d

## What it means

The closed form says raising p's exponent from e to e+1 improves alpha_proj by
`log(p)/p^(e+1)` at a size cost of `log(p)`, so the gain per nat of a_d is `1/p^(e+1)`.
Setting that against the net cost gives a decision rule:

    include p at exponent e+1  while  p^(e+1) < 1/0.0715 = 14

That admits 2 up to 2^3, 3 up to 3^2, and one each of 5, 7, 11, 13, and excludes 17 and above:

- unconstrained optimum **2^3*3^2*5*7*11*13 = 360360**
- under `AdSequence`'s `power_limit` of 2 at <=200 digits, **2^2*3^2*5*7*11*13 = 180180**

180180 is the arm that measured joint best per unit time (net -0.003 nats), which is the
rule's own prediction for this composite.

**Per unit time**, using each arm's measured rate:

| a_d | per-hit penalty | throughput credit | net |
|---|---|---|---|
| 55440 | +0.000 | 0.000 | +0.000 |
| 60060 | +0.070 | 0.001 | +0.069 |
| 180180 | +0.070 | 0.073 | -0.003 |
| 720720 | +0.110 | 0.121 (controlled) | -0.011 |

Size is nearly free once volume is credited; what separates these coefficients is alpha_proj
relative to size. 60060 has the worst alpha_proj of the four and is the only clear loser.

This reverses the per-hit reading. Per hit, smaller is better and the rule would land near
2520; per unit time the optimum moves up to the 180180-360360 family. Both of the earlier
findings were right about their own quantity, and `20261230_ad_tail_law`'s "5 of 6 runs best
at the smallest a_d" is a per-hit result that does not survive the throughput credit.

## Limits

- The rate exponent r = 0.115 comes from one controlled pair. The arms give r = 0.025 (55440
  vs 60060), 0.151 (vs 180180) and 0.147 (vs 720720), but those are confounded with time. Call
  it r = 0.115 +/- 0.05, so the net cost is 0.0715 +/- 0.02 and the rule's threshold spans
  about 11 to 20. **11 and 13 sit right at that boundary**, which is why 180180, 360360 and
  720720 measure near-tied and why the choice among them is not settled here.
- The C208 data read msieve's throughput as flat across 360360 -> 3243240, which contradicts
  r = 0.115 if r is constant. Those coefficients are all above 720720, so the rate gain may
  saturate; if it does, the net cost above 720720 reverts toward the full 0.1185 per nat and
  the optimum is capped near 360360. Untested, and testable the same way.
- Every arm here is >= 55440. The per-hit law is fitted only over [55440, 720720]; the claim
  that small a_d is worse per unit time is an extrapolation below that range, not a measurement.
- One composite, one window, one norm. f0.002 resolution is about 0.037 nats, so the +0.070
  per-hit gaps are near 2 sigma individually; the law's R^2 rests on their consistency, not on
  any single gap.
- No test sieve. exp_E tail position is a proxy for polynomial quality, which the test sieve
  judges.

## Reproducing

The scripts address `build/adtest_c198/` by absolute path and read `N.txt` and
`coeff_<a_d>.txt` from it, so restore that directory first:

    mkdir -p build/adtest_c198
    cp measurements/20261231_ad_c198_sweep/*.sh measurements/20261231_ad_c198_sweep/*.py \
       measurements/20261231_ad_c198_sweep/N.txt build/adtest_c198/
    for a in 55440 60060 180180 720720; do echo $a > build/adtest_c198/coeff_$a.txt; done

(Those four are what `sweep.sh` iterates, not ad_lever's five. An earlier version of
this block listed ad_lever's coefficients by mistake, so following it would have left
`sweep.sh` reading three files that do not exist.)

    sh build/adtest_c198/sweep.sh      # four arms, about 2.2 h of GPU
    sh build/adtest_c198/rate_ab.sh    # the interleaved rate control, about 15 min
    sh build/adtest_c198/analyze.sh    # the table above

`build/adtest_c198/` was deleted after this write-up. `expE_<a_d>.txt` here are the per-hit
exp_E values the conclusions rest on; the stage-1 run directories and the verbose sopt
transcripts were not kept, and rerunning `sweep.sh` rebuilds them.

Disk after this write-up: `build` 224M, `runs` 24G.

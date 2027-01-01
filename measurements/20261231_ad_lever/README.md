# a_d over a 1143x lever arm, at one controlled stage-1 norm (C198)

2026-12-31, evening. RTX 5070, card otherwise idle (zero contention logged across the whole
4 h run). Queue items 1-4 of the afternoon list; item 6 was scoped, not run (`item6_scope.txt`).

## Why this exists rather than two more arms on yesterday's sweep

Two problems with `20261231_ad_c198_sweep/`, both found before any new data was taken:

1. **Its arms did not share a stage-1 norm.** `coeff_bounds()` caps the norm at
   `1637.8 * m0^0.7` with `m0 = (N/a_d)^(1/5)`, so the cap tightens as `a_d^(-0.14)` and
   binds above a_d ~467,000 at this N. Of the four published arms, 55440, 60060 and 180180
   all ran at the requested 1.0042e30, but **720720 ran at 9.4562e29, 0.0601 nats tighter**.
   The logs confirm the model exactly: 2520 and 55440 at 1.00e30, 720720 at 9.46e29,
   2882880 at 7.79e29. At f0.002 the published slope survives it (0.1185 -> 0.1142 with
   720720 dropped, and leave-one-out spans only 0.1178-0.1199), so the headline stood -- but
   extending to 2882880 at the same requested norm would have added a point **0.28 nats
   tighter**, a confound the size of the effect.
2. **Its slope depended on which tail depth you read**: c = 0.0984 at f0.001, 0.1185 at
   f0.002, 0.1305 at f0.005, 0.1327 at f0.01. The +/-0.004 residuals quoted at f0.002
   understated the real uncertainty; f0.002 simply happened to be the cleanest depth.

So every arm here runs at **`--stage1-norm 7.6e29`**, below the cap for every a_d up to
3243240, making the effective norm identical throughout. That makes this self-contained
rather than an extension, and it is why no arm is shared with yesterday.

## Method

Five coefficients spanning **1143x**: 2520, 55440, 180180, 720720, 2882880. The lever arm,
not the hit count, is what buys precision here -- the spread in ln(a_d) rises from sxx 4.32
to 28.9, which is 2.59x better on a slope's standard error at the same per-point noise.

- **Phase 1, rate** (`rate.sh`): 5 coefficients x 5 interleaved rounds over q in
  [1e9, 1.05e9], **serpentine** (odd rounds forward, even reversed) so a linear drift in
  ambient load cancels inside a round instead of loading onto whichever coefficient always
  ran last. 25 gated runs.
- **Phase 2, tail** (`arms.sh`): the same five over q in [1e9, 1.4e9], stage 1 then
  `sopt -sopteffort 0`. Same q range for every arm, so any variation of quality with q
  cannot load onto one coefficient; unequal n is what rank *fractions* normalise away.
  The window was sized from phase 1's own first point, not copied from yesterday: small a_d
  has a much wider p range (12.27M-29.45M at 2520 against 5.68M-13.64M at 2882880, which is
  the rate effect itself), so yesterday's [1e9, 2.1e9] would have cost 2 h on that arm alone.

Every GPU command passed a four-part gate: nvidia-smi's compute-app list with this tree
filtered out, `tests/gpu_free.sh`, a **continuous 45 s** `dmon` observation on max (not mean),
and a Windows-side check excluding the WSL VM (see "The gate" below). The per-run timer
starts **after** the gate: an earlier draft started it before, which would have charged any
wait for the card to the measured seconds on a measurement whose entire result is seconds.

## Results

### Phase 1: rate ~ a_d^r, with r pinned

    a_d         rounds    hits/s       sd   ln rate
    2520             5    13.346    0.022    2.5912
    55440            5    20.167    0.000    3.0040
    180180           5    23.113    0.067    3.1404
    720720           5    28.483    0.137    3.3493
    2882880          5    36.156    0.393    3.5879

**r = 0.1394**, R^2 0.99588, fit s.e. 0.0052. Per round: 0.1387, 0.1376, 0.1410, 0.1400,
0.1396 -- **sd 0.0013**. Forward rounds (0.1387, 0.1410, 0.1396) and reverse rounds (0.1376,
0.1400) interleave with no systematic gap, so the serpentine control shows no drift artifact.

This **supersedes r = 0.115 +/- 0.05** from yesterday's single pair: the standard error falls
about 38x, and the value is higher. Hit counts were byte-identical in every repetition of
every coefficient (2882880 2,791 five times; 720720 2,626 five times), so only the timing
varies -- the determinism invariant doing exactly what it is for.

**The rate gain does not saturate above 720720; it steepens.** Segment slopes:

    2520 -> 55440        0.1337
    55440 -> 180180      0.1173
    180180 -> 720720     0.1470
    720720 -> 2882880    0.1669

This **contradicts** the C208 reading that throughput was flat over 360360 -> 3243240, which
yesterday's write-up flagged as possible saturation. It is not saturating over this range.
Caveat: the segment slopes wobble because rate is not a pure function of a_d *size*. Hits per
unit q are not even monotonic -- 2520 yields 4,463 per 5e7 against 55440's 1,452, because the
p range is wider -- and 55440 is the only arm without the prime 13. The power law is a fit
across coefficients of differing factorization, not a law in a_d alone.

### Phase 2: the tail slope, now stable across depth

    a_d                n  alpha_proj       mean    f0.002
    2520           35230     -1.6947    58.9101   55.4600
    55440          11091     -1.9560    58.8639   55.6100
    180180         27757     -2.0233    58.9308   55.7400
    720720         21060     -2.1533    58.9120   55.6800
    2882880        21996     -2.1858    59.0026   55.8300

`tail - alpha_proj = const + c * ln(a_d)`:

    depth        c        R^2      s.e.
    f0.001  0.1209    0.85607    0.0286
    f0.002  0.1212    0.98503    0.0086
    f0.005  0.1289    0.98122    0.0103
    f0.01   0.1273    0.99020    0.0073

**c = 0.121-0.129 across depths, against 0.098-0.133 published.** The depth-dependence that
was the second problem above is largely gone; the wide lever arm is what fixed it. alpha_proj
is the closed form `-(log p/(p-1))(1 - p^-e)` summed over prime powers, which reproduced all
four of yesterday's independently-computed values exactly.

### theta, which is now the binding uncertainty

Fitted per arm over **every** rank in a window rather than five rank points:

    a_d          ranks 1-20   1-100   1-1000   20-5000
    2520             0.5578  0.5361   0.4326    0.4519
    55440            0.2298  0.3012   0.4083    0.5491
    180180           0.4739  0.4784   0.4023    0.4397
    720720           0.8089  0.6248   0.4462    0.4649
    2882880          0.3897  0.3557   0.3951    0.4743
    median           0.4739  0.4784   0.4083    0.4649
    sd across arms   0.2146  0.1317   0.0216    0.0429

Over ranks 1-20 -- where yesterday took it -- theta scatters from 0.23 to 0.81 and the median
is unstable. **Over ranks 1-1000 it is stable to sd 0.0216 and gives theta = 0.4083**, which
is essentially the 0.409 implied by yesterday's numbers. Having pinned r to +/-0.0013, theta
is now the dominant term: the experiment moved the bottleneck rather than removing it.

### The net, and the rule

    net = c - theta*r;  include p at exponent e+1 while p^(e+1) < 1/net

    theta from        theta       net     1/net
    ranks 1-20       0.4739    0.0551      18.1
    ranks 1-100      0.4784    0.0545      18.3
    ranks 1-1000     0.4083    0.0643      15.6
    ranks 20-5000    0.4649    0.0564      17.7

Taking the stable theta: **net = 0.0643 nats per nat, threshold 15.6**, and the rule picks
**2^3 * 3^2 * 5 * 7 * 11 * 13 = 360360** -- the same answer yesterday's looser measurement
gave, now from a 1143x baseline with a norm control. Across depths and theta choices the
threshold spans 14.1-18.3, which **brackets 2^4 = 16**, so 360360 and 720720 cannot be
separated: they differ by `ln(2)*(net - 1/16) = 0.0012 nats`, orders below resolution.

### The model predicts the right direction on every pair

Comparing arms at equal time with `M = f0.002 - theta*ln(rate)` (lower better), against
720720, which measured best:

    a_d       factorization          predicted  measured     error
    2520      2^3*3^2*5*7              +0.0950   +0.0895   -0.0055
    55440     2^4*3^2*5*7*11           +0.0324   +0.0710   +0.0385
    180180    2^2*3^2*5*7*11*13        +0.0408   +0.1453   +0.1044
    2882880   2^6*3^2*5*7*11*13        +0.0566   +0.0526   -0.0040

**Signs correct on 4 of 4**, rms error 0.056 nats. Each is a distinct prediction: add 13 to
55440, add a 2 to 180180, do not add 2^5 or 2^6 to reach 2882880, and 2520 is too small.
The worst case is 180180, predicted 0.041 and measured 0.145.

The whole measured spread over 1143x is only **0.145 nats**, so per unit time the choice of
a_d is far flatter than per hit -- which is the practical finding. Which arm "wins" even
changes with tail depth (720720 at f0.001 and f0.002, 55440 at f0.005 and f0.01).

## Superseded by two results from review (2027-01-01)

A review (Gemini, via the user) supplied two things this write-up needed, both checked here
against the code and the raw data rather than taken on trust.

### 1. The rate exponent is derivable, and the C208 "contradiction" dissolves

Above, r = 0.1394 steepening through 2882880 is flagged as contradicting C208's flat
throughput over 360360 to 3243240. They are consistent, and `coeff_bounds()`
(`src/stage1/coeff.cpp:50-67`) says why. Verified line by line against that function:

**Uncapped** (`norm_max_user < 1637.8 m0^0.7`, which this measurement forced on all five arms
by fixing NORM at 7.6e29):

    m0 = (N/a_d)^(1/5)                  ->  m0          ~ a_d^(-1/5)
    skewness_min = (m0/norm_max)^(2/3)  ->  skewness_min ~ a_d^(-2/15)
    coeff_max = norm_max/sqrt(skew_min) ->  coeff_max   ~ a_d^(+1/15)
    target = coeff_max/m0               ->  target      ~ a_d^(+4/15)
    p_max = sqrt(0.5/target)            ->  p_max       ~ a_d^(-2/15) = a_d^(-0.1333)

Work per special-q root goes as pi(p_max) - pi(p_min) ~ p_max/ln(p_max) while collisions per
root depend only weakly on p_max, so **hits/s ~ a_d^(+2/15) = a_d^(+0.1333)** against the
**measured r = 0.1394** -- 4.5% apart, in the direction the ln term predicts. The measured
rate is no longer an empirical constant; it is the norm law read off the code.

**Capped** (`norm_max = 1637.8 m0^0.7`, which binds in production above a_d ~ 467,000 at this
C198 and at *every* a_d >= 360360 on a C208):

    norm_max ~ m0^0.7  ->  skewness_min ~ m0^0.2  ->  coeff_max ~ m0^0.6
    target ~ m0^(-0.4) ~ a_d^(+0.08)  ->  p_max ~ a_d^(-0.04)

3.3x flatter, so the rate refund collapses and theta*r falls from about 0.057 toward 0.016.
**Fixing the norm at 7.6e29 is what isolated the tail slope c cleanly, and it is also what
switched off the cap that flattens production throughput.** Both measurements were right
about their own regime; this one does not describe production above the cap.

### 2. Equal-time quantiles, which need no theta at all

`theta` is identified below as the binding uncertainty. It can be avoided. Phase 1 measured
`rate(a_d)` exactly, so arms can be compared at equal stage-1 time straight from
`expE_<a_d>.txt`: read arm i at quantile `f0 * rate(2520)/rate(i)`, since more hits in the
same time make its k-th best a rarer event in its own distribution. Recomputed here
independently and reproducing the review's table to the digit:

| a_d | n | f0=0.002 | f0=0.005 | f0=0.01 | f0=0.02 |
|---|---|---|---|---|---|
| 2520 | 35230 | 55.45 (k=70) | 55.78 (k=176) | 56.09 (k=352) | 56.36 (k=705) |
| 55440 | 11091 | 55.47 (k=15) | 55.73 (k=37) | 56.01 (k=73) | 56.29 (k=147) |
| 180180 | 27757 | 55.52 (k=32) | 55.85 (k=80) | 56.14 (k=160) | 56.39 (k=321) |
| 720720 | 21060 | **55.22** (k=20) | 55.78 (k=49) | 56.08 (k=99) | 56.33 (k=197) |
| 2882880 | 21996 | 55.51 (k=16) | 55.81 (k=41) | 56.06 (k=81) | 56.35 (k=162) |
| | **spread** | 0.300 | **0.120** | **0.130** | **0.100** |

**Over f0 = 0.005 to 0.02 the whole 1143x range of a_d sits inside 0.10-0.13 nats per unit
time**, against 0.380 nats per *hit* at f0 = 0.002. The f0 = 0.002 row's 0.300 is 720720's
k=20 reading, and the cause is worse than the review said: its top is **three** identical
53.31 values, not two, plus pairs at 54.66, 55.13, 55.17 and 55.22 -- a handful of
near-duplicate hits, which is also why its ranks 1-20 theta came out at 0.809.

So the conclusion stands without the theta conversion that carried it: **the a_d ladder is
already flat, and no further GPU time on a_d is worth spending.** The rule derived below
(threshold 15.6, picking 360360) survives, but it is now a tie-break inside a 0.1-nat band
rather than an optimisation.

### 3. These arms ran at m64_s2.4, not production m48_s6.0

`rate.sh` and `arms.sh` -- and `../20261231_ad_c198_sweep/sweep.sh`, and
`../20261221_bloom_pass2/cap_sweep.sh` -- pass no `--p-max-mult`/`--p-scale`, so they used
the compiled defaults, which are msieve's: `kMsievePScale = 2.4`, `kMsievePMaxMult = 64`
(`src/stage1/search.h:123-126`). Production is 48 / 6.0 on every tier of
`polyselect-defaults.json`. The a_d *scaling* is unaffected, p_max moving by a uniform 0.75x
across all arms, but two absolute numbers are not:

- The p ranges quoted here are legacy ones; production's p range is about **1.07x wider**
  (`48(1 - 1/6.0)` against `64(1 - 1/2.4)`).
- **`item6_scope.txt`'s headroom was overstated.** C217's 3,160,247-entry record was also
  measured at m64_s2.4, so production is about **3.39M** against `kMaxSliceEntries =
  4,000,000` -- reaching the cap needs about **1.22x** more p width, not the 1.32x computed
  there. The review put it at 3.54M via a 1.12x factor; 1.07x is what the two formulas give.
  Either way it is nearer than stated, and both sides reach the same recommendation: log
  `record_size` and `slice_bits` on the coefficient line, which costs no GPU time.

## Items 4 and 6

`skew_branches.txt`: the realizable-skew note's branches, exercised end to end in a real
`results/report.txt`. **No GPU and seconds of CPU**, against the 1.3 h of GPU estimated for
code-review finding 8: re-running only the export step cannot reach the GPU, because every
search step is committed (`open_gpus` at `pipeline_cmd.cpp:695` is unreachable) and
`score_cmd.cpp` holds no GPU code. Three branches confirmed plus a real 370-finalist pool.
The **lead branch is still only unit-tested**, and the reason is structural: it needs a pool
whose winner has more than twice the skew of some positively-scored finalist, and no band
tried makes a high-skew polynomial win from the C188 fixture (its low cluster sits within
1.26x of the winner, and the high cluster never tops the pool). 8 of 79 real runs produce it.

`item6_scope.txt`: item 6 is a 1.5-2 h throwaway-build A/B, not the 45 min estimated.
`kMaxSliceEntries = 4,000,000` is **inert on every window we run** (C217 record_size 3,160,247,
C194 680,825, C172 2,077,901 all skip slicing), so testing where the ceiling belongs needs a
window with record_size above 4M and two builds, since the knob was deliberately not ported.

## The gate

`win_gpu_foreign.ps1` reports Windows-side GPU users, which WSL's nvidia-smi cannot see at
all. Four ways such a check silently reads quiet on a busy card, all found by running it --
Get-Counter's artifact first sample, the throwing wildcard, a probe landing inside a cycling
job's gap (measured: a 7 s probe returned quiet at 0.29% while samples two minutes later read
96-100% on every one), and a 3d-only filter being blind to the copy engine. It excludes
`vmwp` (the WSL2 VM, i.e. our own side) and `System` (the NT kernel: 1.0-4.9% on copy with
peaks past 5, present exactly when vmwp is absent, so ordinary OS DMA). That exclusion is
right for "is a Windows-side user on the card" and **wrong** for "is any other job on the
card", since every WSL CUDA job is vmwp -- same measurement, opposite exclusion.

**Open, and it limits the `System` exclusion**: 1.0-4.9% was measured under *this* queue's
load, which transfers little -- stage 1 moves a batch per iteration and nothing else. If the
kernel does DMA on a process's behalf under heavy transfer, a transfer-heavy *neighbour* would
surface partly as `System` and this gate would exclude exactly the contention it exists to
catch. Nothing here can settle that, because nothing here transfers hard enough to find out.
A peer session running streamed Lanczos (continuous matrix-block upload on a 12 GB card, 28M+
columns) is sampling per-process copy attribution under that load and will report back. If
`System` does track transfers, the fix is a discriminator other than a fixed threshold --
comparing against a known-idle baseline on the same workload -- not a different exclusion list.

## Searching for errors in the other direction

The q-range gap above was found after the conclusion was formed and happens to cut with it,
which is weaker evidence than it feels like: it says the conclusion survives that error, not
that the search was symmetric. So two candidates that would *narrow* large a_d's advantage
were looked for deliberately.

**Production does not fix the norm, and this experiment did.** Above a_d ~467,000 the cap
tightens automatically, so in a real run 720720 and 2882880 pay a throughput penalty that the
controlled norm removed. Calibrating from the one coefficient measured at both norms (a_d
55440 over the same window: 1,521 hits at 1.0042e30, 1,452 at 7.6e29, so hits ~ norm^0.167),
the production cap costs 720720 about 1.0% of its hits and 2882880 about 4.2% -- **+0.004 and
+0.017 nats**. Real, in the narrowing direction, and far too small to move the 360360/720720
call, but it was absent from the measurement by construction and is worth naming.

**One median theta for every arm, where theta varies by arm.** Over ranks 1-1000 the per-arm
values run 0.3951 (2882880) to 0.4462 (720720), and the rate credit should arguably use the
theta of the arm whose hits are being multiplied. Recomputed with each arm's own theta, every
gap against 720720 **widens** (+0.064 to +0.174 nats) and 720720 still wins -- so the median
was the conservative choice here, not a favourable one. The median is kept anyway, because the
spread between arms is only about 2x the 0.0216 sd of the estimate, so per-arm theta injects
noise into the comparison.

Neither changes the ranking, and one cuts each way. What none of this touches is the theta
conversion itself, which is the load-bearing assumption and the first limit below.

## Limits

- **The biggest one: this measures a component, and infers the top-level effect.** Every
  number here is stage-1 throughput and exp_E tail position. Neither is what a run delivers;
  a run delivers one polynomial out of sopt, seed selection, ropt and scoring. The theta
  conversion ("a shift of d nats is worth exp(d/theta) times the hits") assumes a better exp_E
  tail buys a proportionally better winner, and **this document's own funnel data says it
  does not**: "e0 filters well, but orders the top weakly" -- winners at e0 rank up to 145 of
  0.36-2.0M hits, resopt barely reordering, and on the C170 and C210 the winning family was
  breadth rank 11 and 6, lifted 9.4% and 8.5% by depth and murphy, with breadth's leader 4.7%
  worse on the C170. So a 0.1-nat improvement in the tail changes which hits enter the e0 best
  1,000, but the eventual winner is picked by ropt lift, which is only weakly correlated with
  exp_E rank. **No amount of rigor inside these measurements can reach that**; only two full
  `polyselect run` jobs at different a_d on one N, compared on final best.poly and then test
  sieved, would. Raised by a peer session after its own fused kernel measured +47.7% standalone
  and came out 1.8% slower end to end, reproducibly and undiagnosed: the benchmark was not
  wrong about the kernel, it was wrong about what replacing the kernel buys.
- **The arms share a q window; production coefficients do not.** Measured with
  `--cpu-reference` at this N and norm, requesting qmax = 2^32-1: a_d 2520 is **formula-bound
  at 3,569,276,191**, while 55440, 180180, 720720 and 2882880 all reach msieve's 2^32-1 cap,
  so their formula bound is higher still. Over [1e9, 2^32-1] that is about **22% less usable
  q for 2520**, worth `theta*ln(1/0.78)` = about **0.10 nats** -- comparable to the entire
  0.145-nat spread measured here, and in the direction that makes small a_d worse than
  reported. It does not touch the arms, which all sat inside every bound at [1e9, 1.4e9], and
  it binds only on a run long enough to exhaust its q range; a time-limited run stops first.
  But a full-range comparison would widen 2520's deficit rather than narrow it.
- One composite, one q window, one norm. Everything here is a C198 at 7.6e29.
- No test sieve. exp_E tail position is a proxy for the quality a test sieve judges.
- `theta` now carries the uncertainty: 0.41 over ranks 1-1000 but 0.47 over 1-20, and the
  threshold moves 15.6 -> 18.1 between them. Pinning it needs the rank curve at the real
  operating depth (the best of 400k-2M), which no single 20-35k-hit arm reaches.
- 55440's arm has only 11,091 hits, so its f0.002 rests on 22 polynomials. The f0.005 and
  f0.01 columns are better supported there.
- Nothing above 2882880 was tested, so the steepening of the rate gain at the top of the
  range is an endpoint, not a trend; and the rule's threshold sits close enough to 17 that
  one more doubling of precision could pull a seventh prime in.
- The five coefficients differ in factorization as well as size, which is why the segment
  slopes wobble; r is a fit across them, not a law in a_d alone.

## Reproducing

The scripts here are the ones that ran, but they address `build/adtest2/` absolutely
(`common.sh` sets `WORK`, and the other scripts source it from there), so restore them first:

    mkdir -p build/adtest2/out
    cp measurements/20261231_ad_lever/*.sh measurements/20261231_ad_lever/*.py \
       measurements/20261231_ad_lever/N.txt build/adtest2/
    for a in 2520 55440 180180 720720 2882880; do echo $a > build/adtest2/coeff_$a.txt; done
    sh build/adtest2/run_all.sh      # phases 1 and 2, about 4 h of GPU, resumes if rerun
    sh build/adtest2/analyze.sh      # the tables above
    sh build/adtest2/skewbranch.sh   # item 4, CPU, seconds

`build/adtest2/` was deleted after this write-up. It held only the scripts and these outputs
in any case: each arm's stage-1 run directory
and sopt transcript were deleted as the arm completed (`arms.sh`), and the phase-1 run
directories as each run was timed (`rate.sh`). The `expE_<a_d>.txt` files here are the
per-hit exp_E values every conclusion rests on.

Disk after this write-up: `build` 224M, `runs` 24G.

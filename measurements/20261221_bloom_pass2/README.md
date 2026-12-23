# Pass 2 of the cooperative Bloom: the hash source, and P again

Follows `measurements/20261219_cooperative_filter/`, which built the cooperative filter and
left two questions open. The second pass over pass 1's survivors needs each survivor's
pass-1 hash `h`. It used to recover it by re-reading the entry's key through a random
gather into `root_array` and recomputing `replay_hash` from scratch. `surv_h` makes pass 1
store `h` as it compacts, so pass 2 reads it sequentially instead.

The open questions, both from the 2026-12-20 review:

1. **Does the gather cost anything?** It was the standing explanation for why raising the
   slice cap (P = 2 to P = 1) came out a wash on 2026-12-19: P = 1 hands pass 2 3.46x more
   survivors, so if pass 2's gathers dominate, the cheaper pass 1 is paid straight back.
2. **With the gather gone, does P = 1 now win?** The prediction on the table was a drop of
   500 ms or more, which would confirm the gather as the bottleneck and unblock chunking.

## Conditions

RTX 5070, sm_120, CUDA 13.5, WSL2. `measurements/20261208_stage1_collision_replay` harness,
built by its `build.sh` (`-rdc=true`, needed for `cg::this_grid().sync()`). The box ran the
user's `ecm -pp1` clients throughout; the user stopped a larger host job partway through, so
load fell from about 9-12 to about 6.

`replay_bloom_select` is REG:34 with the toggle in place and REG:35 without it. Both are
under the 42 registers that six blocks an SM needs, so every arm ran the same 288-block
cooperative grid (`bloom_blocks=288` in each report). Occupancy is not a confound here.

## Arms

`REPLAY_BLOOM_GATHER=1` restores the pre-`surv_h` code exactly: pass 1 stops storing `h`
(`bloom_append` is handed `nullptr`) and pass 2 re-gathers the key and recomputes the hash.
So the measured difference prices the whole change, both halves, not just pass 2's read.

| arm | hash source | slice cap | P on C217 |
|---|---|---|---|
| survP2 | `surv_h` | 3,000,000 (default) | 2 |
| gathP2 | gather | 3,000,000 | 2 |
| survP1 | `surv_h` | 4,000,000 | 1 |
| gathP1 | gather | 4,000,000 | 1 |

C217 records are 3,160,247 entries, so the default cap of 3,000,000 silently ran P = 2 on
every one of them; a cap of 4,000,000 covers a record in one slice.

## Why neither engine_ms nor wall time could answer this

Both were tried first and both are unusable on a loaded box. `engine_ms` is the span between
two CUDA events around the engine, and the engine's found-cap loop waits on the host inside
that span, so host contention inflates it directly. Between two otherwise identical rounds of
the same arm it read 6,618 ms and 13,183 ms as load went from 7.6 to 9.4 - a factor of two
from load alone, against the few per cent the arms differ by. Wall time has the same problem
plus start-up. The four-round 2x2 on those metrics put `surv_h` ahead at P = 2 in 4 of 4
rounds but *behind* at P = 1 in 3 of 4, flatly contradicting its own sanity round; that
is load, not a result, and none of it is reported below.

What does work is nsys: CUPTI records the kernel's own start and end on the device, so launch
gaps, host waits and the blocking-sync spin cannot enter it. The whole of the filter - clear,
mark, select, pass 2 - is inside one `replay_bloom_select` launch, so one kernel's summed
device time is the entire quantity of interest. One lane, so no second lane's launches
interleave. `nsys_ab.sh` runs the arms, `nsys_sum.py` sums them.

## Results

Device milliseconds for the filter phase, C217 a_d 332640, special-q 4294967296 + 2e5
(282 batches, 9.78 G entries), one lane, 8 interleaved rounds of 6 arms. **Every arm in every
round produced hit hash `1accb1ca20e5`**, the hash `measurements/20261208_stage1_collision_replay`
recorded for this window, and the full-window runs below match packed's collision multiset
batch by batch. None of this is a quality trade: the arms differ only in speed.

| arm | filter ms (median of 8) | range | vs packed |
|---|---:|---|---:|
| packed (production today) | 746.83 | 735.79-755.39 | 1.000x |
| count-full (the 2-bit table) | 558.79* | 547.33-921.40 | 1.337x* |
| gather, P = 2 (the Bloom as of 2026-12-19) | 618.47 | 611.99-632.52 | 1.207x |
| surv_h, P = 2 | 616.16 | 605.23-637.52 | 1.212x |
| gather, P = 1 | 550.01 | 542.28-557.58 | 1.358x |
| **surv_h, P = 1** | **492.62** | 479.76-507.74 | **1.516x** |

**That 1.516x is the filter phase, not the engine.** Summed over every kernel in the trace,
the same traces give packed 1,469.37 ms against `surv_h` P = 1's 1,212.80 ms, **1.211x**: the
transform is untouched and is about half the device time, so it dilutes the filter's win by
roughly half. At two lanes a wall-clock figure will be lower again, because the transform of
one lane overlaps the filter of the other. The filter-phase number is the right one for
deciding between filters; the engine number is the right one for expecting a speedup.

count-full's 921.40 ms maximum is round 1, the one round still under the old load; its other
seven reps span 547-566 ms.

***count-full's figure is understated, found in review on 2026-12-22.** `select_full` clears
its table with `cudaMemsetAsync`, once a record, which CUPTI records as a MEMSET and not a
kernel; the summariser summed kernels only, so the control's clears were free while the Bloom's,
being inside its kernel, were charged. On C217 that is 11 records x 282 batches x 19.43 us =
60.3 ms, so count-full is really about **619.1 ms** and the Bloom beats it by **1.257x**, not
the 1.134x below. The summarisers now add `CUPTI_ACTIVITY_KIND_MEMSET`. **The packed comparison
is unaffected** - its only filter memset is `bucket_count`, a few hundred KB a batch - so
746.83 against 492.62, **1.516x**, stands, as does everything derived from it.

Paired by round, so the rotation does the work it was built for:

| comparison | median | rounds won |
|---|---:|---|
| surv_h vs gather, at P = 2 | 1.0012x | 4 of 8 |
| surv_h vs gather, at P = 1 | 1.1123x | 8 of 8 |
| P = 1 vs P = 2, both surv_h | 1.2650x | 8 of 8 |
| P = 1 vs P = 2, both gather | 1.1226x | 8 of 8 |
| surv_h P = 1 vs gather P = 2 | 1.2555x | 8 of 8 |

### What this settles

**The slice cap was the real problem, and the 2026-12-19 "wash" was wrong.** P = 1 beats
P = 2 in 8 of 8 rounds on both hash sources, by 1.26x with `surv_h` and 1.12x even with the
old gather. The earlier conclusion that raising the cap was a wash came from `engine_ms` on a
loaded box, which is not a measure of kernel time; see above. The cap of 3,000,000 against
C217's 3,160,247-entry records was costing about 20% of the filter.

**The gather only matters when pass 2 is big.** At P = 2 removing it is 1.0012x over eight
rounds, four of them losses: nothing. At P = 1, where pass 1 hands pass 2 about 3.5x more
survivors, it is 1.112x in 8 of 8. So the standing explanation for the wash - that P = 1's
cheaper pass 1 was paid straight back by pass 2's gathers - was the right shape but the wrong
size: the gathers are worth 11% of P = 1's pass 2, not the whole of P = 1's advantage.
The two changes are complementary rather than alternatives, and `surv_h` earns its keep only
once the cap is raised.

**The predicted magnitude was still too large.** The 2026-12-20 review put fixing the cap at
678 -> 380-430 ms, better than 1.58x. Measured on the filter phase it is 618.47 -> 492.62,
**1.256x**. Right call, overstated by about a factor of two.

**A correction to this session's own first reading.** The single sanity round of these arms,
run at load about 6, read `surv_h` at P = 2 as 1.53x (967 -> 631 ms). Eight rounds on a quiet
box put it at 1.0012x. One rep under load was worth nothing, and the 1.53x should not be
quoted; it is recorded here only because it was stated out loud before the reps existed.

### Pass 1's survivor count, which the buffer swap used to hide

`select_bloom` swaps the buffer handles so the shared sort-and-emit tail sees pass 2's output,
which left pass 1's counter reachable only through `count2`. It is now read back and reported
as `bloom_pass1_survivors` / `bloom_pass1_peak`. On the 2e5 window (9.78 G entries):

| config | pass 1 survivors | per batch peak | pass 2 out | pass 2 peak |
|---|---:|---:|---:|---:|
| P = 2, seen 2^27 | 69,295,008 | 248,759 | 425,273 | 1,682 |
| P = 1, seen 2^27 | 280,642,373 | 1,008,382 | 1,470,675 | 5,540 |
| P = 1, seen 2^28 | 102,863,820 | 369,806 | - | - |

P = 1 quadruples pass 1's output (4.05x measured against the 4x the fill-squared model
predicts, since doubling a slice's entries doubles the dup Bloom's fill), and pass 2 still
cuts it to 0.015% of entries. **The peak of 1,008,624 over the full window is the number a
production port needs**: `tids` at 4 bytes and `surv_h` at 8 bytes want about 12 MB at that
peak, not the 417 MB that sizing them to `in.size` would take.

### The seen table must stay at 16 MiB

`REPLAY_BLOOM_SEEN_BITS` was added to test whether a bigger `seen[]` could buy back P = 1's
false positives: 2^28 bits does cut pass 1's output 2.73x. It is catastrophic anyway.
One rep each at P = 1, filter ms and the cooperative kernel's own ms:

| seen[] | size | filter ms | coop kernel ms | tail |
|---|---|---:|---:|---:|
| 2^24 | 2 MiB | 2641.65 | 810.07 | 1831.6 |
| 2^25 | 4 MiB | 1408.02 | 636.30 | 771.7 |
| 2^26 | 8 MiB | 570.62 | 543.43 | 27.2 |
| **2^27** | **16 MiB** | **492.89** | **478.89** | **14.0** |
| 2^28 | 32 MiB | 1524.87 | 1520.25 | 4.6 |

Repeated with 5 interleaved rounds, 2^28 is 3.02x slower than 2^27 at P = 1 (1460.67 against
487.17) and 3.11x slower at P = 2, 0 of 5 rounds won in each case.

The two ends fail for opposite reasons, and neither is the clear. Going up, the clear is worth
only about 40 ms of the 970 ms lost: 11 records x 32 MiB at the 1,340 GB/s that
`20261219_cooperative_filter/clear_bench.cu` measured for uint4 stores is 0.26 ms a batch over
282 batches. What breaks is residency - 32 MiB of table plus the ~25 MiB of keys the kernel
streams per record pass exceeds the 48 MiB L2, so the random `atomicOr` stops hitting cache.
Going down, the cooperative kernel itself stays fast (810 ms at 2 MiB) but the dup Bloom
saturates and floods the tail: 1,831 ms of CUB radix sort at 2 MiB against 14 ms at 16 MiB.

16 MiB is a clean minimum, and it is what the design already used by reusing the existing
`counts` buffer. The knob stays in the harness as a measurement, not as a tuning parameter.

## The cap swept: cost is linear in P, so P = 1 is the right end

The cap was the one number left undecided, so it was swept. It does not scale a slice
smoothly: `bloom_slice_bits` doubles P until a slice fits, so a record of R entries gives
slices of R, R/2, R/4 ... and the caps below land on each. Sweeping downward is all one window
can do, since P = 1 already puts a whole record in one slice. Filter-phase device ms, 5
interleaved rounds on C217 and 3 on C194, sweep direction reversed on alternate rounds, and
**every run of both sweeps gave its window's recorded hit hash** (`1accb1ca20e5`, `256c72465cbd`).

C217, records of 3,160,247 entries:

| cap | P | entries a slice | filter ms | coop kernel | tail | vs P = 1 |
|---|---:|---:|---:|---:|---:|---:|
| 4,000,000 | 1 | 3,160,247 | **507.26** | 492.93 | 14.33 | 1.000 |
| 3,000,000 | 2 | 1,580,123 | 637.51 | 631.51 | 6.00 | 1.257 |
| 1,500,000 | 4 | 790,061 | 1023.36 | 1019.01 | 4.35 | 2.017 |
| 700,000 | 8 | 395,030 | 1834.61 | 1830.27 | 4.34 | 3.617 |
| 350,000 | 16 | 197,515 | 3354.40 | 3349.40 | 5.00 | 6.613 |

C194, records of 680,825 entries:

| cap | P | entries a slice | filter ms | coop kernel | tail | vs P = 1 |
|---|---:|---:|---:|---:|---:|---:|
| 1,000,000 | 1 | 680,825 | **687.46** | 682.43 | 5.03 | 1.000 |
| 600,000 | 2 | 340,412 | 1050.76 | 1045.74 | 5.03 | 1.528 |
| 300,000 | 4 | 170,206 | 1812.91 | 1807.90 | 5.02 | 2.637 |
| 150,000 | 8 | 85,103 | 3465.22 | 3460.19 | 5.03 | 5.041 |

(Absolute ms are not comparable between the two, which are different windows with different
batch counts; only the ratios within a window are.)

**Both curves are monotone with no interior optimum: there is no slice size worth paying extra
P for.** Cost is close to linear in P - C194's 1.00, 1.53, 2.64, 5.04 is about P^0.87 - which is
what the kernel's shape predicts, since P multiplies the clear and both full passes over a
record's keys.

**The two sweeps separate cost from selectivity, which one window could not.** C194 at P = 1
has 680,825 entries a slice and costs 687 ms; C217 at P = 4 has 790,061, a slice 16% *larger*,
and costs 1023 ms. Nearly the same slice size, 1.49x the cost. So **cost is set by P, the
number of passes over the record, and slice size only sets selectivity.** The cap's job is
purely to bound fill; it should never be set below what fill requires, and on both record sizes
measured - 680,825 and 3,160,247 - that means P = 1.

This is what justifies the default, which was previously only "the value that was measured":
the cap should sit at the fill cliff. `20261219_cooperative_filter`'s survivor curve puts that
between 5,000,000 (10.4% surviving pass 1) and 10,000,000 (57.8%), and pass 1's measured
survival at a 3,160,247-entry slice is 2.86%. So 4,000,000 is below the cliff and above every
record size seen, and the cost curve shows nothing is lost by making it as large as the cliff
allows. What is still unmeasured is a record **larger** than 3,160,247, where the cap would
actually bind; no fixture here has one.

### A selectivity bug found by the sweep, and fixed

P = 16 came in at exactly twice the survivors the fill-squared model predicts - 14,720,764
against about 7.19M - while P = 1 through 8 matched it to 3%. The cause: `bloom_cell` takes
bits [60:34] of `h` and `bloom_slice` took the top `bits`, which reaches **bit 60 once bits is
4 or more**. Every entry in a slice then shared bit 60, so only half the cells were reachable
within a slice, doubling the collision rate; `bloom_slice_bits` allows up to 8 bits, which
would have cut the reachable table 32x. The comment claiming the two fields were disjoint was
simply wrong above P = 8.

It was never a correctness problem - both members of a pair share the whole of `h`, so they
agree on every field of it, and the hit hash was identical throughout - but it quietly cost
selectivity. `bloom_slice` now takes bits [33:26], below the cell's range, where 8 slice bits
fit disjointly. P = 16 then gives 7,540,429, matching the model, and P = 1 through 8 are
unchanged because they never overlapped. Verified by the synthetic (which forces P = 4) and by
`compare-bloom` on the full C217 1e6 window at P = 4: 1,455 batches, 50,563,952,000 entries,
12 collisions, hit hash `c9cc65fbc0fb`, identical to packed and to the P = 1 and P = 2 runs.

## Full-window verification

`compare-bloom`, which runs packed and the Bloom on every batch and throws unless the two
collision multisets are equal, on the 1e6 windows at two lanes:

| window | batches | entries | collisions | hit hash | P |
|---|---:|---:|---:|---|---|
| C194 a_d 60060, q 1e8 | 1,622 | ~56.3 G (lane 1: 28,154,837,050) | 134 | `57257bea23d6` | 1 |
| C217 a_d 332640, q 2^32 | 1,455 | 50,563,952,000 | 12 | `c9cc65fbc0fb` | 2 |
| C217, cap 4,000,000 | 1,455 | 50,563,952,000 | 12 | `c9cc65fbc0fb` | 1 |

The synthetic multiset passes with P = 4 forced and at both seen sizes. On the C217 pair,
`engine_ms` fell 8,582 -> 7,559 and wall 18.88 -> 16.81 s going to P = 1, which is an
independent and differently-biased check on the nsys result.

C194's records are 680,825 entries, so it was already at P = 1 and the cap change does nothing
for it; its pass 2 is nearly empty, so `surv_h` does nothing for it either. Both changes are
for jobs with large records.

## What to change, and what is still open

Raise the slice cap so C217-sized records run at P = 1, and keep `surv_h`. On this window that
is 618.47 -> 492.62 ms of filter, and 1.516x against the packed engine in production today.

Still open, and needed before the cap can be set as a rule rather than a number:

- **A record larger than 3,160,247, where the cap would actually bind.** The sweep above
  settles the cap for every record size there is a fixture for, but both are below it, so the
  cliff's position is still inherited from the standalone prototype rather than measured in
  the real kernel.
- **The tail is the next target on C217, but not on C194** - see the chunking section below,
  which reorders this list. At 16 MiB the sort is 14 ms of 493;
  the seen scan shows how fast it grows when survivors do. The in-kernel chained-hash emitter
  queued on 2026-12-19 would remove it, and pass 2's measured peak of 5,582 fits a 65,536-slot
  head table easily.
- Multi-record chunking and uint4 clears are now written but unrun; see below.

## Multi-record chunking: the clear budget, re-derived on device time

A review pushed back on the priority above, arguing that grouping records per clear still
matters for C194 and C172 even though P = 1 halved C217's clears. **It is right, and the claim
in this README that the tail was the next target was C217-centric.** The clear is a fixed
16 MiB per table fill, so its cost per entry goes as 1/record_size and it dominates when
records are small:

| window | records a batch | entries a record | filter ms | clears ms | share |
|---|---:|---:|---:|---:|---:|
| C217, P = 1 | 11 | 3,160,247 | 507.26 | 44.4 | **8.8%** |
| C194, P = 1 | 51 | 680,825 | 687.46 | 236.5 | **34.4%** |

at the 14.314 us a 16 MiB clear that `20261219_cooperative_filter/clear_bench.cu` measured.
The 30% quoted for C194 on 2026-12-20 was right by accident: it divided 82,722 clears over both
lanes by one lane's `engine_ms`, a factor of two out in each direction.

### The chunk size is not the slice cap, and has an interior optimum

The proposal was `R = floor(target / record_size)` with a target near C217's verified
3,160,247. **That would be wrong, and the sweep above is what shows why.** The cap and the
chunk are different quantities:

- The **cap** is an upper bound a record has no choice about. Once a record exceeds it P must
  rise, and cost is linear in P with no interior optimum, so the cap belongs as high as fill
  allows.
- The **chunk** is a choice to raise fill in order to clear less often. The clear saved goes as
  (1 - 1/R); false positives go as the dup Bloom's fill squared, hence as R squared. So it has
  an interior optimum, and filling to the cap overshoots it.

Modelling pass 1's survivors as D + (N - D)*fill^2 per fill - the model that matched the
measured counts to 3% at P = 1 through 8 - and pricing an extra survivor at the 618 ps fitted
from C217's P = 2, 4 and 8 filter times:

| R | C194 chunk | pass 1 | clear saved | survivor cost | net | net % of filter |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.68M | 29.0M | 0.0 | 0.0 | 0.0 | 0.0% |
| 2 | 1.36M | 64.6M | 118.3 | 22.0 | **+96.3** | +14.0% |
| 3 | 2.04M | 122.6M | 157.7 | 57.8 | **+99.9** | +14.5% |
| 4 | 2.72M | 225.6M | 177.4 | 121.5 | +55.9 | +8.1% |
| 5 | 3.40M | 398.7M | 189.2 | 228.5 | **-39.3** | -5.7% |
| 8 | 5.45M | 1532.4M | 207.0 | 929.1 | -722.1 | -105.0% |

**The best R is 2 to 3, and R = 5 - what a 3.16M target picks on C194 - is a net loss.** On
C217 the best R is 1: its record already nearly fills the table, so R = 2 is modelled at -208%.
The conclusion survives a 16x range of the one fitted parameter; only the exact optimum moves:

| survivor cost | best R on C194 | net |
|---|---:|---:|
| 150 ps | 4 | +147.9 ms (21.5%) |
| 300 ps | 3 | +129.6 ms (18.9%) |
| 618 ps (fitted) | 3 | +99.9 ms (14.5%) |
| 1200 ps | 2 | +75.5 ms (11.0%) |
| 2400 ps | 2 | +32.8 ms (4.8%) |

The 618 ps fit is the soft part: three points, and its cross-check at P = 1 predicted 74.5 ms
where 130.25 was measured, so treat the table as a shape, not a forecast. The shape is what
matters - an interior optimum near R = 2 to 4 - and it follows from fill squared whatever the
constant is.

### Measured, 2026-12-22

`kBloomChunkEntries = 2,100,000` is deliberately separate from
`kBloomMaxSliceEntries = 4,000,000`, and `REPLAY_BLOOM_CHUNK_RECORDS` overrides it.
What the defaults select:

| window | records | entries a record | P | chunk | entries a fill |
|---|---:|---:|---:|---:|---:|
| C217 | 11 | 3,160,247 | 1 | **1** | 3,160,247 |
| C194 | 51 | 680,825 | 1 | **3** | 2,042,475 |
| C172 | 117 | 296,843 | 1 | **7** | 2,077,901 |

so C217 is unchanged, as it must be, and the other two land on their measured optimum.
C172's geometry was an estimate until now and was wrong: 117 records of 296,843 entries,
not ~160 of ~200,000.
Chunking and slicing are exclusive by construction: the host passes `chunk = 1` whenever
`slice_bits` is non-zero, and with `chunk_records = 1` the kernel does the same work in the
same order as before, so the default path on C217 is untouched.

**Why grouping records is safe.** The hash is `replay_hash(key, record)`, so two entries with
the same key in *different* records hash differently and land in different cells: they cannot
be mistaken for a pair, only alias, which adds a false positive and never loses one. A true
pair shares key and record, hence the hash, hence the chunk and the cells. `replay_candidate_groups`
groups on that same record-inclusive hash, so a cross-record alias is never even compared.

**The synthetic now covers it.** It forces the cap to 8 to get P = 4, which also forces
`chunk = 1`, so nothing exercised chunking; a second arm now runs it with all three records in
one fill. That case is already adversarial by construction - the synthetic asserts
`replay_full_cell(keys[0], 0) == replay_full_cell(keys[12], 1)`, a cross-record alias that was
previously separated by the clear between records and is now live in the same table - so the
arm checks exactly the property the paragraph above claims. Note the synthetic's
`bloom_survivors` counters now sum two bloom runs.

Clears are also vectorised: `bloom_clear` stores `uint4`, worth 1.14x on the clear
(1340 against 1172 GB/s), so about 4.3% of C194's filter and 1.1% of C217's. Both tables are a
whole number of `uint4`s at 256-byte-aligned `cudaMalloc` pointers, so the scalar tail in that
helper only guards a future size that is not.

`replay_bloom_select` is REG:36 STACK:0 LOCAL:0 after all of it, inside the 42 registers six
blocks an SM needs, so the cooperative grid stays 288. Host suite 11 of 11.

### The sweeps: an interior optimum, where the model put it

Filter-phase device ms, one lane, 4 interleaved rounds each with the sweep direction reversed
on alternate rounds. **Every run of both sweeps gave its window's hit hash** (`256c72465cbd`,
`438ea4891630`).

| R | C194 fill | pass 1 | filter ms | range | vs R = 1 |
|---:|---:|---:|---:|---|---:|
| 1 | 680,825 | 29.7M | 670.89 | 669.16-676.09 | 1.000 |
| 2 | 1,361,650 | 64.9M | 574.68 | 567.25-598.54 | 1.167 |
| **3** | **2,042,475** | 123.6M | **546.76** | 545.23-554.37 | **1.227** |
| 4 | 2,723,300 | 220.2M | 567.24 | 563.44-576.35 | 1.183 |
| 5 | 3,404,125 | 390.8M | 614.40 | 604.82-630.73 | 1.092 |

| R | C172 fill | pass 1 | filter ms | range | vs R = 1 |
|---:|---:|---:|---:|---|---:|
| 1 | 296,843 | 15.7M | 1136.81 | 1128.86-1141.46 | 1.000 |
| 4 | 1,187,372 | 64.9M | 724.47 | 721.48-737.21 | 1.569 |
| **7** | **2,077,901** | 148.0M | **683.84** | 681.54-708.18 | **1.662** |
| 10 | 2,968,430 | 317.6M | 698.55 | 695.09-713.66 | 1.627 |
| 14 | 4,155,802 | 784.8M | 772.81 | 771.76-773.88 | 1.471 |

**There is an interior optimum, as predicted, and it is worth 1.227x on C194 and 1.662x on
C172.** C172 gains most because its clears were **50.4%** of its filter time at R = 1 (391
batches x 117 records x 12.521 us = 572.8 ms of 1136.81), against C194's **30.8%** and C217's
8.8%. (Corrected in review on 2026-12-22: these two were first published as 57.6% and 35.3%,
computed with the 14.314 us of the 32-bit clear against traces that were already using the
`uint4` path at 12.521 us. C217's 8.8% is from a trace taken before `uint4` landed and is
right as it stands.)

**The survivor model holds to 2.5% at a second record size.** Predicted against measured pass-1
survivors on C194: 29.0M/29.71M, 64.6M/64.88M, 122.6M/123.59M, 225.6M/220.17M, 398.7M/390.80M.

**Its one fitted constant was too high, and is not really a constant.** Back-solving the
marginal cost of a pass-1 survivor from the measured times, with the `uint4` clear the traces
actually used, gives **147 to 351 ps** depending on which R and which window it is solved from
(C194: 206, 147, 271, 302 ps at R = 2, 3, 4, 5; C172: 351, 287, 256, 218 ps at R = 4, 7, 10,
14), against the 618 ps fitted from C217's P sweep. So the model over-penalised large R - it
called R = 5 a 5.7% loss on C194 where it is really a 9.2% gain - and the drift of the
back-solved value with R says the cost of a survivor is not linear, as the model assumes.
The shape was right; the constant was not, which is what the sensitivity table was for.

**The optimum is a property of entries a fill, not of record size.** Total cost per entry is
`clear/N + c2*survivors(N)/N`, which depends only on N, so one number should serve every
window. Over the back-solved range that minimum lies between **1,930,000 and 2,460,000**
(2,460,000 at 147 ps, 2,150,000 at 250 ps, 1,930,000 at 370 ps), and the two measured optima,
**2,042,475 on C194 and 2,077,901 on C172**, fall inside it. That is weaker than it first
looked: an earlier version of this section used a single fitted 370 ps and the pre-`uint4`
clear and reported the analytic optimum as 2,000,000, "agreeing" with measurement to three
digits. It does not; the band is wide and the agreement is that the measurements land in it.

**So the default rests on the measurements, not on the model.** Two windows whose record sizes
differ by 2.3x put their optima within 2% of each other, at 2.04M and 2.08M entries a fill, and
C172 was never used to fit anything. Hence `kBloomChunkEntries = 2,100,000`, which selects
both. A target of 2,000,000 just misses C194's R = 3 and picks R = 2, for 5% more filter time.

`uint4` clears are in these numbers. Suggestively, C194 at R = 1 reads 670.89 ms today against
687.46 ms for the same configuration yesterday, 2.4% where 4.3% was predicted - but those are
a day apart and not interleaved, so it is an observation, not an A/B.

### ncu: the kernel is latency-bound, so leave the hash alone

One `--set basic` dump of `replay_bloom_select` on C217 at P = 1, to decide whether a cheaper
hash was worth trying:

| metric | value |
|---|---:|
| Memory throughput | 53.77% |
| DRAM throughput | 28.27% |
| L2 cache throughput | 53.77% |
| L1/TEX cache throughput | 46.42% |
| **Compute (SM) throughput** | **23.33%** |
| Registers per thread | 36 |
| Block limit, registers / warps | 6 / 6 |

**Neither answer the review offered is the right one.** It is not at the memory floor - 53.77%
of L2 and 28.27% of DRAM - so "ship it" is premature; but it is not ALU-bound either, at 23.33%
compute, so replacing four 64-bit multiplies with one attacks the smallest term in the kernel.
ncu's own rule fires on exactly this: below 60% of peak on both axes "typically indicate latency
issues". The kernel is latency-bound.

Nor is there occupancy left to buy: the block limit is 6 from registers *and* 6 from warps, so
288 blocks of 256 threads is 48 warps an SM, the hardware ceiling, at one wave. (36 registers
also confirms the 42-register threshold these notes have been tracking: above it the register
limit drops to 5 blocks and occupancy falls.) The lever for a latency-bound kernel already at
full occupancy is more independent loads in flight per thread - unrolling the grid-stride loop
so each thread has several loads outstanding - not a cheaper hash and not more warps.

### Verification

`compare-bloom` runs packed and the Bloom on every batch and throws unless the collision
multisets are equal. With chunking live, at two lanes:

| window | chunk | batches | entries | collisions | hit hash |
|---|---:|---:|---:|---:|---|
| C194 | 2 | 1,622 | 56,314,439,875 | 134 | `57257bea23d6` |
| C194 | 3 (the default) | 1,622 | 56,314,439,875 | 134 | `57257bea23d6` |
| C217 | 1 | 1,455 | 50,563,952,000 | 12 | `c9cc65fbc0fb` |
| C172 | 7 | 391 | 13,571,661,960 | 95 | `438ea4891630` |

C217's pass-1 peak is unchanged at 1,008,176 against 1,008,624 before chunking, confirming its
path is untouched. The synthetic passes both bloom arms, and `bloom_survivors` is now the sum
of the two runs. Host suite 11 of 11.

One thing not to carry into production: `pass1_survivors` is read with a **blocking** 4-byte
`cudaMemcpy` per batch. It is instrumentation, it costs a host round-trip, and a port should
fold it into the existing copy or drop it.

## The wall clock, which is the number that decides it

Everything above is filter-phase device time. The filter is one phase of the engine, the engine
is one part of a run, and at two lanes one lane's transform overlaps the other's filter, so
none of it answers "how much faster is stage 1". Six interleaved rounds at two lanes with the
arm order rotating, box quiet at load 2.2-3.2, `packed` being the engine in production today:

| window | packed | count-full | bloom | **bloom vs packed** | rounds won |
|---|---:|---:|---:|---:|---:|
| C172, a_d 2520, q 150M-152M | 8.177 s | 14.176 s | **6.546 s** | **1.242x** | 6 of 6 |
| C194, a_d 60060, q 1e8-1.02e8 | 7.089 s | 8.338 s | **5.549 s** | **1.268x** | 6 of 6 |
| C217, a_d 332640, q 2^32 +1e6 | 13.319 s | 14.201 s | **12.275 s** | **1.086x** | 6 of 6 |

Per-round ratios, every one above 1:

- C172: 1.241, 1.243, 1.229, 1.218, 1.250, 1.281
- C194: 1.272, 1.260, 1.252, 1.320, 1.280, 1.264
- C217: 1.071, 1.087, 1.089, 1.085, 1.096, 1.071

Ranges do not overlap in any window (C172 8.073-8.305 against 6.485-6.722; C194 6.961-7.255
against 5.469-5.797; C217 13.151-13.591 against 12.234-12.504), and **every arm of every round
produced the same hit hash and poly count** - `e3ce7c78c5b8`/478, `57257bea23d6`/134,
`c9cc65fbc0fb`/12 - so these are throughput comparisons between engines that agree.

`count-full` is the method control, and it reproduces the loss recorded for it in December:
0.848x on C194 and 0.934x on C217 against the 0.80x and 0.87x then. The measurement still
measures what it did.

### Why the wall gain is so much smaller than the filter gain

On C217, where all three are measured, the chain is **filter 1.516x -> all kernels 1.211x ->
wall 1.086x**. Solving the last step for the filter's share of wall puts it at about 23%: the
transform, the emit, the sort and the host's own time are the other 77%, and none of them
changed. A filter twice as fast would still only be a 1.13x wall on C217.

C172 and C194 gain roughly three times as much because record chunking reaches them and not
C217: their clears were 50.4% and 30.8% of filter time, against C217's 8.8%, and C217 is
already at chunk = 1 by the rule. **The smaller the number, the smaller its records, and the
more of this work pays.** That is the opposite of where the earlier P = 1 and `surv_h` wins
landed, which is why both were needed.

Stage 1 is about 50 to 1 to 1 against sopt and ropt in a full run, so a stage-1 wall gain is
close to the end-to-end gain.

## Rerunning

```sh
sh measurements/20261208_stage1_collision_replay/build.sh build/collision-replay
ARMS=all ROUNDS=2 START=1 sh measurements/20261221_bloom_pass2/nsys_ab.sh   # repeat with START=3,5,7
python3 -I measurements/20261221_bloom_pass2/nsys_sum.py build/nsys_pass2
DIR=build/nsys_seen ARMS=seen ROUNDS=2 START=1 sh measurements/20261221_bloom_pass2/nsys_ab.sh
ROUNDS=5 WIN=c217 sh measurements/20261221_bloom_pass2/cap_sweep.sh
DIR=build/nsys_cap194 ROUNDS=3 WIN=c194 sh measurements/20261221_bloom_pass2/cap_sweep.sh
ROUNDS=4 WIN=c194 sh measurements/20261221_bloom_pass2/chunk_sweep.sh
DIR=build/nsys_chunk172 RS="1 4 7 10 14" ROUNDS=4 WIN=c172 \
    sh measurements/20261221_bloom_pass2/chunk_sweep.sh
python3 -I measurements/20261221_bloom_pass2/chunk_sum.py build/nsys_chunk    51 324
python3 -I measurements/20261221_bloom_pass2/chunk_sum.py build/nsys_chunk172 117 391
ROUNDS=1 START=1 sh measurements/20261221_bloom_pass2/wall_ab.sh      # then APPEND=1 START=2...
```

The desktop held 3,090 MiB of VRAM on 2026-12-22, over `gpu_idle.sh`'s 3,072 MiB default, with
the GPU at 0% and nothing computing (dwm 1.73 GB, VS Code 808 MB, Firefox 598 MB). These runs
were gated with `GPU_MEM_MAX=3400`, which raises only that limit and leaves the utilization and
linear-algebra checks doing their job; `FORCE_GPU=1` would have disabled all three.

`pass2_ab.sh` is the `engine_ms`/wall version, kept only because it is the evidence that those
metrics cannot answer this; do not read results off it. The traces themselves
(`build/nsys_pass2` 199M, `build/nsys_seen` 85M, `build/nsys_scan` 25M) are deleted after
write-up, and `build/collision-replay` with them; all three regenerate from the commands above
in about 25 minutes.

Knobs added to the harness by this measurement, all defaulting to current behaviour:
`REPLAY_BLOOM_GATHER` (pass 2's hash source), `REPLAY_BLOOM_SEEN_BITS` (the `seen[]` size),
`REPLAY_BLOOM_CHUNK_RECORDS` (records a table fill), and the `bloom_pass1_survivors` /
`bloom_pass1_peak` report fields. Four changes are not knobs and alter behaviour:
`kBloomMaxSliceEntries` 3,000,000 -> 4,000,000; `bloom_slice` moved off the cell's bits;
multi-record chunking at `kBloomChunkEntries = 2,100,000`; and `uint4` clears.

`cap_sweep.sh` is summarised by `cap_sum.py`, not `nsys_sum.py`, which keys arms by name;
it needs the record size to turn a cap into a P. The traces (`build/nsys_cap` 113M,
`build/nsys_cap194` 51M) are deleted after write-up and regenerate in about 15 minutes.

```sh
python3 -I measurements/20261221_bloom_pass2/cap_sum.py build/nsys_cap    3160247
python3 -I measurements/20261221_bloom_pass2/cap_sum.py build/nsys_cap194  680825
```

## Review, 2026-12-22

Numbers corrected above, in place: C194's and C172's clear shares (35.3% and 57.6% were
computed with the 32-bit clear constant against `uint4` traces, and are 30.8% and 50.4%);
count-full's filter time, understated because its `cudaMemsetAsync` clears are MEMSETs and the
summariser counted kernels only, so the Bloom beats it by 1.257x not 1.134x; and the chunking
model's fitted constant, which is 147 to 351 ps rather than one value of 370, widening the
analytic optimum to a 1.93-2.46M band that the measurements fall inside rather than agreeing
with to three digits. **The packed comparison and the wall clock are untouched by all of it** -
packed's only filter memset is a few hundred KB a batch, and wall time cannot miss anything -
so 1.516x of filter, 1.211x of all kernels, and 1.242x / 1.268x / 1.086x of wall stand.

Fixed in the harness: the P = 2 arms of `pass2_ab.sh` and `nsys_ab.sh` encoded P by leaving the
cap empty, which silently became P = 1 the day the default rose to 4,000,000, so they now name
`cap=3000000`; `replay_bloom_cap()` gave the environment precedence over the in-process knob,
against its own comment, so an exported `REPLAY_BLOOM_SLICE_ENTRIES` turned the synthetic's
slicing arm into a duplicate of the chunking arm while still printing success; the synthetic
now pins `counting_bloom`'s survivor counts and asserts each arm's configuration, since
`require_same` cannot catch a filter that stops filtering (`replay_emit` re-checks the exact
key, so a superset yields the same hits); `replay_bloom_blocks()` published the full grid
before applying the `REPLAY_BLOOM_BLOCKS` clamp, which two lanes could race; `pass1_count_dev`
was never reset, so turning pass 2 off would have made two reported fields swap meaning;
`REPLAY_BLOOM_NOCLEAR` did not cover pass 2's clears, and its comment claimed it corrupts the
output, which it does not - stale marks only add survivors and `replay_emit` rejects them, and
that is exactly why no `compare-bloom` run would flag a measurement taken with it set.
`generate.py` injected `<cooperative_groups.h>` inside `ps::s1`'s anonymous namespace, which
compiles only because cub had already satisfied its dependencies at global scope; the system
headers now go in above the namespace. `classify.cpp` called `mpz_export` into a 4-word buffer
and only then checked the word count, a stack overflow for any Y1 above 256 bits.
`grid_ab.sh` had a one-session PID baked into `GPU_FREE_IGNORE_PIDS`, which CLAUDE.md allows
only for a process the user has vouched for and which would exempt whatever later inherits
that number.

Re-verified after all of it: synthetic exact match with the new assertions, `make test` 11 of
11, and `compare-bloom` on all three windows unchanged - C194 134 collisions `57257bea23d6`,
C217 12 `c9cc65fbc0fb`, C172 95 `438ea4891630`.

### One finding not taken

The review called the full-width cooperative grid a production-port blocker and asked for a
144-block arm in the wall A/B, on the grounds that 288 blocks is the whole GPU so two lanes
cannot overlap, citing `20261219_stage1_record_step`'s microbenchmark where two half grids ran
8.11 ms against one full grid's 8.35 ms.

That arm exists and was run. `20261219_cooperative_filter`'s grid A/B put `REPLAY_BLOOM_BLOCKS=144`
against the full grid on the real workload over six rounds, and **the half grid lost every
round, median 0.738** (0.739, 0.840, 0.667, 0.698, 0.757, 0.738). Halving the grid halves the
warps available to hide latency over 9.78 G entries, which costs more than the lanes' failure
to overlap saves - and the ncu dump above says the kernel is latency-bound at full occupancy,
which is the mechanism. The microbenchmark the review cites is a synthetic loop, and the real
measurement contradicts it. The full grid is right, and the note now sits in
`replay_bloom_blocks()` beside the knob.

### Re-measured on the back of the review

The L1 residency probe really was on the wrong cache path - `const *__restrict__` makes nvcc
emit `LDG.E.CONSTANT`, which the filter may not use, while its own comment said otherwise.
Dropping `__restrict__` gives plain `LDG.E` and the ratio does not move: 6.69x and 6.79x
against the 6.71x first published. See `../20261219_l1_bloom_probe/README.md`.

## Port prerequisite, 2026-12-22: the filter needs its own translation unit

The cooperative filter needs `cg::this_grid().sync()`, which needs `-rdc=true`. The harness
compiles its whole generated copy of `stage1_gpu.cu` that way, so the obvious port is to add
the flag to the production file. **Measured, that is the wrong move**: compile
`src/stage1/stage1_gpu.cu` both ways with `-Xptxas -v` and compare the 31 project kernels
(cub's excluded; both builds succeed, so this is a cost question, not a feasibility one).

| | no-rdc | -rdc=true |
|---|---:|---:|
| total registers over 31 kernels | 1746 | 1873 (**1.073x**) |
| kernels at 48 warps/SM | 7 | 6 |
| at 40 | 6 | 6 |
| at 32 | 9 | 5 |
| at 24 | 9 | 13 |
| at 16 | 0 | **1** |

**Seven of the 31 drop an occupancy class**, one from 24 warps to 16 (80 to 103 registers).
That lands squarely on the work of 2026-12-19, which moved the hot transform instances to
40-56 registers specifically to sit *above* HEAD's occupancy class; `-rdc` would give part of
that back. Registers per kernel are what that tuning bought, and nothing about the filter
requires the transform to pay for it.

So the port splits the filter into its own `.cu`, built with `-rdc=true` and device-linked,
leaving the transform's translation unit as it is. Nothing blocks that: the filter kernel is
self-contained, and `stage1_gpu.cu` has **no `matched_log` user** (`ropt_gpu.cu` and
`sopt_gpu.cu` are the only two), so the per-file log-variant rule that CLAUDE.md attaches to
`-rdc`-free compilation does not apply here.

**One consequence for the numbers.** The 1.516x of filter device time and the 1.242x / 1.268x /
1.086x of wall are packed-against-bloom *within the same rdc build*, so they are clean as
ratios and the comparison is unaffected. But production wall after the port, measured against
today's HEAD, is a different quantity: under one shared rdc translation unit it would be the
filter's gain minus whatever rdc costs the transform, which is now the larger share of stage-1
wall. Splitting the translation unit avoids paying that at all, and is the reason to do it
before the A/B against HEAD rather than after.

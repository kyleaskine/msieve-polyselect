# Does slicing a coefficient's special-q range preserve its hit set?

2027-01-01. One RTX 5070, CUDA 13.5, WSL2. Every run gated with `sh tests/gpu_free.sh` in the
same command (it refused twice at 37-60% utilization and was retried, which is the behaviour
`tests/gpu_idle.sh` documents). About 5 minutes of GPU in total.

Done before designing M8's Piece 1 (deterministic sub-coefficient `(a_d, q_slice)` units),
because the whole design rests on the answer.

**Headline: no, not as the search runs today -- and yes, exactly, if `aprog` is pinned, which
costs about 0.004 hits a coefficient at C217.**
Splitting one coefficient's q range in two loses **one collision in 12,739** under the
automatic offset-plane expansion that production uses. With `--aprog 1` the split is
**byte-identical**: 6,586 + 6,152 = 12,738 and the same sha256 over the sorted records.
**No production run pins `aprog`** (it is absent from `polyselect-defaults.json`), so slicing
would silently change results on every one of them.

## What was run

The C157 golden window, `fixtures/stage1/c157_420.json`, a_d 420, `--policy canonical-v1`.
Its q range is 1 - 135,631,423 (the size formula's bound), split at the midpoint into
[1, 67,815,711] and [67,815,712, 135,631,423]. Slice A owns q = 1, which matters: the trivial
special-q is injected only when the window's low end is 1 (`search.cpp:532`).

| | aprog auto (production) | `--aprog 1` |
|---|---|---|
| full window | **12,739** (and matches the golden) | 12,738 |
| slice A [1, 67815711] | 6,586 | 6,586 |
| slice B [67815712, ...] | 6,152 | 6,152 |
| A + B | **12,738** -- one short | **12,738** -- exact |
| sorted sha256 equal? | **no**, symmetric difference 1 | **yes**, `9048a888...` both |

## The mechanism, confirmed

The missing record is not at the boundary. Its `Y1 = 11178856512114166619` factors as
`101 * 199999 * 730421 * 757661`, and the two factors inside the progression window
[712,666, 1,710,400] are 730,421 and 757,661, leaving **q = 20,199,899 -- deep inside slice
A's range**, which slice A searched and still missed.

The coefficient log lines say why:

    full     12456 batches, 4434016 q roots    planes max 9 (1 multi)
    slice A   6395 batches, 2276396 q roots    planes max 1 (0 multi)
    slice B   6061 batches, 2157620 q roots    planes max 1 (0 multi)

With `aprog = 0` the search derives `num_aprog_vals` per batch from how much of the card a
batch fills, so a small tail batch makes each progression contribute several offset planes
(`search.h`, "Automatic offset-plane expansion on small/tail batches"). The full window's tail
expanded to **9 planes** and found a collision in one of the extra planes; neither slice's own
tail expanded at all. So the hit set is a function of the q partition, through the tail batch.

This is a *coverage* difference, not a reordering: the unsliced run searches strictly more
offsets. Pinning `aprog` removes the expansion, and then each slice searches exactly the
offsets the full window would have, which is why the split becomes exact.

## What it means for Piece 1

1. **Sliced runs must pin `aprog`.** It is absent from `polyselect-defaults.json`, so every
   production run today is on the automatic path -- including `as4788_local` (C217,
   `aprog: 0`), which is precisely the job slicing exists for. `c172_center` is the only run
   in `runs/` that pins it (`aprog: 1`), and it did so as an experiment.
2. **Slicing is a search-parameter change, not a refactor**, whenever `aprog` is auto. Under
   the project's ground rules that is allowed -- deterministic and measured -- but it cannot
   be described as preserving results, and `gate-stage1`'s goldens would not match a sliced
   run unless `aprog` is pinned.
3. **The quality effect of pinning is settled from the code and the logs, and it shrinks with
   N.** This section first called it "the open question" and guessed that tail batches are a
   larger share of a 19-37 h C217 coefficient. **That is backwards**, as Gemini pointed out;
   checking it needs no GPU. `search.cpp:576` expands only when
   `batch_size < max_batch_size / 3`, and the fill loop above it tops every batch up to
   `max_batch_size`, so **at most the single final tail batch of a `search_coefficient` call
   can expand**. And `max_batch_size` *falls* as N grows, because the key-bits budget tightens
   with p_max, so the batch count explodes and the tail becomes a vanishing fraction:

   | | roots a batch | tail expands only if <= | expected hits lost a coefficient |
   |---|---|---|---|
   | C157 (measured) | ~356 | 118 roots | **1 of 12,739** |
   | C164 | 202-260 | 67-87 roots | 0.19-0.23 of 26k-62k |
   | C172 | 120-169 | 40-56 roots | 0.08-0.12 of 15k-108k |
   | C217 | **10-11** | **3.3 roots** | **0.0038 of 284,303** |

   (Expected loss is the tail's maximum expandable share of q roots times the coefficient's
   hits; the extra planes search up to `kMaxAutoAprogVals` = 5 times that, so multiply by at
   most 4 for the coverage actually given up. At C217 that is still under 0.02 hits.) So
   pinning `aprog` is free at the sizes slicing is for -- about one hit per 260 coefficients
   at C217 -- and it is only at small N, where slicing is unnecessary anyway, that the cost is
   even one hit. The measured C157 figure is the worst case in this table, not the typical
   one.

## Per-slice setup cost, for sizing the slices

A slice implemented as a narrowed `[qmin, qmax]` re-runs the per-coefficient preparation: the
`AprogFactory` reset, the `PGroup` build, and `begin_coefficient`'s host-to-device copies and
`montmul64_r` loop. Measured by running one coefficient with `--qmin 1 --qmax 2`, which does
no real search, so the wall time is the preparation:

| | p window | setup |
|---|---|---|
| C157, a_d 420 | 712,666 - 1,710,400 | **0.46 s** |
| C172, a_d 2520 (m48_s6.0) | 2,531,360 - 6,075,264 | **0.86 s** |
| C217, a_d 332640 | 38,235,760 - 91,765,824 | **6.24 s** |

At C217 that is ~6.2 s a slice. Against a coefficient of 19-37 h: **0.5% overhead at 20-minute
slices, 2-4% at 5-minute slices.** So reusing the progressions across slices of one a_d is an
optimization that buys finer slices, not a prerequisite -- 20-minute slices can be had without
it, and they already cut the C217's stopping granularity from 19 h to 20 min.

## What this does not answer

- **One composite, one coefficient, one split point.** The plane-expansion effect depends on
  how a window's tail falls, so the size of the discrepancy will differ elsewhere; only its
  direction (the unsliced run covers more) follows from the mechanism.
- **Nothing here is test sieved**, and losing one hit in 12,739 is far below the noise of the
  extreme order statistic that actually matters.
- The setup figures include CUDA context creation, which they cannot separate from the
  preparation proper. They are therefore an upper bound on the per-slice cost.

## Reproducing

    N=$(python3 -I -c "import json;print(json.load(open('fixtures/stage1/c157_420.json'))['n'])")
    sh tests/gpu_free.sh && build/polyselect stage1 --run-dir build/sl_full --n "$N" \
      --min-coeff 420 --max-coeff 420 --coeff-mult 420 --policy canonical-v1
    # then the same with --qmin 1 --qmax 67815711, and --qmin 67815712 --qmax 135631423,
    # each with and without --aprog 1, comparing the sorted records of hits.ms

Run directories deleted after write-up (39 MB); the commands above rebuild them in ~5 min of
GPU. Disk after: `build` 286M, `runs` 26G.

## Follow-up: what Piece 1 as built actually does (2027-01-01, same day)

Step 1 is implemented. Two things the experiment above did not settle came out of building it,
both checked rather than reasoned about.

**Slicing permutes `hits.ms` within a coefficient.** The set is identical -- a 6-coefficient
CPU-reference run (the C157's first 125 digits, a_d 60..400, q to 5000, `--aprog 1`) found the
same 150 polynomials whole and in 4 slices, byte-identical once sorted -- but the raw file's
order differs from record 2 of the first coefficient onward. That is expected: within a window
the search emits in batch order, which groups roots by p before q, so a different partition
puts a given q in a different batch. It is now a test (`tests/crash_stage1.sh`).

It has one consequence worth naming. `legacy-v1`'s e0 ranking is sqlite's `ORDER BY expe, id`,
where `id` is the input position (`src/driver/import_cmd.cpp:226`), so two polynomials with
identical `exp_E` rank in input order -- and slicing changes that order. `canonical-v1` breaks
the same tie by the raw polynomial's text and cannot be affected. `polyselect run`, the
production path and the definition of done, is `canonical-v1`, so nothing on it is exposed;
a `legacy-v1` import of a sliced search could rank an `exp_E` tie the other way. This is
precisely the input-order dependence `canonical-v1` was introduced to remove, so it is a
reason to keep sliced runs on `canonical-v1`, not a defect.

**The guard refuses rather than pins.** `--q-slices` above 1 without an explicit `--aprog`
is an error before any settings are written. Pinning silently would have been defensible given
the cost measured above (0.004 hits a coefficient at C217), but the cost is only that small at
the top of the range -- at C157 it is 1 hit in 12,739 -- and quietly changing which offset
planes a search covers is a quality change the user did not ask for. Refusing puts `aprog: 1`
in the run's own `settings.json`, where it is visible later.

**Where the parity is checked now.** The CPU half is in `tests/crash_stage1.sh` (the 4-slice
comparison above, plus the guard, the out-of-range values and the narrow-window empty slices).
The GPU half is `make gate-stage1 STEPS=slices`: the golden's C157 window whole against 8
slices, both with `--aprog 1`. Neither compares against the golden's own md5, because the
golden was made with automatic planes and finds the extra record -- the one this measurement
identified at q = 20,199,899.

## Review pass (2027-01-01, same day)

An `xhigh` code review of Pieces 1 and 2 found fourteen things; two mattered.

**A missed coefficient stopped being counted.** `coefficient_ranges` returns `q_lo > q_hi`
for a coefficient whose special-q range the q window misses entirely, and the unsliced path
reports that through `search_coefficient`'s `res.skipped`, naming it once and counting it in
the closing "N units skipped". With slicing, `q_slice` returns empty for *every* slice of
such a coefficient, so the empty-slice branch fired first and the search was never called:
no count, and S copies of "no special-q in this slice" -- 128 of them a coefficient at the
C220 tier -- which names a narrow window rather than a missed one. The branch now tests
`r.q_lo > r.q_hi` and splits the two: it counts every unit, so the closing line stays in
units, and says why once a coefficient. Reproduced and fixed with `--qmin 3e8 --qmax
300050000` over a_d 60..400, where a_d 60's formula stops at 268,565,014: **1 unit skipped
unsliced, 4 sliced, one explanatory line in both**, now a test in `tests/crash_stage1.sh`.

**A test had been made vacuous.** The quarter-window check compares
`$quarter/stage1/hits.ms` against `$run/stage1/hits.ms` and fails if they match. The slice
tests left `$run` holding a `--num-polys 8` truncated run, so the two could never be equal
and the assertion could no longer fire -- a regression making `--offset-alpha 0.25` search
the centre window would have passed. It now compares against a copy of the full run's
hits.ms kept as `$work/plain_raw.ms`. The slicing parity check in the same file was also
comparing `sort`ed *lines*; it now uses the record-level canonicalisation `gate_stage1.sh`
uses, so a bug shuffling lines between records of one coefficient cannot pass.

The rest were nits, all fixed: slice numbers were 1-based in the log and 0-based in
`summary.json` and `report_status` (now 1-based everywhere a reader sees one, so
`stopped_at_slice: 3` greps as `[3/8]`); `--aprog 0` was rejected, leaving no way back to
automatic planes once a tier pins them (0 is what an unpinned run records, and is now
accepted); `--show-settings` hid slicing when `num_polys` was 0 and printed a quarter-offset
run as a plain `aprog 1`; the checkpoint, resume and interrupt log lines carried no slice
tag; `tools/bench_box.sh`'s parser was anchored on `^coeff [0-9]*: ` and would have silently
matched nothing on a sliced run, reporting zeros rather than failing; and `check_q_slice`'s
comment described the wrong half of the narrow-window partition (the floor division gives
the **trailing** slice of each pair the q, not the leading one -- now asserted per index
rather than counted).

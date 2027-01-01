# Is the scored q band too wide, and does the winner depend on its top?

2026-12-30. CPU only, read-only over `runs/`. Nothing was sieved and no GPU was used.

## Why

`lattice_band` (`src/score/scorer.cpp:155`) is a trapezoid of ∫rel(q)/log q over the whole
`--qband`: the relations you would get from sieving the entire band. It therefore credits a
polynomial for yield anywhere in the band, at any q.

A special-q lattice realizes a skew of at most about (2^logI / J)·q, so a polynomial whose
skew is far above (I/J)·qmin cannot be sieved well at the bottom of the band — it earns its
score at the top. `measurements/20261123_c217_ad/lowq.txt` measures that cliff directly: at
C214 the yield ratio y(qmin)/y(qmax) is 1.53–1.61 for ordinary skews but falls to 1.12 for
the highest bin, and a test sieve found a skew-1.33e9 polynomial 15–20% worse at q=80M.

So the question was whether the band's *top* is doing work the real job never collects —
i.e. whether the band should be narrowed, or `lattice_band` reweighted, or a skew ceiling
imposed. Candidate fix (1) was: narrow the band and re-pick.

## Method

`qband.py`, three modes, over every run directory with a `scores/final.tsv`, a `--lattice`
and a `--qband` (54 runs, C116–C217).

- **`width`** — the relations the band supplies, `(special-q in band) × (median mean rel/q)`,
  against the job's ideal count `π(2^lpbr) + π(2^lpba)`. A job needs raw relations above its
  ideal count by the duplicate factor, roughly 1.3–2×, so a ratio near 1.0–1.7 means the band
  is about the range that will really be sieved.
- **`sensitivity`** — re-pick each run's winner from `final.tsv` with the band truncated at
  q0 + f·(q1−q0), f from 0.40 to 0.95, and report the largest f whose winner differs from
  today's, plus how far today's winner leads that alternative on the full band.
- **`pair`** — the one pair on disk with a real test sieve behind it:
  `as3366_c208_union` (skew 5.52e8) against `as3366_c208_last2` (skew 2.29e8), both scored
  at lattice 16,32768 and qband 80M–500M, so their rows are directly comparable.

Outputs: `width.txt`, `sensitivity.txt`, `pair.txt`. `report_line.py` / `report_line.txt`
are the check on the report line added below.

## Results

### The bands are about right (so fix (1) is not warranted)

54 runs: min 0.64×, **median 1.54×**, max 13.2×. The jobs whose picks are actually at issue
sit where they should:

| run | params | band | supply / ideals |
|---|---|---|---|
| as4788_local (C217) | 33,34,16.5 | 95M–555M | 1.03× |
| as1464 (C158) | 29,30,14 | 10M–25M | 0.93–0.97× |
| c214 | 33,34,16.5 | 95M–555M | 1.50× |
| as3366_c208 | 33,34,16 | 80M–500M | 1.54× |
| rotation_replay/c206-first5 | 33,34,16 | 80M–500M | 1.87× |

With duplicates these are the real sieving ranges. The wide outliers are all small jobs —
c116 13.2×, c134 3.3×, as9336_c144_5min 3.1×, as33733380 2.9×, c152 2.1× — and they are
exactly the rows `STANDALONE_PLAN.md:1393` already flags as guesses ("each row's q top is 5
times its start, a guess"), where the same document records the ranking as insensitive to
the geometry anyway. The user confirmed independently that the band widths are accurate.

This retracts an earlier claim of mine that the band credits a top ~35% that is never
sieved. That figure came from an arbitrary 60%-of-relations target, not from the jobs. The
high-q refund **is** collected, so the distinction between the band *total* and an *ordered*
partial sum is largely moot.

### Ground truth: the full band already picks correctly

On the one test-sieved pair, per-q yield ratio last2/union runs 1.087 at 80M down to 0.961
at 500M — union really does win at high q, as the cliff model says. But the cumulative band
score at f = 1.00 is **1.0047 in last2's favour**: the full band already prefers the
lower-skew polynomial. The test sieve measured last2 better by **1.2%**.

So the band total got the *sign* right and understated the margin by about 2.5×. That
matches `20261123_c217_ad/testsieve_shape.txt` exactly — 87% of the measured slope, 2–4
points low in level. The residual error is **calibration, not functional**.

(`as3366_c208_union` shipped its 5.52e8 polynomial only because last2's winner was never in
union's pool: union = c208 ∪ the 2^32–2^33 q band, not ∪ last2. That was a pool-coverage
accident, not a metric failure.)

### Where the pick does depend on the band's top

The winner changes somewhere in f ∈ [0.40, 0.95] in **27 of 54 runs**, but almost all of
those are adjacent, near-equal polynomials swapping. The ones that matter are the high-skew
winners, and their leads are thin:

Rows copied from `sensitivity.txt`:

| run | (2^logI/J)·qmin | winner skew | alternative | flips at | lead at f=1 |
|---|---|---|---|---|---|
| as3366_c208 (+ `_union`, `_wide`) | 1.6e8 | 5.52e8 | 9.91e7 | f = 0.90 | **+0.55%** |
| rotation_replay/c206-first5 | 1.6e8 | 3.56e8 | 2.36e8 | f = 0.75 | **+0.31%** |
| as4788_local | 3.8e8 | 8.15e8 | 1.64e8 | f = 0.50 | **+0.35%** |
| offset-window timed-0.25 | 9e7 | 9.54e7 | 3.3e7 | f = 0.75 | +1.06% |
| c214 | 3.8e8 | 1.12e9 | 8.65e8 | f = 0.60 | **+1.21%** |

The model is separating polynomials whose skews differ by 1.4–5.6× on margins of
0.3–1.2%, against a known 2–4 point level error on exactly that axis. **None of the five
clears its own error bar** — including c214, whose winner is the 1.12e9 polynomial the
2026-11-23 study already flagged.

## What this means

No change to `lattice_band`, no narrowing of `--qband`, and no skew ceiling. The band is the
range that will really be sieved, so a polynomial that loses at low q and wins it back at
high q genuinely is ahead over that range — the model is pricing a real trade, and the one
piece of ground truth says it prices it in the right direction.

What is real is that a handful of high-skew winners are chosen on a margin finer than the
model's accuracy. That is a resolution limit, not a bug, and the only way to improve it is
calibrating the level against more test sieves — new sieving, not new code.

Acted on: `src/driver/skew_note.cpp` now prints one line in `results/report.txt`, so a
run says for itself when its pick rests on a margin the model cannot resolve. For
`as3366_c208` it reads

```
Realizable skew at qmin ((2^logI/J)q): 1.6e+08; winner skew 5.516e+08, 3.447x it; lead over the best finalist under it (skew 9.911e+07): 0.546%
```

`report_line.py` reproduces the line from each run's `results/summary.json`, whose
`finalists` array is exactly the `validated` vector the export step iterates, so
`report_line.txt` is what all 79 finished runs on disk would have said. The diagnostic stays
quiet where it should:

| | runs |
|---|---|
| winner within the ceiling | 57 |
| above it but inside the flat region (≤ 2×) — ratio shown, no lead | 15 |
| above 2× — lead printed | 8 |
| of those 8, lead under 1.5% — the model cannot resolve these | **4** |

80 runs as of 2027-01-01, not the 79 first published: `c168-83d2bbe2b9aaec73` was added when
that job reached scoring, and it is a quiet one (winner skew 1.358e7 against a 5e7 ceiling,
0.2717× it, within). The other 79 rows are unchanged.

**The ceiling is an onset, not a cliff, so the lead is printed only beyond 2× it.** The
calibration is the one test-sieved pair at this geometry (`../20261120_as3366_testsieve/`):
`last2` at 2.29e8 is 1.43× the ceiling and **won**, while `union` at 5.52e8 is 3.45× it and
sieved 14% worse at 60M, losing 1.2% overall. So the onset lies between 1.43× and 3.45×, and
`../20261123_c217_ad/`'s window model agrees from the other side — flat to about 2.5× at
I/J = 4, then 1.42 at 2.5× and 1.12 at 5× against a 1.53 baseline. With the band at 2× the
line goes quiet on `last2` and still flags `union`, which is the behaviour the ground truth
asks for.

**The tolerance is ceiling-relative, and that is a choice — a correction to this README as
first written.** It claimed a "looser 4×" would go quiet on `union` and that cuda-sieve
`--auto` is more permissive than the band. Both are wrong, and wrong for the same reason: they
compare a ceiling-relative threshold against a qmin-relative one. `--auto` raises qmin to
0.25·skew once skew > 2e6 (`bench/autoparam.c:745`, and the same constant in its test-sieve
recreation), so it acts at `skew > 4·qmin`, with no I/J term at all. Writing k = 2^logI/J so
that ceiling = k·qmin, this note acts at `skew > 2k·qmin` while `--auto` acts at `skew > 4·qmin`:

| | k = 2^logI/J | this note fires at | `--auto` acts at | |
|---|---|---|---|---|
| 13 tiers (C100–C209) | 2 | 4·qmin | 4·qmin | identical |
| 4 tiers (C179, C200, C204, C220) | 4 | 8·qmin | 4·qmin | this note 2× more permissive |

So at the calibration geometry (16,32768, k = 2) **2× of the ceiling *is* `--auto`'s rule**,
and `--auto` agrees with the test sieve there rather than contradicting it: quiet on `last2`
at 2.86·qmin, firing on `union` at 6.90·qmin. Ceiling-relative is kept anyway, because the
ceiling is the quantity carrying the physics — it is the aspect ratio the q-lattice can
realize, and it has the I/J in it that `--auto` drops. **The cost is that only k = 2 is
calibrated by a test sieve**; on the four k = 4 tiers the sole support for 2× is the window
model's flat-to-2.5×, and nothing here has sieved one. What the user judges too conservative
is `--auto`'s *remedy*, raising qmin that far, which is a separate question from where to
warn — and is why the 2e6 floor is all that is taken from it.

The ratio is printed whatever the verdict, since where a winner sits is more use than the
threshold itself. Two branches cover an absent comparison, because a region under the ceiling
holding only the winner's own lower-skew rows is not an empty one; with the band in place
both are latent across these 79 runs, and the lead is never taken against the winner itself.

It changes no ranking and no other output. The line is built by `realizable_skew_note`
(`src/driver/skew_note.cpp`, its own translation unit so the host tests can link it without
pipeline_cmd.o's GPU backends), and `check_skew_note` in `tests/test_driver.cpp` pins the
exact text of all six branches, the choice of the best-scoring row under the ceiling, and
the case where the only row under it is the winner's own lower-skew configuration. `make
test`: 11 programs, 0 failed; `make check-standalone`: clean.

Two limits worth knowing. The export path was not re-run end to end — the GPU was busy with
the user's `ecm_client.py`, so `tests/gpu_free.sh` correctly refused; `make gate-run` and
`make gate-driver` will exercise it. And `report.txt` is written once, under the `export`
checkpoint, whose signature this change does not alter: the 79 runs already on disk keep
their committed report and will not show the line unless they are re-exported. Use
`report_line.py` for those, since the line is derived entirely from data `summary.json`
already holds (`settings.lattice`, `settings.qband` and the `finalists` array), which is also
why no new key was added to it.

The report line's lead is not the sweep's: for c214 it reads 3.74% where the table above says
+1.21%. Both pools are the same (361 rows in `final.tsv` and 361 in `summary.json`'s
`finalists`); the two numbers answer different questions. The report line compares the winner
against the best finalist **under the ceiling**, on the full band. The sweep compares it
against whichever polynomial **wins on the truncated band**, which need not be under the
ceiling — for c214 it is 8.65e8, still above 3.8e8.

## Reproduce

```sh
cd measurements/20261230_qband_width
python3 -I qband.py width
python3 -I qband.py sensitivity
python3 -I qband.py pair
python3 -I report_line.py
```

Needs the run directories under `runs/` (git-ignored); `qband.py` takes an alternative path
as its second argument. Disk after this measurement: `build` 2.7G, `runs` 24G, unchanged —
it wrote nothing outside this directory.

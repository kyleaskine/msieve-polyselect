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

Acted on: `src/driver/pipeline_cmd.cpp` now prints one line in `results/report.txt`, so a
run says for itself when its pick rests on a margin the model cannot resolve. For
`as3366_c208` it reads

```
Realizable skew at qmin ((2^logI/J)q): 1.6e+08; winner skew 5.516e+08 (above it); lead over the best finalist under it (skew 9.911e+07): 0.546%
```

`report_line.py` reproduces the line from each run's `results/summary.json`, whose
`finalists` array is exactly the `validated` vector the export step iterates, so
`report_line.txt` is what all 79 finished runs on disk would have said. The diagnostic stays
quiet where it should:

| | runs |
|---|---|
| winner within the realizable skew — line says only that | 56 |
| winner above it, with a finalist under it to compare | 22 |
| winner above it, no finalist under it | 1 |
| of the 22, lead under 1.5% — the model cannot resolve these | **7** |

It changes no ranking and no other output. The line is built by `realizable_skew_note`
(`src/driver/skew_note.cpp`, its own translation unit so the host tests can link it without
pipeline_cmd.o's GPU backends), and `check_skew_note` in `tests/test_driver.cpp` pins the
exact text of all three branches, the choice of the best-scoring row under the ceiling, and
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

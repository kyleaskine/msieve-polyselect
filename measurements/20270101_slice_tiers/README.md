# Choosing `q_slices` per tier (2027-01-01)

## Question

M8 Piece 1 added `--q-slices`. Step 2 turns it on in `polyselect-defaults.json`. Which
tiers, and how many slices each?

A review proposed a ramp starting at C159 on the grounds that "C159-C164 already showed
+41% whole-coefficient overshoot on the RTX 4070 c159 run (846k for a 600k target)". That
run is the reason this measurement exists: **there is no C159 run in `runs/`**, so the
figure could not be checked, and the ramp it justified had to be derived from what is here.

## Method

CPU only, read-only over `runs/`, seconds. For every run directory with both
`stage1/settings.json` and `stage1/summary.json`:

- **digits** from the length of `n`;
- **target** from `num_polys`, **found** from `summary.json`'s `polynomials`, so
  `overshoot = (found - target) / target` -- the cost of only being able to stop on a
  whole coefficient;
- **coefficients** from `grep -c 'polys in ' logs/stage1.log` (the completion line; the
  bare `coeff ` pattern also matches checkpoint lines and inflates the count ~20x on large
  runs, which is worth knowing before reusing this);
- **mean seconds a coefficient** from the `polys in %.1f s` field of the same lines.

Runs with `num_polys: 0` (a full coefficient range, no target) are left out of the
overshoot table, and single-coefficient probe runs out of the timing one.

## Result 1: overshoot does not track digits -- it tracks coefficient count

| digits | run | coefficients | overshoot |
|---|---|---|---|
| C116 | c116-c6031bfb | 2 | +2.3% |
| C134 | c134-38ea3fc0 | 2 | **+141.8%** |
| C137 | c137-bb1a9628 | 2 | +23.9% |
| C144 | c144-c06ad646 | 2 | **+64.0%** |
| C148 | as33733380 | 10 | +10.9% |
| C149 | c149-6e4bf5ac | 12 | +17.0% |
| C151 | as3373380 | 15 | +3.3% |
| C152 | c152-b4086d3d | 12 | +3.2% |
| C154 | c154-26a362a0 | 11 | +5.2% |
| C157 | as3270_control | 8 | +24.0% |
| C158 | as1464_control | 7 | +9.4% |
| C164 | c164-a79caad4 | 15 | +10.9% |
| C167 | as9336 | 20 | +2.5% |
| C168 | c168-83d2bbe2 | 3 | +6.8% |
| C172 | c172_center | 15 | +1.4% |
| C177 | c177-6b166ea6 | 9 | +20.0% |
| C178 | as2664 | 8 | +31.1% |
| C182 | as1632 | 6 | +0.4% |
| C185 | as2484 | 5 | +6.8% |
| C206 | c206_export | 7 | +17.6% |

**The worst overshoot in the whole set is at the small end**: C134 +141.8% and C144 +64.0%,
both 2-coefficient runs. The C159-C164 band, where the ramp was to start, measures **C164
+10.9%, C167 +2.5%, C172 +1.4%** -- nothing like +41%. There is no monotone trend with
digits: C206 (7 coefficients, +17.6%) sits above C116 (2 coefficients, +2.3%) and below
C134. What predicts overshoot is how many coefficients the target takes, because the
overshoot is the last one's contribution past the target.

So **a digit-keyed ramp cannot be justified by overshoot**, and the worst overshoot is
where it costs least: a C134's whole stage 1 is 22 s, so +141.8% of it is about 15 s.

## Result 2: per-coefficient wall time, which is what slices should be sized on

| digits | run | coefficients | mean s a coefficient |
|---|---|---|---|
| C116-C144 | 4 runs | 2 | 1-41 |
| C148-C154 | 4 runs | 10-15 | 54-100 |
| C157-C158 | as3270_control, as1464_control | 7-8 | 177-208 |
| C164-C167 | c164, as9336 | 15-20 | 311-342 |
| C168-C172 | c168, c172_center | 3-15 | 509-632 |
| C177-C178 | c177, as2664 | 8-9 | 1,971-2,690 |
| C182 | as1632 | 6 | 3,978 |
| C185 | as2484 | 5 | 7,204 |
| C193 | as1134 | 4 | 17,884 |
| C198 | as933436-360360 | 1 | 22,448 |
| C206-C208 | c206_export, as3366_c208_q2 | 7-9 | 22,294-26,096 |
| C217 | as4788, as4788_local | 3-5 | 85,839-110,000 |

This is the real spread the stopping rule has to work against: a coefficient is **3 minutes
at C157 and 24-31 hours at C217**, a factor of about 500.

## What was set, and why

The rule chosen: **make a slice 5-20 minutes at every tier**. That bounds the stopping
rule's overshoot to a slice (so at most ~20 min wasted, against 34 h at C217 today) and
keeps the per-slice setup cost -- 0.46 s at C157, 0.86 s at C172, 6.24 s at C217
(`measurements/20270101_slice_parity/`) -- under about 1% of the slice.

| tier | mean s a coefficient | `q_slices` | s a slice | setup overhead |
|---|---|---|---|---|
| through C144 | 1-41 | 1 | -- | -- |
| through C158 | 54-208 | 1 | -- | -- |
| through C164 | 311-342 | 1 | -- | already 5-6 min |
| through C172 | 509-632 | **2** | 255-316 | ~0.3% |
| through C186 | 1,971-7,204 | **8** | 246-900 | 0.2-0.6% |
| through C200 | 17,884-22,448 | **32** | 559-702 | ~0.8% |
| through C210 | 22,294-26,096 | **32** | 697-816 | ~0.9% |
| through C220 | 85,839-110,000 | **128** | 671-859 | ~0.8% |

Each of these tiers also sets `aprog: 1`, which stage 1 requires of a sliced run and
refuses to supply itself.

The three bottom tiers stay unsliced: their coefficients are already 1-6 minutes, all of
their runs use 7-20 coefficients, and `measurements/20270101_stopping_rules/` found that
11+ units already gives a stopping decision every 4-8% of hits. Slicing there would buy
granularity nothing asks for, and would pin `aprog` on the sizes where pinning costs most
(1 hit in 12,739 at C157 against 0.004 a coefficient at C217).

## Caveats

- **One run per size in most bands**, and the runs span several settings eras -- `num_polys`
  and the `m48_s6.0` progression retune both moved. So the per-coefficient times are the
  right order of magnitude and not a calibration; the slice sizes derived from them inherit
  that.
- The mean hides the spread inside a run. A coefficient's time varies with its q range, so
  some slices will fall outside 5-20 min.
- `as4788_local` (C217, 3 coefficients, 110,000 s each) is the only evidence above C210,
  and `as933436-360360` (C198) is a single coefficient.
- **Nothing here is test sieved**, and slicing does not change which polynomials a full run
  finds (`measurements/20270101_slice_parity/`) -- only where it can stop. The quality
  question is the stopping rule's, not Piece 1's.
- Overshoot is measured against `num_polys`, which is a hit target, not a time target.

## Rebuilding

Nothing here needs the GPU. The two tables come from `runs/` alone:

```sh
for d in runs/*/; do s="$d/stage1/settings.json"; [ -f "$s" ] || continue
  n=$(grep -o '"n": [0-9]*' "$s" | head -1 | cut -d' ' -f2)
  tgt=$(grep -o '"num_polys": [0-9]*' "$s" | cut -d' ' -f2)
  pub=$(grep -o '"polynomials": [0-9]*' "$d/stage1/summary.json" 2>/dev/null | head -1 | cut -d' ' -f2)
  nu=$(grep -c 'polys in ' "$d/logs/stage1.log" 2>/dev/null)
  mean=$(grep -o 'polys in [0-9.]* s' "$d/logs/stage1.log" | awk '{t+=$3; c++} END{if(c) printf "%.0f", t/c}')
  echo "C${#n} $(basename $d) coeffs=$nu target=$tgt found=$pub mean=${mean}s"
done | sort -k1.2 -n
```

Note the `polys in ` pattern: a bare `coeff ` also matches the checkpoint lines and inflates
the coefficient count about 20x on large runs.

The verification runs this measurement's tier values were checked with
(`make gate-run STEPS="stream batch"`, `make gate-stage1 STEPS=slices`) left their work in
`build/gate_run` and `build/gate_stage1`, both deleted after write-up; rerun either to
rebuild them (about 8 min and 4 min of GPU).

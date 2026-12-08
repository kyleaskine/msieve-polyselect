# sopt's ideal rotations: roots the double-precision resultant misses (2026-11-24)

**Why.** A review of the plan by another model (GPT Astra, pasted in by the user) reported
two things, on the same 20,750 C214 hits as `../20261123_sopt_lambda/`:
- sopt's candidate generator, `find_translations_deg5`, misses real roots of its
  resultant on 141 of them, and reports roots on 157 whose exact discriminant is
  negative;
- supplying the missed roots improves e0 on 83 of the 141.

This entry reproduces both claims and adds a third arm.

**Conditions.** CPU only, nice 19.
- The exact sopt path at effort 0 runs on every 100th hit of `runs/c214/import/hits.poly`.
- It is patched (`sopt_roots.patch`, linked against `build/libps_host.a` by `run.sh`,
  driver `driver.cpp`) to compute the resultant's three coefficients and its
  discriminant in exact integers.
  - `PS_ROOTS=1` adds the exact real roots the double path missed and keeps its own.
  - `PS_ROOTS=2` uses only the exact roots.
  - Unset, the output is the unpatched path's: e0 matches on all 20,750.
- Output: `roots.txt` (`summary.py`).

**The exact condition.** Translate by k, then rotate by r·x²·g(x+k), where g = Y1·x + Y0
and t = Y1/|Y0|. Eliminating r between the x³ and x² coefficients leaves a quadratic in k;
the cubic terms cancel:

(10c5 + 2t·c4)·k² + (4c4 + 2t·c3)·k + ν = 0, with ν = c3 + t·c2.

- A real (k, r) exists exactly when its discriminant is ≥ 0. Its sign matches the sign
  of CADO's resultant (quadratic in the rotation) computed exactly, on all 20,750 hits.
- At large sizes it is about −40·c5·ν, which is why the sign of ν·c5 predicts so well.
  On small jobs the t terms matter: the C148's e0 best 1,000 include 263 same-sign hits,
  7 of them with a real solution.
- **Why CADO's version errs:** the resultant's discriminant in double precision loses
  about 13 digits to cancellation (the a2²·a5⁴·Y0² terms). The quadratic in k doesn't.

## Results

| | hits | mean e0 change | better by > 0.005 | worse by > 0.005 |
|---|---:|---:|---:|---:|
| real roots missed in double (all 141 found none) | 141 | | | |
| … with the missed exact roots added | | **−0.406** | 83 | 1 |
| roots in double, exact discriminant negative | 157 | | | |
| … with the exact roots only, so these dropped | | **+0.186** | 0 | 30 |

- **The missed hits are good ones.** Before the fix their median e0 percentile in the
  sample is 16.1; after it, 7.7.
  - In the sample's best 1%: 4 of them before, 9 after. In the best 5%: 30 → 50; best
    10%: 54 → 87.
  - Gains: median 0.15 nats, 90th percentile 1.26, largest 2.88.
  - A small |ν| makes the cancellation worse, so the misses fall on hits that are
    already better than average.
- **The spurious roots help.** Where no exact solution exists, the near-solution is still
  a good starting translation. Dropping those roots costs 30 of the 157 hits a mean 0.19
  nats.
- **No other hit changes** when the missed roots are added.
- **Cost:** an exact discriminant per hit and a few more candidates on 0.7% of hits. Run time didn't change measurably: 42 s either way on 8
  threads.

## What it means

- **Add the exact roots the double path misses, and keep its own.** On this sample that
  takes 0.4 nats on 0.7% of hits and puts 5 more in the sample's best 1% (207 hits). It
  costs almost nothing.
  - It is the cheapest sopt change on the list. Test it first, as its own arm, before
    the Y1-free candidate set of `../20261124_q_quality/` (about 10× sopt time on
    opposite-sign hits).
- **Integer arithmetic suffices for the test.** The quadratic in k (or the resultant's
  discriminant) is exact and cheap, so the device port can take the decision without
  FP64.
- **Not a production change yet.**
  - It changes sopt's output, so it needs the port, the GPU kernels and gate-sopt's
    objective check over the c146 and C188 sets.
  - Then a funnel run and a test sieve, as for the other sopt arms.

**Disk.** `build/sopt_roots` (the sample, about 10 MB, and the three outputs) was deleted;
`run.sh` rebuilds it in about 2 minutes of CPU.

## Add-only implementation and CPU validation

The GMP path and the fixed-width CPU/GPU port share the same resultant and root recovery.
They keep the stock rotation candidates and pass the appended rotations through the stock
rational approximation and translation steps. The port keeps its original candidate
allocation and retries in GMP if the exact arithmetic or translation list exceeds capacity.

On all 20,750 C214 samples, the recovered rotations agreed with an independent check using
the expanded integer resultant and 100-digit decimal roots. Recovery added 141 rotations
on 141 hits and retained the 157 hits with stock roots and a negative exact discriminant.
GMP and the CPU port produced identical polynomials with zero port fallbacks. At full
precision, effort-0 exp_E improved on 97 hits and worsened on two. The counts beyond
0.005 nats were 83 and one. The largest gain was 2.882 nats. The largest regression
was 0.620 nats, on sample index 12551, where the selected candidate improved sopt's
internal objective by 0.087 nats. Five additional hits met the stock sample's best-1%
cutoff, with none lost.

The fixed-width CPU port and GMP produced identical polynomials in the fixture checks,
with zero fallbacks. The effort-50 checks combine a root scan of the whole input set
with direct optimization on slices.

| Fixture | Effort | Inputs scanned for added rotations | Outputs compared between CPU paths | Full-precision exp_E changes |
|---|---:|---:|---:|---|
| c146 | 0 | 13,000 | 13,000 | None |
| c146 | 50 | 3,000 | 64 | None on the slice. The full scan added zero rotations. |
| C188 | 0 | First 20,000 | 20,000 | Six inputs received an extra rotation. Four improved, three by more than 0.005 nats. The best gain was 1.034 nats, with zero regressions. |
| C188 | 50 | 1,000 | 66 | None on the slice, which included both inputs that received an extra rotation. |

The review found a quintic with roots just below and above 1/4. Their distance is
less than the original merge tolerance, but the upper root adds the rational
rotation 1/2. The generator now merges equal rational approximations after both
roots have been processed. The quintic is a regression fixture at effort 0,
where its full-precision exp_E improves from 42.533 to 39.606.

The C188 gate uses GMP to identify inputs with new rational candidates. It compares
unaffected records byte for byte against CADO, audits affected records against the
GMP recovery path, and requires an internal sopt objective at least as good as
stock. It also fails if summed full-precision exp_E worsens and warns on any
individual regression greater than 0.005 nats. Differences show the first
mismatching lines. The printed exp_E uses a different skew from the internal
objective.

`make gate-driver` uses `import --stock-sopt` so that its entire funnel can be
compared with the CADO reference. The option is recorded in the run config and
inherited by subsequent imports and effort-50 ropt. Recovery is the default
for new runs.

The review follow-up reproduced the first 11,000 C188 effort-0 pairs byte for
byte in a stock CPU import. A small stock CPU funnel inherited the mode at
effort 50 and matched the frozen stock executable. The recovery CPU gate passed
on the same C188 effort-0 prefix. An audit of all 805 affected inputs gave a
summed exp_E delta of −378.067 nats and warned on the 1.812-nat worst regression.
A one-input gate containing that regression failed, and a deliberately changed
output showed the mismatching lines against GMP. All 11 host tests passed.

The 11,000-input C188 effort-0 CPU gate passed with 10,997 byte matches and three
GMP-audited changes. A separate run on the 805 affected inputs identified by the
review passed the GMP and stock-objective checks on all 805. Full-precision exp_E
improved on 542 and worsened on seven, with a largest regression of 1.812 nats.

The November 28 follow-up records the candidate mode for both effort-0 and
resopt checkpoints. To continue an older unmarked import, rerun `import`
before `ropt`. A `polyselect run` directory with unmarked effort-0 stream
records can finish with its original executable, or its exported
`stage1/hits.ms` can be imported into a new run. A standalone stage 1
directory can select stock mode at import. The direct `sopt` command also
accepts `--stock-sopt` and prints the mode in its header.

The host suite now compares stock outputs against CADO and audits recovered
outputs separately. The full-precision exp_E verdict sums audited deltas
in input order, independent of thread scheduling.

All 11 host programs, the standalone check, and all 177 crash-suite trials
passed. The first 11,000 C188 effort-0 stock outputs matched CADO byte for
byte. The recovery audit on the same inputs improved three cases, with a
summed exp_E delta of −1.69630455 nats. The audit output matched with one
and six threads. The first 40 effort-50 pairs from each of C188 and C194
also passed. The GPU test binary built. Runtime checks for this follow-up
used the CPU.

## Full C214 replay input

`python3 measurements/20261124_sopt_roots/prepare_c214.py` reconstructs the ordered union
at `build/c214-root-recovery/union.hits.poly` and verifies its count and SHA-256 before
publishing it. The stock executable at `runs/c214_root_artifacts/bin/polyselect`
was saved from commit
`4f87f16dd000c1ecbffa6f5d527c7eb00ed919d6`, with build source hash
`a6afdb1c2b9c97cd4673d5b6e1ee2def44d9ec2787e8f48c08cf949884ab0f40`.
The frozen recovery executable is `runs/c214_root_artifacts/bin/polyselect-recovery`.
Use separate run directories with the same
union and saved `runs/c214_band/settings.json` settings. The e0 wall time is in
`checkpoints/sopt_e0.json` and the host fallback count is in `logs/sopt_e0.log`.
`python3 measurements/20261124_sopt_roots/compare_c214.py STOCK_RUN RECOVERY_RUN --recovery-build HASH`
checks the pinned stock build, the recovery source hash printed by its executable,
and the completed GPU effort-0 headers before reporting timings. The saved stock
build logs the CUDA device model, which the comparison checks in both arms.
The script reports those figures, throughput, parent
gains and losses at the stock cutoff and in the actual top 1,000, and the best window
for each completed funnel.

## Full GPU replay on 2026-11-25

The stock and recovery builds processed the same SHA-256-verified, ordered
3,570,576-record union on one RTX 5070 in `runs/c214_root_stock` and
`runs/c214_root_recovery`. Both runs used the saved C214 `legacy-v1` settings,
with 1,000 effort-50 inputs, 300 seeds, 312 breadth searches including content
seeds, and 16 depth families. The funnels and comparison took about 2 h 33 min.

| Build | Effort-0 wall time | Hits/s | GMP fallbacks | Best window |
|---|---:|---:|---:|---:|
| Stock | 2,894.5 s | 1,233.6 | 2 | 1.905621e9 |
| Recovery | 2,617.4 s | 1,364.2 | 2 | 1.905621e9 |

Both fallbacks were for the same input records. Host load was heavier during
stock effort 0, especially early in the CPU square-root phase of a separate job.
The measured rate difference includes that contention. Recovery gained two raw
parents at the stock cutoff of 60.31 and lost zero. With tie-breaking it gained
two and displaced two in the actual top 1,000. One of the 300 seeds changed.

The two `finalists.poly` files were byte-identical. Both `best.poly` files were
also byte-identical to the saved upper-band winner in `runs/c214_band`. That
polynomial's job-bound MurphyE was 1.985029e-9 and its tracker-scale score was
7.82285427e-16.

All three GPU test programs passed. The GPU C188 effort-0 gate passed on 11,000
inputs, with 10,997 stock-byte matches and three improved outputs checked against
GMP and the stock objective.

### Matched finalist test sieves

`runs/c214_root_testsieve` holds the frozen siever, polynomials, and results.
We tested the best window-scoring representative of each of the four finalist
families. One case covered all three identical winners. Each representative used
its declared skew, algebraic special-q, seven matched windows of width 5,000
across 95M–555M, and lattice `17,32768`. The comparison used the established
C208 limits of 200M/300M and cofactor bounds of 64/96, with LPB 33/34.

| Finalist | Window score | Projected relations/s | Throughput against the shared winner |
|---|---:|---:|---:|
| Shared winner (s0003) | 1.905621e9 | 150.46 | reference |
| s0008 | 1.805077e9 | **154.81** | **+2.89%** |
| s0006 | 1.769938e9 | 150.66 | +0.13% |
| s0004 | 1.755355e9 | 144.39 | −4.04% |

All 28 windows finished with 270,179 verified relation lines and zero busy
starts. The s0008 family yielded 1.85% more relations over the band, with a
95% interval of +0.75% to +2.97%. Timings were unreplicated. The lattice model
ranked s0008 5.28% below the shared winner, while this test sieve gave it the
highest throughput. Both builds found s0008. The full run including GPU checks
and test sieves took about 3 h 22 min.

### Rebuilding the audit and replay outputs

The CPU audit source is `audit.cpp` here. `audit_summary.py` checks the C214
roots independently with the expanded integer resultant and decimal roots.
From the repository root:

```sh
m=measurements/20261124_sopt_roots
w=build/c214-root-recovery/audit-current
mkdir -p "$w"
make build/libps_host.a
g++ -O2 -std=c++17 -ffp-contract=off -fno-fast-math -fopenmp -Isrc \
    "$m/audit.cpp" build/libps_host.a -lgmp -lm -o "$w/audit"
xz -dc runs/c214/import/hits.poly.xz | awk -v RS= -v ORS='\n\n' 'NR % 100 == 1' > "$w/c214-e0.poly"  # compressed 2026-12-02
"$w/audit" "$w/c214-e0.poly" 0 4 0 --stock-sopt > "$w/c214-e0.stock.tsv"
"$w/audit" "$w/c214-e0.poly" 0 4 1 > "$w/c214-e0.recovery.tsv"
python3 "$m/audit_summary.py" "$w"
```

To check the retained TSVs from the original tolerance-based sample, use
`python3 measurements/20261124_sopt_roots/audit_summary.py runs/c214_root_artifacts/audit/historical --historical-tolerance`.
The later rational-deduplication audit is in `runs/c214_root_artifacts/audit/current`
and can be checked with the same script and directory argument, using its default mode.

The prepared union, both replays' `import/hits.poly` and `import/e0.txt`, and
the four test-sieve factor bases were removed after verification. The replay
directories retain checkpoints, ranks, results, and logs. The test-sieve
directory retains its frozen binaries and jobs, verified relations, and
results. Regenerate the union with `prepare_c214.py` and rerun `polyselect import`
in each existing run directory with its matching frozen executable
(`runs/c214_root_artifacts/bin/polyselect` for stock and
`runs/c214_root_artifacts/bin/polyselect-recovery` for recovery).
Check the GPU with `tests/gpu_free.sh` before the GPU import.
This reconstructs
the deleted import files from the recorded source and input order. The
test-sieve factor bases can be rebuilt from `fb/*_fbgen.command.json`, or by
resuming the matched-window tool with the GPU free.

The frozen executables, the retained audit inputs and TSVs, and the replay
verification logs now live in the 72 MiB archive `runs/c214_root_artifacts`.
From that directory, `sha256sum -c SHA256SUMS` verifies the executables and
both C214 audits. The remaining files under `build/c214-root-recovery` are
scratch outputs. The audit and replay reconstruction steps use the files under
`runs/` and regenerate temporary files under `build/`.

After the November 28 checks, `du -sh build runs` reported 402 MiB in
`build` and 14 GiB in `runs`.

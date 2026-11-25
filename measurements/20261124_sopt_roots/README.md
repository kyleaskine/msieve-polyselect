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

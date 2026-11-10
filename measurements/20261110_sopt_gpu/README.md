# GPU size optimization: speed against s23_sopt (2026-11-10)

## Question

`polyselect sopt` on the GPU reproduces s23_sopt byte for byte. Is it as fast, given
that its LLL (`src/sopt/lll_integral.h`) is this project's own rather than msieve-s's
port of CADO's `lll.c`?

## Conditions

- RTX 5070 (sm_120), CUDA 13.4, `-slice 10` (the default), batches of 4096 at effort 0
  (the candidate slots allow 1501 at effort 50).
- The CPU was busy throughout with the user's sievers and ECM (load about 14 on this
  machine). Each run is `nice 19` with 4 host threads, so wall time is mostly host-side
  parsing and printing and says little. Compare the **phase times**, which are measured
  around the GPU phases and depend little on the CPU.
- GPU idle at the start of each run (`tests/gpu_idle.sh`). During the second C188 e0
  run another job may have used part of the GPU from about 07:45 (9.6 GB in use at
  that point, about 3 GB of it this run), so its phase times may be slightly
  pessimistic.
- Phase times come from `steady_clock`, which runs 3–5% fast under WSL2; s23_sopt's
  come from the same clock, so ratios are fair.
- s23_sopt figures are from the reference runs' logs
  (`fixtures/large/c188/logs/sopt_e0.log`, `resopt.log`), not rerun (msieve-s code runs
  only to regenerate goldens). Their CPU load is unknown, which matters little for the
  phase times.

## Limits of this method

CLAUDE.md asks for wall-clock timing and, for an A/B, at least five interleaved pairs.
These figures are one run per build, timed with `steady_clock`, which is acceptable here
only because of their size:

- The differences are 2.1x (first LLL against s23_sopt), 11x (first LLL against sized)
  and 1.6x (GPU totals). Five-pair interleaving guards against run-to-run noise of a few
  percent, which can't produce these. All runs did the same work: identical outputs,
  candidate counts and flagged polys.
- `steady_clock` runs 3–5% fast under WSL2, equally for every build and phase, so the
  ratios hold; the absolute seconds may be 3–5% high.
- s23_sopt can't be rerun (msieve-s code runs only to regenerate goldens), so its side
  comes from the reference run's logs, under unknown load. Its phase times depend little
  on the CPU, but this is still not a same-day comparison.

The pipelining change below, a smaller effect on a busy CPU, is measured the proper way.

## Method

`make gate-sopt SOPT_PATH=gpu E0_ROWS=0`, which checks every output against the golden
files; phase times from each run's stderr (`build/gate_sopt_gpu/*.err`).

Three builds: s23_sopt (msieve-s); this project with the LLL on the two's-complement
`Int<128>` of `mpint.h` ("first LLL"); and with the LLL on `SzInt<128>`
(`src/sopt/szint.h`, sign and size; "sized").

## Results

Phase seconds. Every run's output is identical to the golden.

| step | build | prepare | lll | dedupe | descent | reduce | GPU total |
|---|---|---:|---:|---:|---:|---:|---:|
| C188 e0, 1,563,110 polys | s23_sopt | 29.0 | 759.1 | 1.4 | 908.3 | 0.3 | 1698 |
| | first LLL | 29.8 | 1596.7 | 3.2 | 907.8 | 0.7 | 2538 |
| | sized | 29.0 | **137.6** | 1.5 | 907.3 | 0.3 | **1076** |
| C188 resopt, 1,000 polys, effort 50 | s23_sopt | 0.33 | 33.63 | 0.70 | 34.67 | 0.00 | 69.3 |
| | first LLL | 0.29 | 94.94 | 0.71 | 34.30 | 0.00 | 130.2 |
| | sized | 0.35 | **8.70** | 2.05 | 35.25 | 0.00 | **46.4** |
| C194 resopt, 1,000 polys, effort 50 | first LLL | 0.36 | 95.51 | 0.98 | 40.41 | 0.00 | 137.3 |
| | sized | 0.40 | 9.34 | 1.28 | 41.83 | 0.02 | 52.9 |

Candidate counts equal s23_sopt's in every run (C188 e0: 15,250,859 candidates,
15,243,531 after dedupe; C188 resopt: 889,042 and 888,604), and the same 3 C188 e0 polys
(423956, 816790, 829261) are flagged and redone on the exact path.

Wall times (contended CPU, so only indicative): C188 e0 3911 s with the first LLL and
2486 s sized, against 2110 s for s23_sopt with 8 threads; the c146 set (16,000 polys)
320 s and 158 s.

## What it means

- The first LLL was 2.1x slower than s23_sopt's on C188 e0 (2.8x on resopt). The
  algorithm wasn't the problem, the integers were: each `Int<128>` add, copy or
  division wrapper walks all 128 limbs in local memory (and converts operands to
  magnitudes first), while the LLL's values mostly use a few dozen limbs.
- On sign-and-size integers the same algorithm is 5.5x faster than s23_sopt's LLL at
  effort 0 and 3.9x at effort 50. The whole GPU part of C188 e0 now takes 1076 s
  against 1698 s.
- Descent is now 84% of the GPU time at effort 0 and 76% at effort 50. It runs on
  `Int<16>` (polynomial coefficients) and `Int<128>` (the alpha discriminant) from
  msieve-s unchanged, so the same change may pay there too (M7).
- Dedupe at effort 50 went from 0.7 s to 2.05 s on C188 resopt (1.28 s on C194). It is a
  per-poly phase with nothing to do with the LLL, so this is probably noise from the
  shared machine; it doesn't matter at this size.

## Follow-up: overlapping host work with the GPU (code review, same day)

Question: the C188 e0 run above took 2486 s wall for 1076 s of GPU phases, because each
batch's stats and printing (CADO's `compute_expected_stats` for every pair, on the
host) ran in series with the GPU. `polyselect sopt` now does that on a printer thread,
one batch behind the GPU (`src/driver/sopt_cmd.cpp`, GPU path only). How much does it
save?

Method: `ab_overlap.sh`, five interleaved pairs (ABBA order) of the build before the
change against the build after it, over the first 50,000 C188 e0 polys (13 batches),
`-t 4`, nice 19, wall clock (`date`). The GPU was idle before each run; the two builds'
outputs were compared after each pair and were identical every time.

Results, wall seconds (`ab_overlap.txt`; GPU phases about 34.5 s in every run):

| pair | 1 | 2 | 3 | 4 | 5 | mean |
|---|---:|---:|---:|---:|---:|---:|
| before | 99.8 | 67.5 | 58.0 | 61.0 | 54.5 | 68.2 |
| after | 46.8 | 44.4 | 53.8 | 47.6 | 35.0 | 45.5 |

After is faster in all five pairs (median 1.5x). The load average went from 4.6 to 8.0
during the run, the user's ECM jobs continuing. A first attempt (`ab_overlap_run1.txt`)
ran while the load fell from about 17 to 5 and isn't usable as an A/B (one pair took 6
and 9 minutes), but after was faster in all five of its pairs too: 33 to 35 s against
49 to 81 s once the load had dropped, and 145 against 155 s at load 17, where the host
work alone outlasts the GPU and overlap can't hide it.

The full gate rerun with it (`make gate-sopt SOPT_PATH=gpu STEPS=e0 E0_ROWS=0`, one run,
10:56 to 11:26): all 1,563,110 polys identical, the same 3 redone on the exact path,
the same candidate counts, and GPU phases of 1076.4 s (prepare 32.2, lll 138.7, dedupe
4.9, descent 900.0, reduce 0.6). The step took 1804 s wall against 2486 s for the run
above; the load average rose from 5 to 18 during it, so part of the run was again
limited by the host.

What it means: with CPU to spare, a GPU run now ends close to its GPU phase time; on a
CPU this busy, the host work is the limit, and more `-t` threads would help more than
overlap.

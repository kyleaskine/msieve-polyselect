# Stage 1 hits/s: polyselect against msieve-s (M5 gate)

2026-11-13, 19:01–19:18.

## Conditions

- One RTX 5070 (sm_120), Windows driver 621.14, WSL2. The GPU was otherwise idle
  (`tests/gpu_free.sh` before every run: no CUDA linear algebra, utilization at most 10%,
  memory at most 3 GiB; it read 4% and about 2.6 GiB, the desktop).
- CPU: Ryzen 7 9800X3D, 16 threads. The user's `ecm_client.py` ran `ecm -pp1` on three
  threads throughout (1-minute load 2.0–2.6, logged per run). Nothing else was running.
- polyselect: build `e06f6576…` (CUDA 13.5, runtime API, the Gerbicz engine compiled in).
- msieve-s: the build the goldens record (`fixtures/stage1/*.json`: HEAD `376cddbd`,
  msieve `2b307ded…`, `stage1_core.ptx` `5517a4f0…` from CUDA 13.4, JIT-compiled by the
  driver; `cub/collision_engine.so` `0b49cb06…`).

## Method

`sh measurements/20261113_stage1/ab.sh 5 > ab.tsv`: five pairs, the order alternating
(msieve first in odd pairs). Both search the C157 golden's coefficient, a_d = 420: msieve
as `-np1 "min_coeff=420 max_coeff=420 collengine=gerbicz colllib=…" -nps` (no
`collstats`) in a scratch directory; polyselect as `polyselect stage1 --min-coeff 420
--max-coeff 420` in a fresh run directory. Each run is timed whole with `/usr/bin/time`
(the wall clock: WSL2's monotonic clock runs fast), so it includes CUDA context creation
and, for polyselect, the hit log's writes and fsyncs and the export of `hits.ms`.

## Results (`ab.tsv`)

| pair | msieve wall s | polyselect wall s | difference |
|---|---|---|---|
| 1 | 77.24 | 75.23 | −2.6% |
| 2 | 75.60 | 74.47 | −1.5% |
| 3 | 72.51 | 70.84 | −2.3% |
| 4 | 72.54 | 70.00 | −3.5% |
| 5 | 72.39 | 69.84 | −3.5% |
| mean | 74.06 (172.0 hits/s) | 72.08 (176.7 hits/s) | −2.7% |

Every run found 12,739 polynomials. `make gate-stage1` separately checks that the port's
set is the golden's, record for record. polyselect was faster in every pair, by 1.1–2.6 s.
Both drifted about 5 s faster over the session, which the interleaving cancels. The
mean user and system times are 12.90 and 61.44 s for msieve, and 12.45 and 59.41 s for
polyselect.

## What it means

- **The M5 speed gate passes.** The port is at least as fast as msieve: 2.7% faster on
  average and faster in all five pairs. The gate asked for "within noise".
- **Where the 2 s comes from wasn't measured.** msieve loads `stage1_core.ptx` (a JIT
  compile) and `dlopen`s the engine. polyselect's kernels are compiled ahead of time
  for sm_120. In the last pair its engine, timed by CUDA events, took 44.7 s of the
  run's 69.8 s wall time.
- **System time is 80% of the wall time in both.** About 60 s of system time over
  12,456 batches is roughly 5 ms per batch. The likely cause is waiting in the CUDA
  driver under WSL2, but that wasn't profiled. It's the first thing to look at for
  stage 1 in M7, together with the host/GPU overlap item already listed there.

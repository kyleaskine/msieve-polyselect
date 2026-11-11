# GPU root optimization: speed against s23_ropt (2026-11-11)

## Question

`polyselect ropt-search` reproduces s23_ropt's production search byte for byte (the M3
gate, `make gate-ropt`). Is it as fast?

## Conditions

- RTX 5070 (sm_120), CUDA 13.4. Production options: `-budget 3 -aw 1.3 -rerank 4096
  -top 3 -refine 200 -t 2 -launch 30 -maxlines 1000 -umax 20000`, with `-maxcells 2e11`
  for breadth and `6e12` for depth. Every run is at `nice 19`, as one
  `ropt-search -batch` process per step, so one GPU worker.
- The GPU was idle at the start of each step (`tests/gpu_idle.sh`), and each gate step
  checked that every job ran on the GPU.
- **The gate runs were contended.** My CPU replay of all pools (`ROPT_PATH=cpu`, 2
  threads, also nice 19) ran alongside the whole of C188 and the first part of C194,
  next to the user's sievers and ECM (load about 17 on 16 cores). Their host-side
  phases are pessimistic.
- **The reruns were not.** The first 40 C188 breadth seeds (`breadth40.batch`) were run
  three times back to back after the gate, with nothing else of mine running and a
  falling load (6.0, 3.3, 2.7).
- Phase times are the jobs' own reports (`steady_clock`, 3–5% fast under WSL2;
  s23_ropt's come from the same clock, so ratios are fair). Wall times are
  `/usr/bin/time`.
- s23_ropt figures come from the reference runs' per-seed logs
  (`fixtures/large/<run>/logs/<step>/`) and batch records, not reruns (msieve-s code runs
  only to regenerate goldens). That pipeline ran **two batch processes at once**: two GPU
  workers sharing the device, with their host phases overlapping. Its per-job sieve rate
  is therefore about half the device's, and its CPU load is unknown.

## Limits of this method

This is not an A/B. CLAUDE.md asks for at least five interleaved pairs, and the
reference was not rerun. The reference's conditions (two workers, unknown CPU load)
differ from all of these runs. The figures show whether the port is in the same place,
not a percentage.

## Results

`python3 phases.py` sums each phase over a step's jobs, from `gate_logs/` (the gate's
logs, trimmed to the timing lines) and the reference logs:

| step | sieve, reference (per worker) | sieve, port | size model, ref / port | refine, ref / port |
|---|---|---|---|---|
| C188 breadth (317) | 848 s, 3.78e10 cells/s | 522 s, 6.14e10 | 460 / 772 s | 92 / 154 s |
| C188 depth (16) | 1691 s, 3.03e10 | 872 s, 5.87e10 | 38 / 62 s | 5.8 / 9.9 s |
| C188 murphy (4) | | | | 204 / 148 s |
| C194 breadth (309) | 814 s, 3.87e10 | 499 s, 6.32e10 | 527 / 682 s | 88 / 113 s |
| C194 depth (16) | 1867 s, 3.07e10 | 902 s, 6.36e10 | 35 / 39 s | 5.3 / 5.4 s |
| C194 murphy (4) | | | | 197 / 104 s |

`python3 phases.py 40 rerun1.log rerun2.log rerun3.log` covers the first 40 C188
breadth seeds:

| run | sieve | size model | refine | wall (`/usr/bin/time`) |
|---|---|---|---|---|
| reference (2 workers) | 129.2 s, 3.73e10 cells/s | 53.1 s | 12.5 s | |
| port, gate (contended) | 78.8 s, 6.11e10 | 85.7 s | 21.1 s | |
| port, rerun 1 | 72.9 s, 6.61e10 | 38.0 s | 10.7 s | 122.3 s |
| port, rerun 2 | 72.7 s, 6.62e10 | 37.4 s | 10.6 s | 121.5 s |
| port, rerun 3 | 72.7 s, 6.63e10 | 37.1 s | 10.6 s | 121.1 s |

Step wall times:

| step | reference, two concurrent batches | port, one batch |
|---|---|---|
| C188 breadth | 668 s | 1453 s (contended) |
| C188 depth | 902 s | 944 s |
| C188 murphy | 104 s | 148 s |
| C194 breadth | 666 s | 1297 s (partly contended) |
| C194 depth | 1002 s | 946 s |
| C194 murphy | 99 s | 103 s |

The reference figures span the first batch's start (its manifest's timestamp) to the
last batch's end.

## What it means

- **The sieve runs at the device's rate.** One port worker sieves at 5.9–6.6e10
  cells/s. The reference's two workers ran at 3.0–3.9e10 each, about 6–7.5e10 together.
  Depth is GPU-bound, and its step wall is the same (944 against 902 s, 946 against
  1002 s).
- **The host phases are not slower.** The gate's size model and refinement were up to
  1.7× slower than the reference's. On the same 40 seeds without my CPU replay
  alongside, they were faster: size model 37–38 s against 53 s, refinement 10.6 s
  against 12.5 s. Part of that may be the reference's own two-worker contention. The
  three reruns agree to 1%.
- **Breadth's wall time is set by how many workers run.** About 40% of a breadth job
  is host work: size model and refinement take about 1.2 s of a 3.0 s job on a quiet
  CPU, with the sieve 1.8 s.
  The reference overlapped two workers. At the rerun's rate, one port process would
  take about 960 s for C188 breadth, against the reference's 668 s with two. Running
  two batch processes at once, as the reference pipeline did, is a choice for the M4
  driver, as is overlapping the host and GPU phases inside one process (as M2's
  printer thread does for sopt).
- **MurphyE is no slower.** One port worker took 148 and 104 s, against the
  reference's two workers at 104 and 99 s of step wall (204 and 197 s summed over
  jobs).

# M7: stage 1's idle GPU, and lanes (2026-11-14)

The first M7 item (STANDALONE_PLAN.md, M7): on the live C208 the GPU ran a kernel 88.6%
of the time while the stage 1 host thread used 100% of a core (open question 5), and in
the M5 A/B system time was 80% of the wall time. What fills the gaps, and does running
two batches at once ("lanes") fill them? **The gaps are the batch's host waits. Under
WSL2 each one burns a core while it waits and leaves the GPU idle about 60 µs. Two lanes
cut the GPU's idle time from 11.4% to 3.6% on a C194 slice and stage 1 is 6–8% faster,
with the same hits. Lanes wait by polling by default (`--gpu-wait poll`): 1.1% slower
than blocking sync at two lanes, but a quarter of its CPU, and half of M6's.**

## Conditions

- RTX 5070 (sm_120, 11.9 GiB), Windows driver 621.14, CUDA 13.5, WSL2; the desktop held
  about 2.4 GB of VRAM. No CUDA linear algebra; every GPU run waited for
  `tests/gpu_free.sh`.
- Ryzen 7 9800X3D, 16 threads. The user's jobs at nice 0 throughout: `ecm -pp1` and,
  until about 15:15, many single-threaded `gp` (PARI) processes. The 1-minute load was
  about 10–11 until then and 3–4 after.
- polyselect: the M6 commit (`014f530b…`, built from `git archive HEAD` into
  `build/m7/m6src`) against this tree, which adds lanes (`--lanes`, default 2), folds
  the engine's last three waits into one, and can poll instead of blocking
  (`--gpu-wait`).

## What the gaps are

### nsys timelines

`nsys profile -t cuda` of `polyselect stage1` on two slices: the C157 golden's a_d 420
with special-q up to 1e7 (1,033 batches, 6 s), and the C194 golden's a_d 60060 with
special-q 1e8 to 1.02e8 (1,622 batches, 8 s). `tools/nsys_gaps.py` takes the union of
every kernel, copy and memset on the device and groups the idle gaps by the operation
before and after (`gaps_*.txt`).

| slice, build | device busy | idle |
|---|---:|---:|
| C157, M6 (`gaps_c157_m6.txt`) | 5.136 s | 1.005 s (16.4%) |
| C157, two lanes, before the folded readback (`gaps_c157_lanes2_first.txt`) | 5.082 s | 0.363 s (6.7%) |
| C194, M6 (`gaps_c194_m6.txt`) | 7.030 s | 0.901 s (11.4%) |
| C194, one lane (`gaps_c194_lanes1.txt`) | 7.124 s | 0.924 s (11.5%) |
| C194, two lanes (`gaps_c194_lanes2.txt`) | 6.955 s | 0.258 s (3.6%) |

The C194 slice's 11.4% matches the live C208's 11.4% (nvidia-smi's 88.6% busy). In M6
almost all of it is at the host's waits. A batch had seven: after the scatter and
bucket maximum (the next launch, the filter, takes its shared memory size from the
maximum), after the filter (the sort's length), after the dedup (the secondary hash's
size), after the match count (overflow and the emit path), then the found count, the
end event and the copy of the hits. On the C194 each wait left the GPU idle 48–76 µs,
and the step between batches (the hits checked, the next special-q made, then the next
transform launched) 117 µs. The device time itself is the transform (26%), scatter
(34%), filter (19%) and match count (9%); the CUB sort, scans and small kernels are
under 1%.

On the C157 the radix sort of about 5,500 candidates per batch takes CUB's onesweep path
(eight 8-bit passes), and its launches leave another 230 ms of gaps; the C194's 1,200
candidates per batch take the single-tile kernel. Production-sized inputs are like the
C194, so the sort was left alone.

### Blocking sync under WSL2 (`synctest.cu`)

msieve and polyselect create the context with blocking sync so that a waiting host
thread sleeps. `synctest.cu` launches a 1 ms kernel, waits for it, and launches the next,
2,000 times:

| wait | CPU of the wall time | kernel end to next kernel start |
|---|---:|---:|
| blocking sync | 100% (user 0.3 s, system 1.6 s; 38 voluntary context switches) | 57–79 µs |
| spin | 100% (user) | 65–70 µs |
| yield | 100% (system) | 62–73 µs |
| poll `cudaEventQuery`, sleep 20 µs | 13–16% | 100–131 µs |
| the same, timer slack 1 µs | 23% | 73–80 µs |

Under WSL2 blocking sync doesn't sleep: the thread waits in the kernel and burns a core,
like `yield`. So the C208's saturated host thread was waiting, not working (the live
measurement's README read it as work), and the M5 A/B's 80% system time is that wait.
Whatever the mode, a sync leaves the GPU idle 50–80 µs before the next launch reaches
it.

## Lanes

A lane is a stream with its own transform output, engine (buffers, pinned flags, events)
and found array, run by its own thread; the coefficient's progressions are uploaded once
and read by every lane. `search_coefficient` makes the batches in order on its own
thread, up to two per lane ahead, and checks each batch's hits in the order made. So the
batches, their hits and every count are the same; `HitLog` sorts a unit's records anyway.
While one lane waits, the other's kernels run. The engine's last three waits became one:
the found counter, the first 63 hits and the flags come back together, and on the arena
path (all but a few batches) the hits are emitted before the host has seen the match
count, then dropped and redone by the scan path if the arena overflowed. That leaves four
waits per batch.

### First A/B: C194 slice (`runs_c194_1.tsv`)

`sh ab.sh c194 5`: the C194 golden's slice (a_d 60060, special-q 1e8 to 1.1e8, 8,196
batches, 631 hits), five rounds, the arms' order rotating. hits.log was byte-identical in
all 20 runs (`893056bd…`), and 631 is the golden's count. poll2 is an experiment: two
lanes waiting by `cudaEventQuery` and a 20 µs sleep (`POLYSELECT_STAGE1_POLL_US=20`).

| round (load) | m6 | lanes1 | lanes2 | poll2 |
|---|---:|---:|---:|---:|
| 1 (10–11) | 42.78 | 41.25 | 38.40 | 38.92 |
| 2 (4–11) | 39.25 | 40.98 | 37.71 | 39.27 |
| 3 (3–4) | 39.99 | 39.59 | 37.14 | 37.75 |
| 4 (3–4) | 40.41 | 39.70 | 37.11 | 37.88 |
| 5 (3–4) | 40.32 | 39.74 | 42.24 | 37.84 |
| CPU per run (user + sys) | 40 s | 40 s | 73–83 s | 12–15 s |

Wall seconds. The load fell from about 11 to 3 during round 2, when the user's `gp` jobs
ended. In the quiet rounds 3 and 4 two lanes were 7.1% and 8.2% faster than M6; round 5's
lanes2 run was an outlier (42.24 s with 70 s of system time). One lane ties M6. Polling
at two lanes was 1.6–2.1% slower than spinning in the quiet rounds and used a sixth of
the CPU.

### Second A/B: how the lanes wait (`runs_c194_2.tsv`)

`ARMS="m6 lanes2 poll2 poll2s" sh ab.sh c194 5`, the load steady at 2.7–4.1. poll2 polls
`cudaStreamQuery` with 20 µs sleeps; poll2s also sets the lane threads' timer slack to
1 µs (`prctl(PR_SET_TIMERSLACK)`), so a sleep ends close to 20 µs instead of anywhere up
to 70 µs. hits.log was again identical in all 20 runs.

| arm | wall s, mean of 5 | vs m6, paired | range of the pairs | CPU per run |
|---|---:|---:|---:|---:|
| m6 | 40.21 | | | 40.0 s |
| lanes2 (blocking sync) | 37.11 | −3.11 s (−7.7%) | −3.03 to −3.22 | 72.8 s |
| poll2s (poll, 1 µs slack) | 37.51 | −2.71 s (−6.7%) | −2.66 to −2.78 | 18.9 s |
| poll2 (poll, 50 µs slack) | 41.19 | +0.97 s | −2.51 to +6.20 | 12.8 s |

- **Two lanes are 7.7% faster than M6 with blocking sync.** The pairs are within 0.2 s
  of each other, and against the nsys timeline's 11.4% idle (3.6% left at two lanes)
  that is what filling the gaps should give.
- **Polling with a 1 µs slack costs 0.40 s (1.1%) more and saves 54 CPU-seconds per
  run**: 0.50 cores against blocking sync's 1.96 and M6's 1.0. Its five runs were
  within 0.05 s of each other.
- **Polling with the default slack is unreliable:** rounds 1 and 2 took 46.3 and 46.4 s
  (worse than M6), rounds 3–5 37.7 s. The first A/B's poll2 (which polled an event)
  didn't show it. The low slack removes it as far as five runs show.
- **The default is poll2s** (`--gpu-wait poll`; `--gpu-wait block` for blocking sync).
  stage 1 shares this machine with the user's sievers and ECM, and blocking sync's
  lanes would take two cores from them for 1.1% of stage 1. Under heavier CPU load a
  polling thread also needs the CPU only briefly, where a blocking one competes for it
  the whole time; that wasn't measured. On native Linux blocking sync sleeps, so there
  `--gpu-wait block` may be the better choice (unmeasured).

### Third A/B: after the review fixes, under load (`runs_c194_3.tsv`)

After the `/code-review` of the lanes, this build was changed in four ways that could
touch the timing:
- batch i now runs on lane i mod lanes, where before the lanes took batches from one
  shared queue;
- the 1 µs timer slack is set for each batch and then restored (three `prctl` calls a
  batch), where before it was set once per thread;
- the arena's emit kernel reads the overflow flag;
- the CPU reference defaults to one lane.

`ARMS="m6 lanes2 poll2s" sh ab.sh c194 5`, on 2026-11-15 from 00:26. The machine was
busy: the user's msieve matrix build had gone to about 3.3 cores, alongside eight
`opn_benchmark.py` workers and `ecm -pp1`. The 1-minute load ranged from 3.4 to 17.7.
Every poll2s run fell at a load of 10–17. hits.log was again identical in all 15 runs
(`893056bd…`, 631 hits).

| arm | wall s, mean of 5 | vs m6, paired | the pairs | CPU per run | load |
|---|---:|---:|---|---:|---:|
| m6 | 42.50 | | | 40–43 s | 3.4–13.8 |
| lanes2 (blocking sync) | 40.09 | −2.42 s (−5.7%) | −2.17, −8.03, −4.14, +1.78, +0.48 | 53–74 s | 5.2–17.7 |
| poll2s (the default) | 41.15 | −1.35 s (−3.2%) | −0.38, −5.13, −0.37, +1.44, −2.31 | 17–19 s | 10.1–16.7 |

Two lanes are still faster than M6 on average, but under this load the pairs spread
over 6–10 s, against 0.2 s in the quiet second A/B. So this A/B can't say whether the
review changes cost anything: it isn't evidence that they did, nor that they didn't. At
loads under 9, lanes2 ran 37.6–38.1 s, as in the second A/B (37.11 s). The only
quiet-load m6 run took 40.24 s, also as before (40.21 s). A quiet rerun is still to do.

### Fourth A/B: the same builds, quiet (`runs_c194_4.tsv`)

The rerun, on 2026-11-15 from 06:04, once the user's msieve linear algebra had ended
(`../20261115_option_b/run_all.sh`). `ecm -pp1` ran at nice 0; the 1-minute load was
1.8–2.8. hits.log was identical in all 15 runs (`893056bd…`, 631 hits).

| arm | wall s, mean of 5 | vs m6, paired | the pairs | CPU per run |
|---|---:|---:|---|---:|
| m6 | 39.87 (39.68–39.97) | | | 39.6 s |
| lanes2 (blocking sync) | 37.40 (37.38–37.45) | −2.47 s (−6.2%) | −2.59, −2.23, −2.51, −2.50, −2.50 | 73.0 s |
| poll2s (the default) | 37.78 (37.75–37.81) | −2.08 s (−5.2%) | −2.22, −1.87, −2.16, −2.09, −2.07 | 18.9 s |

- **The lanes still gain 5–6% with the review fixes**, and each arm's runs are within
  0.1–0.3 s of each other.
- **Against the second A/B the gain is 1.5 points smaller**: m6 ran 0.34 s faster than
  then (40.21 s), and both lanes arms about 0.28 s slower (37.11 and 37.51 s). The two
  sessions ran under different loads (2.7–4.1 then, 1.8–2.8 now), so this can't tell a
  cost of the review changes from the machine. Of the four changes only the round-robin
  assignment plausibly costs anything: a lane can no longer take the next batch when
  the other lane is slow. Three `prctl` calls a batch come to about 25 ms a run. The
  question is left open; it is at most 0.3 s (0.8%) of the slice.
- Polling still costs 1% of the wall time (0.38 s) against blocking sync, for a quarter
  of the CPU. The default stays.

## What it means

- Stage 1's lanes are a 6.7% saving on the C194 slice at the default (5.2% in the
  quiet fourth A/B, after the review fixes), with the hits unchanged. Over a 64-hour C208 stage 1 that is about 4 hours, more than all of stage
  2/3. The live C208's 11.4% idle matched this slice's, so the C208 should gain about
  as much.
- What remains (3.6% idle at two lanes) is both lanes waiting at once. A third lane
  didn't pay on the C157 slice (5.3–5.7 s against 5.6 s, a third core) and is not the
  default.
- The kernels themselves are now about 96% of the time. msieve-s found the transform,
  scatter and filter kernels at their limits under every in-kernel change it tried
  (`POLYSELECT_OPTIMIZATION_NOTES.md`), so the next stage 1 lever is structural (its
  Option B), not tuning.
- One lane with the folded readback ties M6 (first A/B: −0.3 s); the fold matters at two
  lanes, where each wait saved is one less chance of both lanes waiting together.

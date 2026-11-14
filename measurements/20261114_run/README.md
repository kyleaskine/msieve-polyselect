# M6: streaming the e0 against running it after stage 1 (2026-11-14)

The M6 gate's measurement (STANDALONE_PLAN.md, M6): stage 1 duration, the e0 queue's
drain time after stage 1, and total time to best.poly, for `polyselect run` with the e0
stream beside stage 1 against the same binary run sequentially, `canonical-v1` in every
arm. Streaming was to be the default only if it won beyond noise. **It lost: by 7.2%
on the GPU, 4.0% after a fix, and 32% on the CPU. So the default is now the e0 after
stage 1, in the same process, which ties the three separate commands (+0.4 ± 0.9 s of
477 s); `--stream` turns streaming on.** Also measured: what the reference's ~400 s
non-sopt category (dedupe, stats, formatting, I/O) costs in process.

## Conditions

- RTX 5070 (sm_120, 11.9 GiB), CUDA 13.5, WSL2; the desktop held 2.1–2.6 GB of VRAM. No
  CUDA linear algebra: the user's msieve LA ended about 04:20, and every run waited for
  `tests/gpu_free.sh`.
- 16 CPUs. The user's `ecm -pp1` (one process at nice 0) and editors ran throughout: the
  1-minute load at the end of each run was 2.4–3.9. All arms at nice 0.
- First measurement: 08:10–10:19, build `f1ded1c5…` (the M6 gate's binary). Second:
  11:12–13:13, build `62c2067a…` (the default changed and the formatting overlapped; the
  clean environment's gate passed on it just before).

## Method

`ab.sh` (`ARMS="stream commands streamcpu" sh ab.sh 5` for the first measurement,
`ARMS="run stream commands"` for the second), five rounds, the arms' order rotating each
round, so each arm runs first, second and third.
The same search in every arm:

- stage 1: the C157 of `fixtures/stage1/c157_420.json` at a_d 420, 480 and 540, the whole
  special-q range (65,706 hits, 60,384 unique);
- a cut-down root optimization (`--params job:29,29,14,5000000 --extract 200 --seeds 10
  --depth-seeds 2 --depth-maxcells 1e12 --murphy-seeds 1`), about 80 s.

Arms:

- **commands**: `polyselect stage1 --policy canonical-v1`, then `polyselect import` of
  its hits.ms (raw dedupe, sopt e0 on the GPU, index), then `polyselect ropt`: the plan's
  sequential arm, three processes;
- **stream**: `polyselect run` with the e0 stream beside stage 1, its sopt on the GPU
  (one session for the run: a quarter of the free VRAM for scratch, batches of 2048,
  0.25 s launches; 2 host threads). In the first measurement this was the default;
- **streamcpu**: the same with `--stream-cpu` (the CPU port, 2 threads);
- **run**: `polyselect run` with the e0 after stage 1 in the same process (the import's
  sizes: half the free VRAM, batches of 4096, 10 s launches, `--sopt-threads` 8), the
  default since the first measurement (second measurement only).

Times are wall-clock seconds from each run's start: `stage1_s` when stage 1 was done,
`e0_done_s` when every e0 result was committed (for commands, the end of the import),
`best_s` when best.poly was written. Each run waited for `tests/gpu_free.sh` before it
started. In both measurements the commands arm's import and ropt then started without
a check of their own, against CLAUDE.md's rule; the script now checks before each
command and leaves the checks' time out. Nothing else used the GPU in those windows as
far as the data shows: the commands arm's e0 tail varied by 0.3–0.5 s across rounds.
`runs_1.tsv` and `runs_2.tsv` have every run, and
the `*.log` files are the e0 logs of each measurement's last round. best.poly was the
same in all 30 runs (sha256 `d1848057edc0bd2e…`), as canonical-v1 requires.

## First measurement: streaming loses

Means over five rounds (± the sample standard deviation), seconds:

| arm | stage 1 | e0 done | tail after stage 1 | best.poly | user | sys |
|---|---:|---:|---:|---:|---:|---:|
| commands | 344.1 ± 3.6 | 382.3 ± 3.5 | 38.3 | 463.0 ± 3.4 | 316 | 293 |
| stream | 381.1 ± 3.0 | 416.1 ± 3.1 | 35.1 | 496.5 ± 4.0 | 216 | 396 |
| streamcpu | 348.0 ± 3.1 | 530.4 ± 1.7 | 182.4 | 610.6 ± 2.4 | 875 | 349 |

Paired differences against commands (mean, standard error over the five rounds):

| | stage 1 | e0 done | best.poly |
|---|---:|---:|---:|
| stream | +37.0 ± 0.8 | +33.8 ± 0.9 | **+33.4 ± 1.0** (+7.2%) |
| streamcpu | +4.0 ± 2.3 | +148.1 ± 2.0 | **+147.6 ± 2.2** (+31.9%) |

The ropt pipeline after the rank step took the same 80 s in every arm.

**The GPU stream is zero-sum against stage 1, and less efficient.** Stage 1 keeps the
GPU busy, so the stream's sopt doesn't fill idle time; it displaces stage 1. Per unit
(round 5, from the stage 1 log):

| a_d | stage 1, commands | stage 1, stream | slower by | the stream's sopt meanwhile |
|---|---:|---:|---:|---|
| 420 | 70 s | 70 s | 0 | nothing yet |
| 480 | 157 s | 166 s | +9 s | unit 420, 11.5 s |
| 540 | 120 s | 147 s | +27 s | unit 480, 25.2 s |

Stage 1 lost what the stream's sopt took: 36 s against 36.7 s. While the stream had
nothing to do (a_d 420), its open session, with sopt's 4.7 GB stack reservation, cost
stage 1 nothing. And the stream's sopt costs more GPU per polynomial than the import's:
0.93 ms against 0.57 ms (56.1 s for the 60,384 polynomials against the import's 34.6 s
of device phases), from 7,488 workers instead of 12,288, batches of 2048 and 0.25 s
launches. At the import's efficiency it would at best have tied. Streaming moves the
GPU work into stage 1; it doesn't remove it, as the plan's Why section expected, and
there's no idle GPU here for it to use.

The stream's tail was also long. With three units, the last one (21,060 polynomials,
35% of the e0 work) can only start when stage 1 ends. It took 34.9 s, of which sopt
was 19.4 s and the rest mostly formatting: CADO's expected stats for each polynomial
on the stream's 2 host threads, after the round's sopt instead of beside it.

**The CPU stream frees the GPU but can't keep up here.** Stage 1 was 4.0 ± 2.3 s
slower (not clearly beyond noise). But two threads of the CPU port do about 180
polynomials/s, as fast as this C157 stage 1 makes unique ones (175/s), with no margin
for the formatting: its rounds took 381 s in all against stage 1's 348 s. So the backlog
of a_d 480 plus all of a_d 540 was left after stage 1, 182 s of tail. At C19x and
larger hit rates (C208: 5.9 hits/s) two threads keep up easily. There the tail would be
one unit, and the saving the whole sequential e0. That is under 1% of time to best.poly
against a stage 1 of days (open question 5), and its cost in stage 1 contention isn't
known at that scale.

## The default, and what changed

Per the rule, streaming stays optional: `polyselect run` now runs the e0 after stage 1
(`--stream` for the GPU stream, `--stream-cpu` for the CPU one, `--no-stream` for the
default; the last counts, and a resume may switch, since the results are the same).

The sequential path in the first measurement's binary had the stream's formatting
weakness, so it would have lost to the import's sopt, which overlaps formatting with the
device on 8 threads. Before making it the default:

- each round's sopt runs one device batch at a time, and each batch's text is made on a
  second thread while the next batch runs, as `polyselect sopt`'s printer does;
- the sequential e0 takes `--sopt-threads` (8) host threads, the import's, unless
  `--stream-threads` is given. The streamed one keeps 2, to stay off stage 1's host
  thread.

## Second measurement: the new default ties the commands

Means over five rounds, seconds:

| arm | stage 1 | e0 done | tail after stage 1 | best.poly | user | sys |
|---|---:|---:|---:|---:|---:|---:|
| commands | 355.9 ± 4.4 | 395.1 ± 4.9 | 39.2 | 477.1 ± 6.0 | 317 | 303 |
| run (default) | 356.7 ± 4.5 | 395.8 ± 5.2 | 39.1 | 477.4 ± 6.5 | 228 | 392 |
| stream | 394.0 ± 4.3 | 414.8 ± 3.9 | 20.8 | 496.4 ± 5.4 | 212 | 409 |

Paired differences against commands (mean ± standard error):

| | stage 1 | e0 done | best.poly |
|---|---:|---:|---:|
| run | +0.8 ± 0.6 | +0.7 ± 0.7 | **+0.4 ± 0.9** |
| stream | +38.1 ± 0.3 | +19.8 ± 0.5 | **+19.3 ± 0.5** (+4.0%) |

- **The default ties the three commands.** Per round, best.poly came +3.4, −0.3, +0.7,
  −2.0 and +0.1 s after the commands'. Its e0 is the import's: in round 5, one round of
  all three units took 37.7 s, 35.7 s of it sopt, with the import's 12,288 workers.
  The import's sopt_e0 took 36.3 s, plus 0.9 s each for raw and index. Saving two
  process starts and CUDA contexts is too small to see here.
- **The fix halved the stream's tail** (20.8 s, from 35.1 s). Each batch's text is now
  made during the next batch, so a round takes its sopt time plus about 1 s (round 5:
  12.7, 28.4 and 21.4 s for 11.4, 27.2 and 20.6 s of sopt). It still loses by 19.3 s,
  because stage 1 is 38.1 s slower, the same displacement as before. In round 5,
  a_d 480 took 13 s longer while the stream ran 11.4 s of sopt, and a_d 540 took 24 s
  longer for 27.2 s of sopt.
- At the import's 0.57 ms of GPU per polynomial, instead of the stream's 0.98 ms, the
  stream would displace about 24 s of stage 1, and the last unit would take about 13 s
  after it: 37 s in all, against the sequential e0's 39 s. **A tie at best**, so making
  its sessions bigger (scratch, batch, launch length) can't make streaming the default
  on a GPU that stage 1 keeps busy.
- In one process, sopt's time moves from user to system: probably because it waits
  under the blocking sync that stage 1 sets on the context, where the import's process
  spins. Wall time doesn't change.
- Every arm's stage 1 was about 12 s slower than in the first measurement (356 against
  344 s for commands), so compare arms only within one measurement.

## The non-sopt category in process

The reference spent about 400 s of its 2101 s dedupe-plus-sopt on the C188 (1,563,110
unique hits) outside the sopt loop: dedupe 126 s (134 s with reading, in M4's
breakdown), and CADO's expected stats, text
formatting and parsing in and around s23_sopt (the plan's Why section). In process:

- **Dedupe.** The import's `raw` step: 0.9 s for 65,706 records here; 24–41 s for the
  C188's 1.6M in M4's runs (`measurements/20261112_driver/`), against the reference's
  134 s.
- **Ranking.** `index_e0`: 0.9 s here; 17–35 s on the C188, against the reference's
  175 s.
- **Expected stats and formatting.** About 1.5 ms of CPU per polynomial (the stream's
  rounds without their sopt: 45.9 s on 2 threads for the 60,384 here), so about 2,300
  CPU-seconds on the C188. The stats are needed: exp_E is the e0 ranking key. The
  import's sopt hides them by making each batch's text on 8 threads while the GPU runs
  the next batch (the C188's sopt_e0 GPU phases sum to about 1076 s of a 1025–1241 s
  step, against the reference's 2110 s). In the stream before the fix they ran after
  sopt: 46 s here, which a sequential default would have added to every run.
- **I/O.** Streamed, each unit's E block is written once and fsynced, with no e0.txt to
  parse back. The rank step took under 0.1 s here.

So in process the category is about 50–75 s on the C188 (dedupe and ranking), with
the stats overlapped with the GPU, against the reference's ~400 s.

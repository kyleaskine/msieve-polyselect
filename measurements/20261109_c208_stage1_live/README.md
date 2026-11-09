# Stage 1 spare GPU capacity, live C208 run (2026-11-09)

Open question 5 of `STANDALONE_PLAN.md`: how much GPU does a production stage 1 leave
idle, and so how much is M6's streaming sopt worth?

**Run sampled:** the user's polyselect-distributed client job:

    msieve -g 0 -np1 -nps min_coeff=1801801 high_coeff_mult=360360 num_polys=1360216 collengine=gerbicz

on a C208 (`1991979465…`, degree 5). The 600 s window started 3 minutes into the job,
inside the first coefficient. The previous job on the same number took about 6.4 h per
coefficient.

**Method:** passive only (`tools/sample_stage1.py`): nvidia-smi every 100 ms, the
process's per-thread CPU ticks from `/proc` every 0.5 s, and the growth of the run's
`msieve.dat.ms`. Nothing was launched on the GPU. `nsys` can't attach to a running
process, so there is no kernel timeline.

**Conditions:** the user's `msieve -nc1` filtering (about 90% of a core at this point)
and `ecm -pp1` (about 80%) were running. Load average was about 3.5 on 16 hardware
threads.

## Results (`summary.json`)

| measure | value |
|---|---|
| GPU utilization (time with a kernel running) | mean 88.6%, median 89, p10 86, p90 91; no sample below 50% |
| power | 208 W of 250 W |
| SM clock | 2902 MHz (max 3090) |
| memory controller utilization | 49% |
| stage 1 host thread (tid 1965102) | **100% of a core** for the whole window |
| other msieve threads | 0% |
| hits | 3,520 in 599.7 s = **5.87 hits/s** (the previous job on this N averaged 5.5) |

The CUDA context is created with `CU_CTX_BLOCKING_SYNC` (`stage1_sieve_gpu.c:1874-1880`)
and the events with `CU_EVENT_BLOCKING_SYNC`, so waiting doesn't spin. The 100% is
host work.

## What it means

1. **Streaming sopt needs almost no GPU.** Effort-0 sopt cost about 1.1 ms of GPU time
   per poly on C188 (1698 s for 1,563,110). At 5.87 hits/s that is about 6.5 ms per
   second, roughly 0.65% of the GPU, against about 11% with no kernel running. So GPU
   capacity doesn't limit M6.
2. **But streaming saves little per job.** It can remove at most the post-stage-1
   dedupe plus e0 step: 2101 s on C188. A 1.36M-hit target at 5.87 hits/s is about 64 h
   of stage 1, so the most streaming can save is about 0.9% of time to best.poly. Showing
   a gain that small means showing that stage 1 slows by less than about 0.9%. That is
   below the noise from CPU contention unless the A/B runs are very careful. M6 stays
   worth doing only for its run-directory and resume design, which M4/M5 need anyway.
   Make streaming optional, not the default, unless that measurement is clean.
3. **The stage 1 host thread is the bottleneck in the idle gaps.** It is saturated
   while the GPU runs about 89% of the time. If the gaps are host work that the GPU
   waits on (between-batch processing, the found-array sync and readback, next-batch
   setup), then overlapping host work with GPU work could raise stage 1 throughput by up
   to about 11%. That is far more than streaming can save. It is an upper bound until a
   timeline shows what fills the gaps, and it also explains why stage 1 is sensitive to
   CPU contention.
4. Streaming sopt must not take CPU from that thread. s23_sopt runs 8 host threads for
   CADO stats and text. In-process, that work needs to stay off the stage 1 host
   thread's core and be bounded.

## Next measurements

- An `nsys` timeline of stage 1 on this machine, in a short run with the GPU otherwise
  idle (one coefficient of the C157, or a bounded `stage1_qmin`/`stage1_qmax` slice of a
  C19x), to see what the host does during the gaps. That needs a GPU window between the
  user's jobs.
- A repeat sample with the user's sievers running, to see how the gaps grow under CPU
  contention.

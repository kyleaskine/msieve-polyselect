# M7: sopt's descent, and whether occupancy speeds it up (2026-11-14/15)

The second M7 item (STANDALONE_PLAN.md, M7: the sopt LLL and descent phases). On the GPU,
sopt e0 is mostly the descent: on a 20,000-poly C188 sample it takes 10.7 s of 14.2 s
(prepare 0.43 s, LLL 1.63 s). Where does the descent's time go, and does a change that
leaves results bit-identical make it faster? **The descent is CADO's double-precision
skewness root finder (89% of the stall samples, against 0.3% for the `Int<128>` alpha
discriminant that CLAUDE.md suspected). Running more warps doesn't help: throughput
levels off at the default 12,288 workers, and a launch bound giving 20% more workers left
the descent unchanged. With results kept bit-identical there is no lever left. Any
further gain needs less FP64 work, which changes results.**

## Conditions

- RTX 5070 (sm_120), CUDA 13.5, WSL2. The profile ran on 2026-11-14 with the GPU free.
  The timings ran on 2026-11-15 from 00:41, with the user's msieve matrix build
  (`-nc1 -nc2 ... all_matbuild=1`, which the user said stops before linear algebra and
  doesn't use the GPU), `ecm -pp1` and eight `opn_benchmark.py` workers running; the
  1-minute load was 7–20. Each GPU run waited for `tests/gpu_free.sh`, with that one
  msieve PID left out of its linear-algebra check (`GPU_FREE_IGNORE_PIDS`).
- Input: `build/m7/sopt/e0_20k.ms`, the first 20,000 of the C188 e0 inputs
  (`fixtures/large/c188`), with 193,295 descent candidates (9.7 a poly). Every output
  was compared with CADO's (`want`, cut from the golden) and was identical.

## Where the descent's time goes

`ncu --set basic` on a `-lineinfo` build, on one descent launch (`phase_kernel<3>`, 384
blocks of 32 threads, 803 ms): `stalls.txt`.

- **The FP64 root finder is 89% of the stall samples** (`src/core/dpoly.h`: CADO's
  `dp_falseposition` and `dp_eval` Horner steps, called by `L2_skewness_d`). The
  fixed-width integers (`mpint.h`) are 8%, the norms 1.7%, the `Int<128>` alpha
  discriminant (`alpha_proj.h`) 0.3%. Converting the discriminant to `SzInt`, the M7
  candidate in CLAUDE.md, could save at most 0.3%.
- 255 registers a thread, 8 blocks of 32 a SM: 16.7% theoretical occupancy (15.5%
  achieved). Stall reasons: short scoreboard 78%, wait 9%, long scoreboard 9%; math pipe
  throttle 0.1%. The FP64 unit is busy 7.4% of the time on average, 61% on the busiest
  SM. Which unit is the limit isn't settled from this profile.
- False position iterates until the bracket closes at full precision, so any change to
  the intermediate roots (the derivatives' cascade) can change the last ulp of the
  skewness and so the results. Only scheduling and occupancy leave them bit-identical.

## Occupancy

### Launch bounds (`runs_minb.txt`, `minb_ab.sh`)

Four builds, each with a temporary patch to `src/sopt/sopt_gpu.cu`: `phase_kernel` given
`__launch_bounds__(32, PH == PH_DESCENT ? K : 1)` for K = 1, 12, 16 and 24
(`build/minbK`; 255, 168, 128 and 80 registers in the descent). The patch was then
reverted; the tree builds without it. Five rounds, the builds' order rotating:

| K | registers | workers | descent s, mean of 5 (range) | wall s, mean of 5 |
|---:|---:|---:|---:|---:|
| 1 | 255 | 12,288 (occupancy) | 10.68 (10.57–10.76) | 14.76 |
| 12 | 168 | 14,784 (scratch) | 10.65 (10.60–10.72) | 14.77 |
| 16 | 128 | 14,784 (scratch) | 10.67 (10.52–10.77) | 14.69 |
| 24 | 80 | 14,784 (scratch) | 10.78 (10.64–10.90) | 14.71 |

The workers are capped by occupancy or by the scratch memory (half the free VRAM, 223 KB
each), whichever is lower. So K = 12, 16 and 24 all run 14,784 workers, 20% more than
K = 1, and the descent took the same time in all four.

### Fewer workers (`workers.txt`)

The same build at a quarter and half the workers (`-scratch 0.1` and `0.2`), one run
each:

| workers | descent s | candidates/s | gain from the step before |
|---:|---:|---:|---:|
| 2,944 | 23.08 | 8,400 | |
| 5,920 | 13.55 | 14,300 | 1.70× for 2.0× the workers |
| 12,288 | 10.68 | 18,100 | 1.27× for 2.1× |
| 14,784 (K = 12) | 10.65 | 18,100 | 1.00× for 1.2× |

Each step up in workers adds less throughput, and nothing past the default. So the SMs
are near a throughput limit at 8 warps a SM, and more resident warps can't speed the
descent. This is what msieve-s found for stage 1's transform kernel too
(`POLYSELECT_OPTIMIZATION_NOTES.md`, T3).

## What it means

- No bit-identical change to the descent is worth making: not adopted; the source is
  unchanged.
- The descent's remaining lever is doing less FP64 work: a cheaper skewness estimate, a
  looser stopping test, or FP32 bracketing before an FP64 polish. Each changes results,
  so it is a measured item under the ground rules (exp_E over the c146 and C188 sets,
  test sieving as the judge). On a large job sopt is about 1/50 of the time to
  best.poly, so its value is mostly in making streaming cheaper (STANDALONE_PLAN.md,
  "After M7").

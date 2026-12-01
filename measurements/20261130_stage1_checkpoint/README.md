# Stage 1 partial checkpoint validation

The isolated build and all GPU checks used the RTX 5070 on November 30.
The selector checked GPU availability before each invocation. The source
and build-flag hash was
`0adb415e8f6f4086a72980ea11cebfbfe5d4941da7d8ae493b53261b28afd3b6`.
The executable installed at `build/polyselect` after the checks has that
same source hash and is byte-identical to the isolated executable.

## Recovery results

- **C125, full selector.** The 200,000-entry batch fixture forced enough batches
  to interrupt inside the first coefficient. One run was killed after the
  eighth checkpoint committed. A second was killed partway through its ninth
  write. Both restarted with batch 8's 256 of 326 special-q roots and one
  saved polynomial. The torn write dropped 59 bytes. The restart changed from
  two lanes to one. The hit logs, e0 stream, effort-50 output, winner, and
  finalists matched the uninterrupted GPU run byte for byte.
- **C194, wide special-q.** At a_d=60060 and q from 12,884,901,888 to
  12,886,901,888, the two-lane restart recovered batch 384, with 19,584 of
  50,900 special-q roots and 26 saved polynomials. All 72 final hits and the
  completed hit log matched the uninterrupted GPU run byte for byte.

The prior CPU validation passed 11 host tests, 43 standalone stage-1 crash
trials, and 65 integrated-run crash trials. The integrated tests include
zero-hit checkpoints, torn writes, and a stale journal after the full
coefficient committed. [CPU notes](../../runs/stage1-checkpoint-dev/CHECKPOINTS.md) · [GPU suite log](../../runs/stage1-checkpoint-dev/build/checkpoint-gpu/suite.log)

## Write cost at the default interval

Five matched pairs used C194 at a_d=60060 and q from 100M to 110M. Each
pair ran the same search with writes disabled and at the 4,096-batch
default, alternating which arm ran first. Each default-interval run
wrote two checkpoints. Stage 1 wall times came from the coefficient
logs. All ten runs produced the same 631 hits.

| Checkpoint interval | Median stage 1 wall | Range |
|---|---:|---:|
| Disabled | 31.9 s | 31.9–32.1 s |
| 4,096 batches | 32.0 s | 31.7–32.4 s |

The paired median difference was +0.1 s and the five differences ranged
from −0.3 to +0.5 s. This measures two writes on a single GPU coefficient
slice. [Raw timings](gpu-cost.tsv)

The isolated runner and raw GPU logs are under `runs/stage1-checkpoint-dev`.
The runner uses the 200,000-entry settings created by
`WORK=build/crash_checkpoint_final sh tests/crash_run.sh` in that isolated
tree. The isolated `build/` retains 176 MiB of generated files, including
the tested binary, the prior root executable, and raw test logs. The
measurement run left those files intact. The main repository's final disk
sizes were 735 MiB in `build` and 14 GiB in `runs`.

## Resume validation follow-up

The results above are for the original `P1` journal. The source follow-up
writes `P2`, which records the effective special-q and progression ranges
and the cumulative replay counts. Resume checks the ranges and recounts
the special-q roots before running any collision batches. A pending `P2`
journal requires the same build and stage 1 settings. Pending `P1`
journals use their original executable. A binary identical to the one
used by AS2484 is under `runs/stage1-checkpoint-dev/build/polyselect`.
Moving a pending journal aside restarts only the unfinished coefficient.

Periodic checkpoint notices and restored replay counts go to
`logs/stage1.log`. Torn-tail notices also appear in the run's console output.

The isolated `P2` build
`090d127ce97d0e9116e82532faa1f2db8ec7f27f5f1e5539d88069dbb09c699b`
passed the standalone source check, all 11 host tests, 43 stage 1 crash
trials, and 65 integrated crash trials. The executable refused an unfinished
`P1` journal with exit status 1 and preserved its bytes. The original
executable resumed it and matched an uninterrupted `P2` run. After a full
coefficient commit, the `P2` executable cleared a stale `P1` journal and
reproduced the same hits. [Host build and test log](../../runs/stage1-checkpoint-review/build.log) · [Stage 1 crash log](../../runs/stage1-checkpoint-review/crash-stage1.log) · [Integrated crash log](../../runs/stage1-checkpoint-review/crash-run.log) · [P1 compatibility log](../../runs/stage1-checkpoint-review/check-legacy.log)

On the RTX 5070, the `P2` build repeated both C125 restart cases. The
committed and torn checkpoints recovered the same 256 of 326 special-q
roots and one saved polynomial. The torn write dropped 74 bytes. Both
resumed runs reproduced the uninterrupted hits, e0 stream, effort-50
output, winner, and finalists byte for byte. The C194 wide-q restart
recovered batch 384 and reproduced all 72 final hits. The write-cost
measurements above are for `P1`. The installed `build/polyselect` still
matches the original executable. [P2 GPU log](../../runs/stage1-checkpoint-review/gpu.xQxZuO/suite.log)

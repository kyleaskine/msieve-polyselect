# Replaying C206 and C217

December 12, 2026. Three runs on saved hits. All three inputs contain the archived winning hit. The question is whether the remaining search still chooses it, or finds something better, when it fills the open slots with different candidates.

| Replay in queue order | Unique hits for effort zero | Original top 1,000 present | Parents present out of 300 | Depth families present out of 16 |
| --- | ---: | ---: | ---: | ---: |
| C206, Q ≤ 0.001 | 27,076 of 2,283,006 | 616 | 214 | 16 |
| C217, Q ≤ 0.001 | 25,821 of 2,199,358 | 583 | 219 | 16 |
| C206, first six coefficients, all Q | 1,814,285 of 2,283,006 | 825 | 258 | 11 |

These are input counts computed from the archives. Both filtered runs start after stage 1. They test an early preview of size optimization, with full budgets for the later stages. Generating the hits still costs the entire stage 1 search.

The third experiment isolates stopping early. It uses complete coefficient blocks through 2,162,160. The omitted seventh block cost 10.06 of 50.74 hours on the original RTX 5080. We chose this boundary after seeing the winner, so success here would not establish a stopping rule for a fresh input. Within a block the saved hits are sorted and give no discovery times.

## Completed replays

The RTX 5070 ran all three on December 12 from 16:43 to 18:31 EST. Each exported `best.poly` matched the original file byte for byte by SHA-256. The final scores stayed at 2,285,006,000 for C206 and 1,383,501,000 for C217. No new test sieves ran.

| Replay | Import and optimization | Winner e0 rank | Winner seed | Original depth families selected again |
| --- | ---: | ---: | ---: | ---: |
| C206 filtered | 30m 10s | 18 | 19 | 16/16 |
| C217 filtered | 24m 35s | 5 | 5 | 15/16 |
| C206 first six | 53m 17s | 15 | 20 | 11/16 |

The C217 filter retained all 16 original depth families as inputs, but reranking displaced one. On C206 the seventh coefficient used 19.8% of stage 1 time and changed five depth selections without improving the winner. This is one observed search extension with zero gain.

After verification, we compressed the original C206 hits and discarded the duplicate downloads, incomplete stream log, restart journals, replay inputs, import text and rankings, and GPU pools. The archived C206 counts and all three comparisons reproduced exactly. The `report` command uses retained checkpoints. Run the preparation step below to rebuild the replay inputs and use fresh run directories for a new GPU trial.

## Method

[prepare_replay.py](prepare_replay.py) checks the full SHA-256 of each source, deduplicates the sorted C206 records, and preserves the C217 import order. It reads `runs/c206_export/stage1/hits.ms.xz` and `runs/as4788_pool/import/hits.poly`. No C206 stream log is needed. The prepared inputs live under `runs/rotation_replay/`. Each has a JSON file with the source and prepared file hashes, counts and preparation wall time. The two C206 files share one preparation pass.

The queue calls `import` and `ropt` in fresh run directories with the original policy, lattice, q band and search settings. Both jobs use effort 50 on 1,000 inputs, 300 parents, 16 depth families and four Murphy searches. Every worker runs at nice 19. Sopt uses a 5 second slice. Ropt uses two workers, two threads each and `--launch 30`.

[replay.py](replay.py) checks settings, GPU logs and import counts before writing each `*.comparison.json`. It matches families by recovered raw coefficients across renumbered seeds. It reports overlap, the archived winner's path, exact polynomial and skew equality, and the percentage change in the winning lattice model score. Positive is better. The reference scores are 2,285,006,000 for C206 and 1,383,501,000 for C217. Test sieving would be needed to measure actual relation rates. Compare builds as well as scores. Archived times on other hardware and single runs are insufficient for a speed benchmark.

## Operation

From the project root, with the original run directories available and `build/polyselect` built, prepare the files once and test on CPU.

```sh
d=measurements/20261212_rotation_proxy
nice -n 19 python3 -B "$d/prepare_replay.py"
nice -n 19 python3 -B "$d/smoke_replay.py"
```

Both preparation passes produced identical pool hashes. The smoke test completed all three 12-hit samples through final scoring with reduced budgets on CPU. Tests with a dummy worker checked refusal during linear algebra and high GPU load, duplicate launch prevention, STOP and interruption on a new LA process.

Launch from the host where the LA processes and NVIDIA driver are visible. The lock allows one queue. The supervisor waits 60 seconds between gate attempts, runs one experiment at a time and exits after the third. Each import and ropt launch runs the full `tests/gpu_free.sh` check in the same command. Once running, the supervisor polls every three seconds for STOP or new LA, ignoring its own GPU utilization only during that check. A new LA interrupts the worker and the queue retries from available checkpoints after the full gate passes. An actual driver or validation error stops the queue.

```sh
python3 -B "$d/queue_replays.py" launch
python3 -B "$d/queue_replays.py" status
tail -f runs/rotation_replay/queue.log
```

To stop, run `touch runs/rotation_replay/STOP`. To resume, clear that file and launch again. Completed jobs are checked and skipped. The `report` subcommand regenerates comparisons for completed jobs on CPU.

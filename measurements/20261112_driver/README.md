# The M4 driver: wall time against the reference pipeline (2026-11-12)

## Question

`polyselect import` then `polyselect ropt` reproduce the reference pipeline's results
byte for byte (`make gate-driver`, the M4 gate). Is the whole run, start to `best.poly`,
no slower than `gpu_pipeline.py`'s?

## Conditions

- RTX 5070 (sm_120), CUDA 13.5 (the gate logs' build line), 16 cores, WSL2.
- The reference's production settings: `--params`, `--lattice` and `--qband` from each
  run's `settings.json`; 2 root-optimization workers with 2 threads each; 8 threads for
  sopt and for scoring. Everything of mine ran at `nice 19`. The GPU was idle at the
  start of each run (`tests/gpu_idle.sh`), and the gate checked from the logs that every
  sopt step and every search ran on it.
- **The gate runs** (`c188 gate`, `c194 gate`) were `make check-clean-env GPU=1
  GATE=driver`, from empty run directories, 13:00 to 14:51. Load was 16 to 20 during
  C188 (the user's `yafu -threads 12` and an `ecm`, both at nice 0) and 8 to 16 during
  C194. yafu uses no CUDA, so the GPU was only mine.
- **The development run** (`c188 dev`) was the same C188 run outside the clean
  environment. Its import ran at load about 3 (three CPU `ecm` jobs). Its ropt half ran
  later, at load 4 to 12.
- **The review runs** (`c188 review`, `c194 review`) repeated the gate after the code
  review's 15 fixes (source `abcf906e`, against `ac3ec643` for the gate runs), 18:11 to
  19:51, also from empty run directories (`clean_env_review.log`). They had the quietest
  CPU of all the runs. The load wasn't sampled during them. At the start, the only
  other job was the user's `ecm -pp1` on the CPU, and the load average a minute after
  the end was 2.5.
- **The reference** figures are from the reference runs themselves, not reruns
  (CLAUDE.md: msieve-s code runs only to regenerate goldens):
  - each step's recorded seconds (`fixtures/large/<run>/checkpoints`);
  - for breadth, depth and murphy, which ran as two batch processes at once, the phase
    walls of `measurements/20261111_ropt_gpu/README.md`;
  - the total is `pipeline_wall.json`.

  The plan records the C188 run as sharing the CPU with 12 GGNFS sievers and ecm. Its
  niceness is unknown, and the Python driver doesn't renice.
- Import steps report their own seconds. A ropt phase runs from the previous step's
  checkpoint record to its last one, taken from the records' mtimes (`phases.py`, from
  `*_checkpoints.tsv`). The totals are the gate script's `date` differences
  (`clean_env_gate.log`).

## Limits

This is not an A/B: CLAUDE.md asks for five interleaved pairs, and the reference was not
rerun. The loads were alike in size but not the same: yafu's 12 nice-0 threads against
12 sievers, with this program at nice 19. Each figure is one run. The large differences
(sopt e0, the import's host steps) are far outside the noise. The phase-level ones
within 15% are not.

## Results

Seconds of wall time (`python3 phases.py`; totals from the gate script):

| step | c188 ref | c188 dev | c188 gate | c188 review | c194 ref | c194 gate | c194 review |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw (read, dedupe) | 134 | 24 | 41 | 32 | 132 | 30 | 27 |
| sopt_e0 | 2110 | 1148 | 1241 | 1025 | 2283 | 1323 | 1123 |
| index_e0 | 175 | 18 | 35 | 17 | 203 | 34 | 18 |
| resopt | 70 | 42 | 43 | 42 | 75 | 53 | 49 |
| breadth | 668 | 609 | 794 | 595 | 666 | 804 | 607 |
| score_breadth | 83 | 50 | 217 | 48 | 79 | 207 | 49 |
| depth | 902 | 795 | 846 | 775 | 1002 | 957 | 869 |
| score_depth | 5 | 10 | 10 | 2 | 4 | 11 | 2 |
| murphy | 104 | 126 | 138 | 103 | 99 | 126 | 105 |
| final (3 score steps) | 17 | 18 | 18 | 10 | 16 | 12 | 10 |
| **total** | **4036** | **2863** | **3418** | **2663** | **4234** | **3594** | **2873** |

The gate's own lines: C188 import 1329 s, ropt 2089 s; C194 import 1398 s, ropt 2196 s.
The review's: C188 import 1082 s, ropt 1581 s; C194 import 1176 s, ropt 1697 s.

## What it means

- **The whole run is faster.** Under a load as heavy as the reference's, it took 15% less
  wall time on both runs (3418 against 4036 s, 3594 against 4234 s). On a quieter CPU
  it took 29% less (the C188 development run) and 32–34% less (the review runs, 2663 and
  2873 s). The gate's condition, no slower than the Python pipeline, holds, within the
  limits above.
- **The import is where it gains.**
  - sopt e0 takes 41–46% less time than s23_sopt's step under load, and 51% less on the
    quiet review runs: M2's size-aware LLL, and the printing that overlaps the GPU.
  - Reading, deduplicating and ranking take 76 s instead of 309 (C188 gate). That is C++
    in place of Python and sqlite, and no 1.3 GB of sorted copies.
- **Root optimization is faster on a quiet CPU, slower under contention.**
  - **Breadth and score_breadth:** with a quieter CPU, both beat the reference (595–609
    against 666–668 s; 48–50 against 79–83 s). In the gate runs they took 19–21% and
    2.6× longer. Their host work (the size model, refinement, MurphyE scoring) ran at
    nice 19 against yafu's 12 threads at nice 0.
  - **Depth** is GPU-bound and faster in every run.
  - **Murphy** was 21–33% slower in the three loaded runs (126–138 against 99–104 s).
    It was level on the quiet review runs (103 and 105 s against 104 and 99), so the
    gap follows CPU load. Murphy's host share (pattern search, 2 threads per job) is
    contended like breadth's. The review's changes (cancellation checks between stages
    and cells, the stack limit restored, GPU sessions closed after each phase) don't
    add or remove murphy work, so they are not the likely cause, though one run per
    condition can't rule them out.
- **Worth doing next** (M7 candidates, not M4 work): give the host-heavy steps (score
  steps, breadth's and murphy's host side) a priority or thread count suited to a shared
  machine.

# msieve-polyselect

A standalone GPU polynomial selector for GNFS, degree 5, in one executable. It runs
stage 1 (Kleinjung collision search), size optimization (sopt), seed selection, root
optimization (ropt), and scoring, and writes `best.poly`. It is being extracted from
`/home/kylea/msieve-s`, where today the work is spread over msieve, CADO-NFS, separate
CUDA tools and a Python driver.

Read these first:

- `STANDALONE_PLAN.md`: goals, definition of done, milestones and their parity gates,
  open questions, status log.
- `SOURCE_MAP.md`: what the current production pipeline does step by step, which files
  to port from msieve-s, every CADO call on the production path, what to leave behind,
  and the golden fixtures.

## Ground rules

- **Port first; exact parity is a tool, not a requirement.** Port the validated
  numerical code rather than re-deriving it, since a straight port is the fastest way
  to correct code, and keep the bit-exact checks it passes as regression tests. But the
  user decided (2026-11-09) that exact parity with CADO or msieve-s is not required:
  polynomial selection is a search, and the goal is a good polynomial, not CADO's exact
  steps. So a change may alter results (another LLL, a cheaper screen, a different
  tie-break) if it is deterministic and no worse in quality: for sopt the objective
  (full-precision exp_E) over the c146 and C188 sets, for ropt and scoring the final
  lattice score, and test sieving as the judge. Measure and report every result change.
- **msieve-s is the reference, not a dependency.** Building and running this project
  must not need msieve-s, CADO-NFS or Python. Parity tests compare against golden files.
  Small ones are committed under `fixtures/`; large ones are referenced by path and
  sha256. Running msieve-s code is only for regenerating a golden file. Treat its build
  outputs and `stage23_gpu/runs/` directories as read-only.
- **Goldens come only from this machine's CADO build.** Backups from the user's other
  machine were made with a newer CADO sopt, and about 10% of their sopt results differ.
- **Only the production path comes here.** Experimental options stay in msieve-s:
  residue classes, u-scan basins, alpha-screen and trace-cell. One moves here only after
  it wins a test sieve there.
- **No silent drops.** Any GPU path that can fail (overflow, recursion cap, non-finite
  value) needs an exact GMP host path in this tree. Any fixed-capacity buffer (stage 1's
  found array, the collision engine's buffers) must detect overflow and replay the work.
  Fallback and replay counts are logged. A result logged as partial still counts as a
  drop. One example is the reference's `partial_murphy_searches` (s23_ropt's exit 3):
  the port has no partial status. A device failure during a MurphyE stage redoes all its
  cells on the host. A cell left without a value (f not square-free, a zero MurphyE
  integral) is left out, and counted in the log.
- **Rankings go through a named ordering policy** (`STANDALONE_PLAN.md`, "Ordering
  policies"). `legacy-v1` reproduces the reference's text quantization and tie order.
  `canonical-v1` has no input-order dependence. Within a policy, the same input and
  config give byte-identical outputs regardless of thread count, launch size, batch
  boundaries or hit arrival order.
- **Floating point.** CADO's C files (`-std=c99`) are unfused. Its C++ files
  (`-std=c++20 -O3 -march=native`) are fused wherever g++ chose to, because g++
  contracts by default even in ISO C++ mode. On the production path that is
  `double_poly.cpp` (249 FMA instructions: Horner steps, false position) and
  `murphyE.cpp` (12). Before porting a CADO function, objdump its object file to find
  the fused operations. Then build with `-ffp-contract=off` / `--fmad=false` and call
  `fma()` explicitly at exactly those points. `include/host_log.h` in msieve-s
  reproduces the host's `log`.
- **Licence.** LGPL-2.1, because sopt, alpha and MurphyE are ported from CADO-NFS (as
  `msieve-s/stage23_gpu` already is). The msieve-derived stage 1 is public domain.
  Nothing GPL may come in: CADO's `utils/lll.c` is GPL by its header, so this project
  has its own integral LLL (`src/sopt/lll_integral.h`, written from Cohen's Algorithm
  2.6.7) in place of ports of it, and msieve-s's `lll_exact.h` (a port of lll.c) is not
  used. Check the licence header of anything ported.

## This tree

- `build/polyselect "$N" --show-settings` previews the digit-based defaults. Start or
  resume from the same directory with `sh tests/gpu_free.sh && build/polyselect "$N" > chosen.poly`.
  Edit `polyselect-defaults.json` for future jobs or pass `--defaults FILE`.
  [Usage and lattice assumptions](STANDALONE_PLAN.md#command-line-usability)
- `sh tools/bench_box.sh` benchmarks a GPU box (a new rented instance, after `make -j
  CUDA=<cc>`): three fixed stage 1 windows (C172, C193, C217), about 5 min on the 5070,
  each timed against the 5070 and its hit set checked against the 5070's
  (`measurements/20261212_bench_box/`). It gates each run with `tests/gpu_free.sh`.
- `make`, `make test` (host-only), `make test-gpu` (refuses while the GPU is busy),
  `make test-crash` (the crash tests of the driver, stage 1 and `polyselect run`, CPU,
  about 8 minutes), `make check-standalone`, `make check-fixtures`, `make
  check-clean-env [GPU=1] [GATE="driver stage1 run"]` (any of the three; `GATE=run` is
  the definition of done).
- Parity gates that need `fixtures/large` run outside `make test`: `make gate-scores
  [ROWS=N]`, `make gate-sopt [STEPS=...] [E0_ROWS=N] [SOPT_PATH=gpu]`, `make
  gate-ropt [STEPS=...] [RUNS=...] [SEEDS=N] [ROPT_PATH=cpu]` and `make gate-driver
  [RUNS=...]`, at nice 19. `SOPT_PATH=gpu` checks the GPU is idle before each step and
  fails if the run fell back to the CPU; gate-ropt and gate-driver run on the GPU and
  check the same way. gate-driver (import and ropt of the C188 and C194 inputs, about
  1.3 h of GPU each) uses `import --stock-sopt` for CADO parity and keeps its run
  directories in `build/gate_driver_stock`, so a rerun resumes them.
  `make gate-stage1 [STEPS="golden caps reference lanes wide nobound"]`
  runs stage 1 on the GPU against the msieve-s goldens in `fixtures/stage1/` (made by
  `tools/stage1_golden.sh`), with tiny capacities, against the CPU reference, on one
  and three lanes, with special-q above 2^32, and with `--no-q-bound` past the size
  formula's bound (no golden for the last two: Kleinjung's exact check on every
  admitted collision, and a CPU-reference window). `make
  gate-run [STEPS="stream batch nostream kills"]` runs `polyselect run --stream` on a
  bounded C194 search against the batch path and the default `polyselect run` (the e0
  after stage 1; streaming didn't pay, `measurements/20261114_run/`), and kills it
  during stage 1, the e0 stream and breadth (about 35 min of GPU).
- Layout so far: `src/core` (mpz, integer and double polynomials, CADO-format I/O,
  glibc's log for the device), `src/score` (alpha, norms, stats, rho, MurphyE, the
  cado_murphy scorer; `msieve_poly.cpp`, msieve SVN 839's analysis, public domain, for
  the aliquot tracker's skewopt number in best.poly's comment), `src/sopt` (size optimization: the exact GMP path
  `sopt_exact`, the fixed-width port from msieve-s in namespace `ps::dev`, its CPU and
  GPU batch drivers; `polyselect sopt` runs on the GPU by default, falls back to the
  CPU port if the GPU is unavailable, and stops if the device log check fails; `-cpu`
  and `-exact` otherwise), `src/ropt` (root optimization of one seed: sieve tables and
  blocks, the size model, refinement, pools, MurphyE refinement, the GPU kernels;
  `polyselect ropt-search`, s23_ropt's search mode, single or `-batch`), `src/policy`
  (legacy-v1 text rules), `src/driver` (subcommands; `polyselect import` and `polyselect
  ropt`, the reference driver's two halves, the latter's pipeline as a library in
  `pipeline.h`, whose best.poly opens with a two-line msieve-style comment (C<digits>,
  the window score and MurphyE, msieve's E at its best skew), and whose best.poly and
  finalists.poly are written as msieve reads them (skew right after n, f negated when its
  leading coefficient is negative; the other run files keep the polynomial as found), which `polyselect annotate`
  writes into runs exported before 2026-11-20, and which `gate-driver` skips; the run directory, its step checkpoints and the ordering policies,
  `rundir.h`; JSON with Python's dict order and `json.dumps` bytes, `json.h`; the
  reference driver's readers and row rules and the e0 ranking key, `pyformats.h`;
  `polyselect stage1`, `stage1_cmd.cpp` over `stage1_run.h`; the framed logs,
  `framelog.h`; `polyselect run`, `run_cmd.cpp`, with its e0 stream, `stream_e0.h`),
  `src/stage1` (GPU stage 1, ported from msieve and msieve-s: the
  prime sieve, root finder and progression factory, the a_d sequence, the
  per-coefficient search with its collision backend, the transform kernels
  and collision engine in `stage1_gpu.cu`, the cooperative selection pass in
  `filter_bloom.cu`, the exact host reference, and `hitlog.h`).
  A coefficient's batches run on lanes (`--lanes`, default 2): each lane has its own
  stream, buffers and thread, so one lane's syncs leave the GPU to the other. Under
  WSL2 a blocking sync spins a core in system time and leaves the GPU idle about 60 µs
  (`measurements/20261114_stage1_gaps/`). The engine is msieve-s's Gerbicz engine
  through its filter. The selection pass after it is, since 2026-12-22, the cooperative
  Bloom filter in `src/stage1/filter_bloom.cu` (its own `-rdc=true` translation unit, so
  that `cg::this_grid().sync()` costs `stage1_gpu.cu` no registers; the header says why).
  It is the default, and is used when the device supports cooperative launch and has the
  L2 to hold its 16 MiB `seen[]`; otherwise, and under `--packed-filter`, the pass is this
  project's packed slots, where each slot holds hash bits and the entry's index so the
  survivors give their collisions without rescanning the batch
  (`measurements/20261115_option_b/`, `measurements/20261222_filter_port/`). Both engines
  find the same collisions; `caps` in `make gate-stage1` checks that, and a lane that gives
  up the filter mid-run is counted as `filter fallbacks` in the coefficient's log line. An
  entry's special-q and p come from its position in the transform's layout (`trans.h`).
  That layout is also written into `entry_q_p`, `GpuBackend::begin_coefficient`'s table of
  each entry's p (group, then root, then p), `run_batch`'s per-group base, and
  `record_tid` in `filter_bloom.cu`, so a change to it must change all four -- and the
  last of those is the one on the default path. The CPU-reference step of `make
  gate-stage1` catches a mismatch.
  Special-q may pass msieve's 2^32 − 1 (only when `--qmax` asks:
  `measurements/20261115_wide_q/`). Below about C198 msieve's size formula stops q
  long before that (q_max = 2·norm^(10/3)/m0^(7/3), about 7e7 on a C148);
  `--no-q-bound` (opt-in, recorded in `stage1/settings.json`) makes an explicit
  `--qmax` absolute, past that bound too (`measurements/20261124_q_past_cap/`). q is 64-bit. q² and q's root mod q² keep their low
  words in msieve's 24-byte `SpecialQ` (`pp_lo`, `root_lo`) and their high words in a
  separate `SpecialQHi` array, which only a batch with a q of 2^32 or more has. Device
  code reads them through `s1_q_pp`/`s1_q_root` and q through `s1_gcd_q`. The kernels'
  `kWide = false` instances, which every batch below 2^32 runs, are msieve's code.
- The device LLL runs on `SzInt<L>` (`src/sopt/szint.h`, sign and size, GMP's layout),
  not the two's-complement `Int<L>` of `mpint.h`: every `Int<L>` operation walks all L
  limbs in local memory, and that made the LLL 11x slower on the GPU. New or rewritten
  wide arithmetic on the device should be size-aware. The one wide `Int<L>` user left is
  the descent's alpha discriminant (`alpha_proj.h`, `Int<128>`), ported unchanged from
  msieve-s. It is only 0.3% of the descent, which is 89% CADO's FP64 skewness root
  finder (`dpoly.h`), and more warps don't speed the descent up
  (`measurements/20261115_sopt_descent/`).
- Code that runs on the device lives in `ps::dev` or is `PS_HD`, and calls
  `matched_log::log`, which is the host's own log on the host and the verified glibc
  port on the device. The port's variant is set per .cu file, since device code is not
  linked across them (`filter_bloom.cu` is the one `-rdc=true` file, and its kernel takes
  no log): every .cu file whose kernels take a log (norms, sopt, ropt) must run
  `matched_log::check_device` itself, or those kernels trap. One deliberate exception: ropt's MurphyE kernel uses
  CUDA's `log`, as the reference's does. It sums with a tree reduction anyway, so GPU
  MurphyE agrees with the host's to the audit's 2e-10, not bitwise.
- The user makes all git commits. Don't run git commands that change the repository.
- Fixtures and their provenance: `fixtures/README.md`. Regenerate the reference
  record or refreeze with `tools/reference_env.py` and `tools/freeze_fixtures.py`.
  CADO reference values: `make -C tools/reference dumps` (writes `fixtures/numeric/` and
  verifies it against the goldens). Tools may use Python and CADO; nothing on the build
  or test path may.
- Measurements go in `measurements/<date>_<what>/` with a README: conditions, method,
  results and what they mean.

## Machine (WSL2, one RTX 5070, sm_120, CUDA 13.5)

- `/usr/local/cuda` points at CUDA 13.5 (since about 2026-11-11). CUDA 13.4 built the
  msieve-s reference tools and `stage1_core.ptx`, and is no longer installed. CUDA 12.8
  is also installed. GMP 6.3.0 is in `/usr/local`.
- **Check that the GPU is free in the same command as every GPU run,** and make the
  check stop the run: `sh tests/gpu_free.sh && <command>`. It refuses while CUDA linear
  algebra runs (msieve `-nc2`/`-nc3`, CADO bwc), then applies `tests/gpu_idle.sh`'s
  limits on utilization and memory. Printing `nvidia-smi` and running anyway is not a
  check. An msieve matrix build (`all_matbuild=1` or `only_matbuild=1`) is CPU only: it
  builds its matrices and stops, so gpu_free.sh doesn't count it (the user, 2026-11-24).
  That is msieve's own process only: a shell or wrapper whose command line holds the
  build may chain linear algebra after it, so it still counts, as does a `-ncr` line.
  `GPU_FREE_IGNORE_PIDS="pid"` leaves another process out of the linear-algebra check,
  only when the user has said that process won't reach the GPU.
  The user's `ecm_client.py` runs `ecm -gpu` unannounced. They may also have a live
  polyselect running (`pgrep -af msieve`) or sievers.
- Bound kernel launches. The existing tools do it two ways:
  - `s23_ropt -launch 30` caps each launch at about 2^30 cells, subject to minimum
    batching. It is a size, not a time (default 32).
  - `s23_sopt -slice 10` is a time slice in seconds.

  Windows TDR is 60 s, but long launches still lag the desktop. Run at most two
  concurrent GPU workers; four freeze the desktop even with short launches.
- Never `pkill -f` or `kill $(pgrep -f ...)`, because they hit the harness's shell
  wrappers. Use run_in_background with TaskStop, or the PID from `$!`.
- Never `find /`. Search inside the project, or use pkg-config or `dpkg -L`.
- Try new settings one run at a time, never with `xargs -P`. Nine parallel s23_ropt runs
  once OOM-crashed WSL. Keep long-run data in the project, not /tmp.
- Disk: clean up after yourself (the user, 2026-11-15).
  - Run directories meant to last go in `runs/` (git-ignored; `make clean` removes
    `build/`).
  - Work directories in `build/` (A/B runs, gate outputs, tries, profiles) are deleted
    once their measurement is written up, and large outputs that can be regenerated
    are trimmed, with what was deleted and how to rebuild it noted in the README.
  - End a measurement with `du -sh build runs`.
- Under WSL2, `steady_clock`/`CLOCK_MONOTONIC` runs 3–5% fast, so time benchmarks with
  the wall clock (`date`, `/usr/bin/time`). The first CUDA context can take 10+ s, so
  time kernels after it exists. A/B timing means at least five interleaved pairs.
- Never run polyselect concurrently with CUDA linear algebra (VRAM).
- ncu works (counters enabled in the Windows NVIDIA Control Panel). Use `--set basic` on
  sm_120.
- The CPU is often busy with the user's sievers. Stage 1's host thread is sensitive to
  CPU contention, so check hits/s before comparing anything per hour.

## Reference tree

- `/home/kylea/msieve-s`: the msieve fork, `stage23_gpu/` (GPU sopt/ropt tools),
  `stage23_bench/` (tools and data), and `scripts/gpu_pipeline.py` (the current driver).
  - Build msieve with `make CUDA=120 all`, running `make clean` first when switching
    compute capability.
  - Build the GPU tools with `make -C stage23_gpu s23_sopt s23_ropt CUDA=120`. They find
    CADO through `nfs_config.ini`.
- Design history, all in msieve-s:
  - `GPU_STAGE23_PLAN.md`: sopt/ropt design, known problems, results.
  - `ROPT_OPTIMIZATION_PLAN.md`
  - `POLYSELECT_OPTIMIZATION_NOTES.md`: stage 1 profiling and the Gerbicz engine.
  - `TWO_LEVEL_SCATTER_PLAN.md` and `FUSED_TRANS_SCATTER_PLAN.md`
- Test sieving (the judge of polynomial quality): `~/code/cuda-sieve/bench/testsieve.sh`.
  It stays external.
- Claude memory from msieve-s sessions is in `~/.claude/projects/-home-kylea-msieve-s/memory/`
  (index in `MEMORY.md`). Read the entries for an area before working on it, and check
  them against the code before relying on them.

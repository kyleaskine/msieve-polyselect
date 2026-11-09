# Standalone polynomial selection: plan

Written 2026-11-09 and revised the same day after a second review. It merges two
independent reviews of msieve-s (Claude and GPT), which agreed on the diagnosis and the
order of work. `SOURCE_MAP.md` holds the file-level details.

## Goal

One program owns the whole sequence:

    stage 1 hits → size optimization → seed selection → root optimization → scoring → best.poly

Its only dependencies are GMP, the CUDA toolkit and the compiler's OpenMP. No msieve, no
CADO-NFS, no shell scripts and no Python on the production path. Python may stay for tests
and analysis.

**Definition of done.** These steps are done in a clean environment where CADO,
msieve-s and Python are absent:
- Build the program.
- `polyselect run` turns an integer N, job parameters and a bounded stage 1 search into a
  valid scored `best.poly`.
- Killing it at any point and resuming gives byte-identical output.

**Byte-identical output** means `best.poly`, `finalists.poly` and a canonical subset of
`summary.json` (winner, finalists, scores, policy and counts). The rest of `summary.json`
and all of `report.txt` hold the run path, binary paths and settings, so they are not
compared.

## Why

- **Installation.** A working setup today needs msieve, a full CADO-NFS build, the
  stage23_gpu tools, Python, and the scripts that join them.
- **Stage 2/3 starts with a large batch.** In the C188 run of 2026-11-06 (1,563,110
  unique hits; `stage23_bench/data/gpu_pipeline/20261106_new_jobs.json`):

  | step | wall s |
  |---|---:|
  | dedupe the 1.6M-line `.ms` | 126 |
  | GPU sopt effort 0 on every hit, plus CADO stats | 1975 |
  | index, resopt effort 50 on top 1000 | 234 |
  | breadth ropt (300 seeds) and scoring | 665 |
  | depth ropt (16 families) and scoring | 920 |
  | Murphy replay and final validation | 116 |
  | **total** | **4036** |

  These times are contended: 12 GGNFS sievers and ecm were sharing the CPU. The source
  JSON is untracked in msieve-s (see M0).

  The 2101 s for dedupe plus sopt e0 is mostly computation, not file handoff:
  - About 1700 s is the sopt loop itself (LLL 759 s, descent 908 s). Streaming moves that
    GPU work into stage 1; it doesn't remove it. It saves time only to the extent stage 1
    leaves the GPU idle. A 2.4% slowdown of a 24-hour stage 1 costs all 2101 s.
  - About 400 s is dedupe, CADO's expected-stats computation, and text formatting and
    parsing. Dedupe and the stats are still needed in-process. Integration removes only
    serialization, parsing and some I/O, and how much that saves is to be measured, not
    assumed.

  The measure is **total time from start to best.poly** (open question 5).
- **Joining separate programs created a large driver.** Much of
  `scripts/gpu_pipeline.py` (1162 lines) exists only because programs are chained:
  frozen binaries, build manifests, capability probes, historical defaults for options.
  One binary with a built-in source hash replaces it.
- **Stage 1 loads code at runtime.** It loads `stage1_core.ptx` through the CUDA driver
  API, from the working directory, and `dlopen`s `cub/*_engine.so`
  (`common/util.c:541-576`). Its kernels launch through driver-API argument arrays, some
  with deprecated calls (`cuFuncSetBlockShape`, `cuLaunchGridAsync`). Compiling all of it
  as runtime-API kernels in one binary removes a class of path and compute-capability
  problems. It also makes structural kernel experiments cheaper, for example "Option B"
  in msieve-s `FUSED_TRANS_SCATTER_PLAN.md`.

**Kernel speedups still have to be shown.** The Gerbicz work found the stage 1 trans,
scatter and filter kernels at hard limits under every strategy tried. The port itself
should not be expected to be faster.

## Scope

In:
- Degree 5.
- Stage 1: GPU only, Gerbicz collision engine only.
- The production sopt and ropt path.
- MurphyE and the lattice band score.
- Checkpoint and resume.
- Importing existing msieve `.ms` and CADO-format raw polynomials. This stays important
  because stage 1 often runs on rented GPUs while stage 2/3 runs locally. It is one
  parser: `-nps` writes the same `n:`/`c5:`…/`Y1:`/`Y0:` key-value blocks as CADO.

Out:
- Line and lattice sieving, filtering, linear algebra, square root.
- CPU stage 1 and the CUB sort engine. They stay in msieve-s as references; the golden
  stage 1 set covers them.
- Degrees 4 and 6 (revisit for C220+).
- The experimental ropt options: residue classes, u-scan, alpha-screen, trace-cell.
- Test sieving, which stays external because it judges this program's output.

## Architecture

- **Build.** One `Makefile` (`CUDA ?= 120`). nvcc for `.cu`, g++ for host, `-lgmp`,
  OpenMP. One executable, `polyselect`, plus test binaries.
- **Layout.**

  | directory | contents |
  |---|---|
  | `src/core` | integers, polynomial type, I/O, exact transforms, resultant check |
  | `src/score` | norms, alpha, expected stats (exp_E), Dickman rho, MurphyE, lattice band score |
  | `src/sopt` | size optimization: LLL, translations, descent; device and exact host paths |
  | `src/ropt` | root sieve, size model, blocks/segments/pool, rerank, refinement, GPU MurphyE |
  | `src/stage1` | stage 1: roots, trans/sieve kernels, Gerbicz collision engine, `pol_expand` |
  | `src/driver` | subcommands, run directory, checkpoints, scheduling, logging |
  | `tests/` | test programs |
  | `fixtures/` | small goldens (committed); `fixtures/large/` (gitignored, sha256 manifest) |

- **Subcommands.**
  - `run`: everything.
  - `stage1`: stage 1 alone, which can also stream sopt e0.
  - `import`: take an existing `.ms`/raw file into a run directory.
  - `ropt`: seeds through to `best.poly`.
  - `sopt`, `score`: single tools, for tests and diagnostics.

### Ordering policies

Selection depends on rounding and tie order as well as on the numbers. The reference
ranks values parsed back from text. See `SOURCE_MAP.md` §1:
- exp_E is printed `%.2f`.
- Lattice band and MurphyE are printed `%.6e` (`cado_murphy.cpp:479`) and parsed at
  `gpu_pipeline.py:755`.

So each run records a named, versioned **ordering policy** in `config.json` and
`summary.json`, and every ranking goes through it.

- **`legacy-v1`** reproduces the reference exactly:
  - Scores are quantized as printed.
  - The top-1000 extract breaks exp_E ties by input order.
  - Seeds break ties by `msieve_ms_line()` text rebuilt from the resopt output, compared
    in byte order.
  - Score ranking is Python's stable sort on `-score`, in insertion order.
  - Every row is content-normalized (`normalize_row`) before scoring, with
    `source_content` kept.
  - Rows are deduplicated by the CADO polynomial text, which includes skew when present.
    Final configurations keep their skew as part of their identity.
  - Skew text is Python's float `repr`, and the `finalists.poly` header prints scores
    `%.12g`.

  It is used for imported inputs and for every parity gate in M1–M4.
- **`canonical-v1`** has the same quantization, but no input-order dependence:
  - The extract breaks ties by canonical raw-polynomial text.
  - The stage 1 target-count stop is decided at a_d boundaries in a_d order (below).

  It is used for streamed runs. Its gate is that a streamed run produces byte-identical
  output to a batch run over the same committed hits under the same policy.
- Later policies, such as full-precision exp_E, need test-sieve evidence and a new
  version name. They never silently change an existing one.

### Run directory and crash recovery

These are designed before M4, which sets the format, even though stage 1 arrives in M5.

- **Work unit.** One leading coefficient a_d. The config fixes the sequence (range and
  multiplier, or coeff list) and so gives every a_d a fixed position. IDs are therefore
  stable across resumes. A unit may later be split into special-q sub-ranges, with IDs
  (a_d, range) ordered within their a_d.
- **Hit log** (`hits.log`, append-only). Records are framed as magic, length, payload and
  CRC32.
  - The hits of a finished unit are canonically sorted and appended as **one block**,
    followed by a `DONE(a_d, count, digest)` record, then fsync.
  - Several units can be in flight, so blocks may be committed in any order.
- **Ordered publication.** Only the longest contiguous prefix of the configured sequence
  in which every unit has a `DONE` record is published. Counting, dedupe and sopt see
  only published units. A committed unit beyond a gap stays staged in the log until the
  gap fills. The frontier is recomputed from the log on open and never stored separately.
- **Opening the log.**
  - A torn or bad-CRC tail is truncated back to the last good record.
  - A bad record before the tail is treated as corruption and stops the run.
  - Hits without a matching `DONE` are discarded, and their unit is replayed from scratch.
    Replaying a whole unfinished coefficient is the first implementation; at C196, one
    a_d of 180180 took about 30 min.
- **No duplicates on replay.** Uncommitted hits are discarded, so replay cannot duplicate
  them.
  - Dedupe is by canonical polynomial text.
  - It runs in publication order (sequence position, then canonical order within the
    block), so which copy is kept is deterministic.
- **Target poly count.** It is evaluated while the published frontier advances.
  - After the first unit at which the published total reaches the target, a `STOP(a_d)`
    record is written and fsynced.
  - Later units are never published, even if already committed, and stay unpublished on
    resume.
  - The reference instead finishes in-flight coefficients, so its stopping point depends
    on scheduling.
- **Derived data.**
  - The e0 log (`e0.log`) is framed like the hit log. Each published unit gets its sopt
    results, in block order, followed by `E0_DONE(a_d, digest)`.
  - Every later step writes to temporary names, renames, then writes a checkpoint record
    with input digests, as the Python driver does.
- **Streaming (M6).**
  - `hits.log` is where the backlog lives. The sopt consumer reads published blocks
    through a cursor over the log, and the in-memory queue is only a read-ahead cache
    with a fixed memory budget. When sopt falls behind, the backlog simply stays on disk.
    Stage 1 is never blocked and nothing is dropped.
  - On resume, the consumer starts again at the first published unit without an
    `E0_DONE` record. A torn e0 block is truncated and redone. The cursor is never stored
    separately.
  - sopt runs on another stream with few host threads, because stage 1's host thread is
    starved by CPU contention.
  - Online top-`extract` selection uses `canonical-v1`.
- **Crash tests.**
  - Inject kills at each named commit point (`POLYSELECT_CRASH_AT=<point>`): after block
    write, before fsync, after `DONE`, after `STOP`, after `E0_DONE`, after rename,
    before checkpoint.
  - **Completion order.** A test mode completes units in reverse order, with a crash
    between completions. It must publish the same prefix, stop at the same unit and give
    byte-identical output.
  - Also run random `kill -9` tests.
  - Every resume must give byte-identical output.

## Milestones and gates

Each gate means the reference's output is reproduced exactly under `legacy-v1` against
the frozen reference environment (M0). "Same score" isn't enough. Record the result in
the status log below.

**M0: skeleton and reference freeze.**
- `git init`, Makefile, test runner (`make test` host-only, `make test-gpu`).
- Freeze the small goldens into `fixtures/`, and write the sha256 manifest for the large
  ones.
- **Reference environment manifest.** Record:
  - the msieve-s git revision plus a hash of `git diff` and the relevant untracked files
  - sha256 of the frozen executables, reusing the existing `*.provenance.json` and
    `cado_murphy.build.json`
  - compiler flags
  - versions of nvcc, gcc, glibc (its `log` matters), GMP, the CUDA driver and CADO
  - the exact commands, from the run directories' `*_command.json`
  - `~/cado-nfs` at `0574bc39` (2026-04-14), with an uncommitted change to
    `sieve/las-threads-work-data.cpp`. That is siever code and doesn't affect polyselect,
    but it is recorded.
  - `stage23_bench/data/gpu_pipeline/20261106_new_jobs.json`, the source of the timing
    table, which is untracked in msieve-s. Commit it there, or copy and hash it.

  Bit-exactness is defined against this named environment: WSL2, this machine, sm_120.
  Any other environment needs its own gate.
- **Generate the numerical dumps now**, before any porting: a one-off CADO-linked tool in
  msieve-s that dumps alpha, exp_E and MurphyE as `%a` hex doubles over fixed samples.
- **Clean-environment smoke test.** Build and run in a container or other environment
  without CADO, msieve-s or python3. A source scan (`make check-standalone`) supplements
  it but doesn't replace it.
- **Measure stage 1's spare GPU capacity** on a live run (open question 5). It decides how
  much M6 is worth.

**M1: polynomial core and scoring.**
- Parse and print the CADO and msieve formats.
- Exact rotation, translation and content division; the resultant check.
- L2 skewness and lognorm.
- Alpha:
  - CADO `get_alpha`, affine plus projective, primes up to `ALPHA_BOUND` = 2000.
  - `get_alpha_projective`, B = 100.
  - `expected_alpha`.
  - Extend msieve-s `include/alpha_proj.h`, which already ports Hanrot's `special_val0`,
    with an exact GMP host path past its recursion cap.
- Expected stats as `cado_poly_compute_expected_stats` prints them.
- Dickman rho, MurphyE and the `cado_murphy` modes the pipeline uses, with the same
  output formatting.
- The `legacy-v1` policy module.

Gate:
- The M0 dumps match as doubles.
- The e0 stats lines for a fixed C188 sample match CADO's text exactly.
- `scores/*.tsv` of the C188 and C194 runs are reproduced from their `scores/*.poly`
  inputs.

**M2: size optimization.**
- Port the `__host__ __device__` sopt headers and the batch loop of `tools/s23_sopt.cu`.
- Build a **complete GMP host fallback** that replaces `cio_cado_sopt`. Wider
  fixed-width integers would cover only overflow, not recursion or loop caps, dependent
  LLL bases or non-finite values, so this is budgeted whatever open question 1 finds.

Gate:
- c146 acceptance identical to CADO. The fixture holds 13,000 effort-0 references and
  3,000 effort-50 references (the `top` set; `make accept-* EFFORT=50 SET=top`).
- More effort-50 references: each run directory's `pipeline/resopt_output.txt` (1000
  polys at effort 50 for C188, likewise C194) must also match.
- C188 sopt e0 over the full 1.56M input identical to that run's
  `preprocess/cado_sopt_unsorted.txt`.
- The four known fallback polys come out identical to CADO.
- **Forced fallback.** Every `SOPT_FAIL` cause, forced with small test caps, a test-only
  switch, or the host-`log` mismatch path, produces CADO-identical output through the GMP
  path.

**M3: root optimization, production path.**
- Port the search, rerank, refine and Murphy path of `tools/s23_ropt.cu` and its headers.
- Replace `cio_alpha_rot` and `murphy_rank.cpp`'s CADO calls, using the M1 code.

Gate:
- For the C188 and C194 seeds, the breadth, depth and murphy phase outputs are identical
  to those run directories' outputs, including content-derived seeds (`_dN`).
- Parity compares like with like. The GPU MurphyE audit (`-murphy-check`) is not
  bit-exact: it allows 1e-10 absolute error in alpha (`murphy_cuda.h:88-98`) and 2e-10
  relative error in the integral (`murphy_cuda.h:107`). So the new GPU path matches the
  reference GPU path, and the choice of which cells fall back to the host must not depend
  on batch composition.
- Byte-identical output across GPU and host evaluation is not claimed unless it is
  validated separately.
- **Partial MurphyE.** When some MurphyE cells fail, s23_ropt exports the rest and exits 3
  (`s23_ropt.cu:1680`). The reference murphy phase accepts that (`gpu_pipeline.py:584`
  batched, `:694` unbatched), keeps the valid cells and lists the failure in
  `summary.json` under `partial_murphy_searches`. That is a logged drop. The port evaluates the failed
  cells on the exact host path instead. Neither C188 nor C194 had one, so parity is
  unaffected, but the path needs a forced-failure test.

**M4: driver; first usable release.**
- Reimplement the production sequence in C++ (the steps in `SOURCE_MAP.md`), using the
  run-directory format and step checkpoints above.

Gate:
- From the C188 and C194 input files, `polyselect import` then `polyselect ropt` gives
  byte-identical `results/best.poly`, `finalists.poly` and canonical `summary.json`
  subset under `legacy-v1`.
- This is run in the clean environment.
- Crash tests at every step-checkpoint commit point.
- Wall time is no worse than the Python pipeline under the same conditions. The C188
  baseline ran alongside 12 GGNFS sievers and ecm, so either reproduce that load or
  rerun the Python pipeline on a quiet machine.
- From here the program replaces CADO and the driver, fed by stock msieve stage 1.

**M5: stage 1.**
- Port the GPU stage 1 and the Gerbicz engine to runtime-API kernels in the same binary.
- Replace `msieve_obj`, logging, savefile and threading with our own small equivalents.
- Keep the useful controls: a_d range, coeff list, target poly count (deterministic, as
  above), soft stop on Ctrl-C, launch slicing.
- Write `hits.log` blocks.
- **No capacity drops.** The reference counts found-array saturation but then clamps to
  `FOUND_ARRAY_SIZE - 1` (`stage1_sieve_gpu.c:699-704`), silently dropping hits. The port
  detects saturation and replays that batch with a larger buffer, or splits it in a way
  that keeps the search identical. The same applies to every capacity in the collision
  engine: candidate and value-match buffers, the hash table, the match arena.

Gate:
- Regenerate the coeff 420 golden with current msieve-s first. The May md5 in
  `POLYSELECT_OPTIMIZATION_NOTES.md` predates later stage 1 changes, and its file
  `profiling/msieve.gerbicz.dat.ms` no longer exists. The C157's N comes from msieve-s
  git history (`SOURCE_MAP.md` §5).
- The canonically sorted hit set is identical.
- A bounded fixed-work slice on a C19x also matches, using msieve-s's
  `stage1_qmin`/`stage1_qmax`/`stage1_aprog` audit controls.
- **Forced saturation.** Test builds with tiny capacities produce the same hit sets as
  the normal build, because normal goldens may never saturate.
- Hits/s within noise of msieve over at least five interleaved A/B pairs.
- Kill tests during stage 1, at block-write, fsync and `DONE`.

**M6: streaming; definition of done.**
- Stream dedupe and sopt e0 from committed a_d blocks under `canonical-v1`.
- Keep the top-`extract` pool online, then run resopt, seeds and ropt.

Gate:
- The definition of done.
- Streamed and batch outputs are byte-identical under `canonical-v1`.
- Commit-point and random `kill -9` resumes are byte-identical.
- **Measure:** stage 1 duration, queue drain time after stage 1, and total time to
  best.poly. Compare against the same binary run sequentially (stage 1, then import and
  ropt). Use `canonical-v1` in **both** arms; import otherwise defaults to `legacy-v1`.
  Streaming is the default only if total time improves beyond noise; otherwise it stays
  optional.
- Separately, measure what the ~400 s non-sopt category costs in-process: dedupe, stats,
  formatting and I/O.

**M7: kernel and pipeline work**, measured against M6. Candidates:
- Stage 1 Option B: drop `gpu_root_array` and keep values in `bucket_storage`.
- Sharing the GPU across stages.
- ropt breadth and depth (1585 s, now the largest stage 2/3 cost).
- The sopt LLL and descent phases (1667 s on C188). A cheaper e0 screen could choose the
  top 1000 out of 1.56M, but it changes selection, so it needs a new policy version and
  test sieve evidence.

## Risks

- **Bit-exactness of alpha, exp_E and MurphyE, and the quantization around them.** A
  0.005 difference in exp_E changes the seeds. A one-ulp difference in a `%.6e`-printed
  score can reorder finalists. The ordering policies above confine this to named,
  testable rules.
- **Hidden coupling in stage 1:** `msieve_obj` flags, the signal soft stop, `coeff_list.txt`,
  `num_polys`, the provenance sidecars used by the AS660 corpus.
- **Scope creep from the experimental options.** Keep them in msieve-s.
- **Fixture size.** The C188 run directory has a 686 MB input and a 1.7 GB sopt output.
  Reference these by path and sha256; commit only samples. Copy what the gates need into
  `fixtures/large/` before msieve-s run directories are moved or cleaned.
- **Host `log` and rounding.** s23_sopt checks that the host's `log` matches what
  `host_log.h` reproduces, and if it doesn't, sends every poly to CADO. The GMP fallback
  covers that case, and the M0 manifest records glibc.
- **Streaming may not pay.** See Why and M6. The M0 measurement says early how much is at
  stake.

## Open questions

1. **What triggers `SOPT_FAIL` on the four known polys?** These are C188 sopt e0 input
   indices 423956, 816790 and 829261, and C180 index 1040095, all logged "port flagged
   it". `include/sopt.h:37` lists the possible causes. Instrument it in M2. It's
   diagnostic only, because the GMP fallback is budgeted anyway.
2. **Should a later policy use full-precision exp_E and scores?** That needs test sieve
   evidence.
3. **Are stage 1 provenance sidecars (`*.jsonl.zst`) needed** for future corpus studies,
   or is the hit log enough?
4. **Which compute capabilities should be embedded?** sm_120 covers the local 5070 and
   rented 5090s.
5. **How much GPU does stage 1 leave idle?** Sample `nvidia-smi` utilization and run an
   nsys timeline on a live production stage 1. The trans kernel showed GPU utilization in
   the low to mid 80s (%) in May. It needs re-measuring on the current code.
6. **Where will stage 1 usually run, rented or local?** On rented GPUs, streaming sopt
   spends rented time. Keep stage 1 and stage 2/3 separable regardless.

## Status log

| date | milestone | result |
|---|---|---|
| 2026-11-09 | plan | written; directory empty |
| 2026-11-09 | plan | revised after GPT review: ordering policies, crash-recovery spec, stage 1 capacity gate, full GMP fallback, reference freeze, streaming judged by total time |
| 2026-11-09 | plan | second GPT review: ordered publication of a contiguous prefix plus `STOP` record, `hits.log` as the backlog store with `E0_DONE` recovery, the ~400 s treated as a measured category, c146 counts (13,000 e0 / 3,000 e50), Murphy audit tolerances. Ready for M0 |
| 2026-11-09 | plan | review by a Claude session in this directory, all points confirmed against msieve-s: engine `dlopen` is in `common/util.c`, the driver-API count, msieve arithmetic is four `mp_*_1` helpers, the production `cio_alpha_rot` path is via `rs_exact_cell`, lattice/qband are per job. `legacy-v1` additions: `normalize_row`, Python skew `repr`, seed tie text, resopt on raw inputs, `score_top`, finalists and proposal details. Also added: the partial-MurphyE drop, the output-identity scope, the contended timing baseline, M0 manifest items |
| 2026-11-09 | plan | C157 N recovered from msieve-s `3e8ee4e:worktodo.ini` and kept for the coeff 420 golden. Line references fixed: proposals at `gpu_pipeline.py:805`; partial MurphyE is exit 3 on the batched production path (`:584`). From here, sessions in this directory drive the project |

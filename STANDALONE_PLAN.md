# Standalone polynomial selection: plan

Written 2026-11-09 and revised the same day after a second review. It merges two
independent reviews of msieve-s (Claude and GPT), which agreed on the diagnosis and the
order of work. `SOURCE_MAP.md` holds the file-level details.

For the next stage 1 implementation and review, start with the [December 8 handoff](#stage-1-implementation-handoff).

## Goal

One program owns the whole sequence:

    stage 1 hits → size optimization → seed selection → root optimization → scoring → best.poly

The longer-term goal is a selector that a YAFU/CADO-style factoring driver can call.
The driver supplies the sieving job and starts collecting relations when the selector
hands it a validated polynomial. M8 uses the expected time to reach that job's relation
target to decide how much further selection is worth.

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
  (a_d, range) ordered within their a_d. On real jobs a unit is hours: the C207 backup's
  hits came from 6 coefficients, about 7.5 h each at its live hit rate. After a hard stop
  stage 1 can resume from the last validated batch checkpoint inside the coefficient.
  Publication, the e0 stream and `num_polys` still act at unit ends. M8 needs a finer
  publication unit to act more often. [Checkpoint results](measurements/20261130_stage1_checkpoint/README.md)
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
  - Hits without a matching `DONE` are discarded from the hit log. The separate
    `stage1/in-progress.log` restores the unfinished coefficient's validated prefix
    when available. With no saved prefix the coefficient restarts from its beginning.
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

Gates as first written required the reference's output reproduced exactly under
`legacy-v1` against the frozen reference environment (M0). **Changed 2026-11-09 (the
user):** exact parity is not required. Exact checks that pass stay as regression
tests, since they catch unintended changes cheaply. A gate that can't or shouldn't be
exact is met by quality instead: deterministic output that is no worse than the
reference on the relevant objective (sopt's full-precision exp_E; the final lattice
score for ropt and the driver), with test sieving as the judge for anything that
changes the final polynomial. Each milestone's gate below is to be read that way, and
revised when that milestone is reached. Record results in the status log below.

**M0: skeleton and reference freeze.**
- Repository (the user makes the commits), Makefile, test runner (`make test` host-only,
  `make test-gpu`).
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
- **Generate the numerical dumps now**, before any porting: a one-off CADO-linked tool
  that dumps alpha, exp_E and MurphyE as `%a` hex doubles over fixed samples. It lives
  in this tree under `tools/reference/`, outside the build and test path, so msieve-s
  stays untouched and the tool is versioned with the goldens it made.
- **Clean-environment smoke test.** Build and run in an environment without CADO,
  msieve-s or python3. `make check-clean-env` (`GPU=1` for the GPU tests) builds a copy
  of the tree in a user and mount namespace that empties `~/msieve-s` and `~/cado-nfs`
  and masks every python3 binary. Docker isn't usable here: the user can't reach its
  socket, and the NVIDIA container toolkit isn't installed. A source scan
  (`make check-standalone`) supplements it but doesn't replace it.
- **Measure stage 1's spare GPU capacity** on a live run (open question 5). It decides how
  much M6 is worth. Done 2026-11-09 by passive sampling; the nsys timeline is still to do.

**M1: polynomial core and scoring.**
- Parse and print the CADO and msieve formats. In this fork msieve's `-nps` output is
  the same key-value format as CADO's, so one reader covers both
  (`read_poly_block`, with a strict mode and a CADO `cado_poly_set_plist` mode). The
  one-line `.ms` format is only written (`msieve_ms_line`), never read, on the
  production path.
- Exact rotation, translation and content division; the resultant check.
- L2 skewness and lognorm.
- Alpha:
  - CADO `get_alpha`, affine plus projective, primes up to `ALPHA_BOUND` = 2000.
  - `get_alpha_projective` at **both** bounds. The stats line's "proj" is
    `get_alpha_projective(f, get_alpha_bound())`, B = 2000
    (`cado_poly_compute_stats`), and it reaches the seed tie-break text through
    `msieve_ms_line`. exp_E's rotation gain uses B = `ALPHA_BOUND_SMALL` = 100
    (`expected_rotation_gain`).
  - `expected_alpha`, `expected_growth` and `expected_rotation_gain`.
  - The exact GMP host path for all of it (`src/score/alpha.cpp`, CADO's own
    algorithm). Its recursion is bounded by log2 |disc|, so it never stops short on
    input CADO finishes; a zero discriminant is refused. Porting msieve-s
    `include/alpha_proj.h` (the device version, capped at depth 12) with this as its
    fallback belongs to M2, where sopt uses it.
- Expected stats as `cado_poly_compute_expected_stats` prints them.
- Dickman rho, MurphyE and the `cado_murphy` modes the pipeline uses, with the same
  output formatting.
- The `legacy-v1` policy module.

Gate:
- The M0 dumps (`fixtures/numeric/*.dump.tsv`) match bit for bit.
- The e0 stats lines for the C188 sample (`fixtures/numeric/c188_e0_sample.txt`) match
  CADO's text exactly, including "1 real root" in the singular.
- `scores/*.tsv` of the C188 and C194 runs are reproduced from their `scores/*.poly`
  inputs.

**M2: size optimization.**
- Port the `__host__ __device__` sopt headers and the batch loop of `tools/s23_sopt.cu`,
  including `include/alpha_proj.h` with `src/score/alpha.cpp` as the host path past
  its recursion cap.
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

Passed 2026-11-10 on the exact path, the CPU port and the GPU (status log); M2 done.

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
  `summary.json` under `partial_murphy_searches`. That is a logged drop. Reading the
  reference (2026-11-11): a cell whose GPU evaluation fails is already redone on the host
  there. So its "failed" cells are cells with no MurphyE value on the host either (f
  not square-free, a zero or nonfinite integral), plus one bookkeeping case (t plus the
  MurphyE translation overflowing a long). The port (done):
  - has no exit 3: such cells are left out and counted in the log;
  - prints the total translation exactly;
  - writes every cell with GMP, so the fixed-width `rs_written_poly` overflow skip is gone;
  - redoes the whole stage on the host after a device failure, so which cells ran where
    can't depend on the thread schedule;
  - covers this with a forced-failure test: a fake device fails part-way and the output
    equals the host job's (`test_ropt`).
  Neither C188 nor C194 had a failed cell, so parity is unaffected.

Work plan (2026-11-10, from reading `s23_ropt.cu` and its headers). The production path
is search mode with `-budget 3 -maxcells 2e11|6e12 -aw 1.3 -rerank 4096 -top 3 -refine
200 -maxlines 1000 -umax 20000 -launch 30 -refine-gpu`, `-pool-out` for breadth and
depth, and `-pool-in -murphy ... -murphy-gpu` for the murphy step; the pipeline runs
jobs through `-batch` manifests. Everything else in `s23_ropt.cu` stays in msieve-s
(window, `-cell`, `-plan`, `-band`, `-u-scan`, `-residue`, `-classes`, `-alpha-screen*`,
`-trace-cell`, `-exactskew`, `-oldsearch`, `-noproj`, `-check`, the strided sieve).
1. **Host core** in `src/ropt`: the sieve tables and their brute-force check
   (`rsieve.h`), blocks and their exact top-K (`rblock.h`, `rsegment.h`), the size model
   (`rsize.h`, on M2's `Int<16>`), written polynomials and exact cells (`rhost.h`, M1's
   alpha), pools (`rpool.h`, the same `S23_ROPT_POOL 1` format, so the fixture's depth
   pools replay), the refinement arithmetic (`rscreen.h`: Hanrot valuations from M2's
   `alpha_proj.h`), and `polyselect ropt` with a CPU sieve. Tests from msieve-s:
   `test_rsieve`, `test_rselect`, `test_rscreen`.
2. **GPU sieve and refinement** (scalar and four-cell kernels, `rs_screen_*`). Check:
   every C188 breadth search's pool, then its output, identical. The pool is the
   checkpoint between the sieve and the refinement.
   - The production refinement keeps the device's alpha (Hanrot's recursion, summed in
     prime order; not bitwise CADO's) and recomputes size on the host. The port runs that
     same arithmetic on the host for `-cpu`, so CPU and GPU outputs are identical; the
     reference's CPU path used CADO's alpha instead and differed in the last bits.
   - Device norms now take the verified log (M2), not CUDA's; the device size is
     replaced by the host's anyway, so outputs can't change through it.
3. **MurphyE refinement** (`-murphy`, host and GPU evaluator, M1's integral and
   `murphy_search.h`'s pattern search), replaying the fixture's depth pools. The GPU
   integral keeps CUDA's log and its reduction order, so it matches the reference GPU
   path, not the host one.
4. **Depth, C194, batch and gate:** depth is the same search at 6e12 cells; `-batch`
   runs jobs in one process with one CUDA session; `tests/gate_ropt.sh` compares
   breadth, depth and murphy outputs and pools for C188 and C194; a forced-failure test
   for MurphyE cells.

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

Work plan (2026-11-12, from reading `gpu_pipeline.py`, `polyfmt.py`, `content_seeds.py`,
`score_polys.py` and `final_scoring.py` at the hashes the C188 run recorded):
- **Two commands, the reference's two halves.** `polyselect import` is its `preprocess`:
  read the raw file, dedupe, sopt e0, rank (`src/driver/import_cmd.cpp`). `polyselect
  ropt` is its `pipeline`: top 1000, resopt, seeds, breadth, depth, murphy, final
  validation, export (`src/driver/pipeline_cmd.cpp`). What passes between them is the
  ranked e0 results, which is also what M6's streaming will produce. Import writes no
  `hits.log`: legacy-v1 needs the input order, and an imported file has no a_d units.
  The framed log arrives with stage 1 (M5), which has units.
- **Run directory and step checkpoints** (`src/driver/rundir.h`), the reference's
  `prepare_step`/`record_step`:
  - The commit protocol: outputs are written to `.partial` names and synced, then
    renamed in order; then `checkpoints/<step>.json` records the step's signature (its
    parameters and input digests) and each output's sha256.
  - A step whose record, signature and digests all hold is reused; otherwise it reruns.
  - An flock on `.lock` admits one process at a time.
  - `config.json` names the policy and the build. Resuming with another build needs
    `--allow-other-build`, since one binary replaces the reference's frozen executables;
    each such build is added to `config.json`'s `continued_by` list, and `summary.json`'s
    settings carry that record.
  - A murphy search's signature says where its MurphyE ran (GPU and host agree only to
    about 1e-15), so resuming with `--cpu` reruns those searches rather than mixing the
    two. Breadth and depth are bit-identical on either, so theirs don't.
  - `polyselect ropt` takes the import only if its records chain: sopt_e0 made from
    raw's output, index_e0 from sopt_e0's.
  - Crash points: `POLYSELECT_CRASH_AT=<step>:<point>`, with point one of
    before-rename, mid-rename, before-checkpoint or after-checkpoint.
- **Everything in process.**
  - sopt goes through M2's batch loop, now `src/driver/sopt_run.h`, shared with
    `polyselect sopt`.
  - Root optimization calls M3's `ropt_job` with the reference's argument lists, in
    `--workers` threads (default and maximum 2, as its two processes), each with its own
    GPU session. Each job's report and diagnostics go to its own log, as the
    reference's stderr did. When one job fails the other is cancelled at its next
    check, as the reference's SIGTERM did. The sessions close after each search phase,
    and the last one to close puts the context's stack limit back (sopt's too), so the
    CPU-only steps hold no device memory.
  - Scoring uses M1's scorer with the reference's argument lists, parsed by `polyselect
    score`'s own parser, and parses its table back as the reference did.
  - Without `--cpu`, an unusable GPU stops the run rather than falling back hours slower.
- **legacy-v1 rows are Python dicts.** The key order reaches `summary.json`, and it
  differs by a row's history (a murphy row gets `configuration` before `score`). So rows
  are ordered JSON objects with Python's dict semantics (`src/driver/json.h`, with
  `json.dumps(indent=2)` byte for byte), and the reference's readers and row rules are
  in `src/driver/pyformats.h`.
- **Where it differs from the reference**, none of it in a compared output:
  - No copy of the input: its path, size and sha256 are recorded, and a resume rereads
    that many bytes. Dedupe keys are the texts' SHA-256, not the texts in sqlite: about
    100 MB per million unique polynomials.
  - The sopt steps' outputs hold the pairs alone. The line naming the program, the path
    and the batch size (which free VRAM limits) goes to the step's log, so the output
    depends on the input only.
  - No sqlite index or sorted copies of the e0 and resopt outputs (1.3 GB on C188),
    only the ranking.
  - `summary.json` adds `"policy"`, and its `partial_murphy_searches` is always empty
    (M3: the port has no partial status).
  - `report.txt` names the policy.
  - Signatures name files relative to the run directory.
- **Tests and gate.**
  - `tests/test_driver.cpp` covers SHA-256, JSON against Python's bytes, the readers,
    row rules, content seeds against the C188 run's, and checkpoints.
  - `make test-crash` (`tests/crash_driver.sh`) runs a small C188-sample run on the CPU,
    killed at every commit point of every step and at seven fixed times. Each resumed
    run must leave the same files.
  - `make gate-driver` (`tests/gate_driver.sh`) runs import and ropt on the C188 and
    C194 inputs on the GPU, then compares the results, the canonical `summary.json`
    keys and every step's outputs with the reference.
  - `make check-clean-env GATE=driver` runs both in the clean environment, with
    `fixtures/large` mounted read-only.

Passed 2026-11-12 in the clean environment (status log); M4 done.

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
  engine: candidate and value-match buffers, the hash table, the match arena. (Those four
  were the engine as M7 shipped it. The engine after the filter has had no value buffer or
  match arena since M9, and the cooperative Bloom filter that became the default selection
  pass on 2026-12-22 has no bucket table or hash budget either; "No capacity drops" under
  "Stage 1 as built" below is the current list.)

Gate:
- The canonically sorted hit set for coeff 420 equals `fixtures/stage1/` (regenerated
  2026-11-09 with current msieve-s, identical to the May fingerprint; `SOURCE_MAP.md` §5).
  Stage 1 emits duplicate polys, so the comparison is of multisets.
- A bounded fixed-work slice on a C19x also matches, using msieve-s's
  `stage1_qmin`/`stage1_qmax`/`stage1_aprog` audit controls.
- **Forced saturation.** Test builds with tiny capacities produce the same hit sets as
  the normal build, because normal goldens may never saturate.
- Hits/s within noise of msieve over at least five interleaved A/B pairs.
- Kill tests during stage 1, at block-write, fsync and `DONE`.

Work plan (2026-11-13, from reading msieve-s's `gnfs/poly/stage1/`, `stage1_core_gpu/`,
`cub/collision_engine.cu`, `poly_param.c`, `stage2.c`'s `pol_expand`, `common/prime_sieve.c`
and `gnfs/ffpoly.c`):
- **The host side, ported exactly** (`src/stage1/`): msieve's prime sieve
  (`prime_sieve.h`), its root finder mod p (`ffroots.h`: Cantor–Zassenhaus with msieve's
  order of roots, which decides which roots a composite p keeps when it has more than
  are used), the progression factory (`factory.h`, `stage1_roots.c`), the a_d sieve, the
  per-coefficient bounds, `handle_collision` and `pol_expand` (`coeff.h`), and the
  per-coefficient search (`search.h`: `sieve_lattice_gpu_core`, `sieve_specialq`, the batch
  shape, `check_found_array`). msieve's quirks stay: a progression group under 50 entries
  isn't searched, a zero key is never a collision, the special-q never include 2, a
  begin that isn't a multiple sets the a_d sieve from GMP's inexact `divexact`, and with
  64-bit keys a small batch's offsets per progression lose their cap of 5.
- **Fused operations.** msieve builds with gcc `-O3 -march=native` in GNU C mode, which
  contracts multiply-adds. objdump finds 13 in `stage1_sieve_gpu.o`, 12 in
  `poly_param.o`, 3 in `poly_skew.o` and none in `stage1.o` or `stage1_roots.o`. Two decide
  anything: the hit admission test, `fma((double)offset * q, q, qroot)`, and the stage 1
  norm's interpolation, `fma(log(low), k, log(high) * j)`. The others read clocks, compute
  the ETA or print a log line. The port calls `fma()` at those two points.
- **The transform** (`trans.h`) is msieve's three kernels as `PS_HD` code, with msieve's PTX
  on the device and portable C with the same results on the host. The collision search
  is behind `CollisionBackend`: the GPU's (`stage1_gpu.cu`, the kernels and msieve-s's
  Gerbicz engine on the runtime API with the toolkit's CUB, no PTX file or `dlopen`), or
  the exact host reference, every pair of equal nonzero keys with the same special-q and
  coprime p. That is the engine's own definition: its filter never drops an equal pair.
- **The batch capacity is a setting.** msieve sizes batches from 30% of the card's
  memory divided by its GPU threads, capped at 50M 32-bit or 35M 64-bit entries, so on
  any card above about 3 GB with one thread the caps apply. A small batch gives each
  progression several offsets, so the hit set depends on the capacity; the run's settings
  fix it at those values instead of reading the card.
- **No capacity drops.** The found array (msieve clamps at 999 hits per batch), the
  candidate buffer and the value-match buffer (msieve exits) keep counting past their end,
  and the batch is redone with room for the full count. The bucket table grows and
  retries, as in msieve. The hash-table cap and the match arena change only speed. Each
  coefficient's log line counts every replay. `--test-caps` starts every capacity tiny.
  (Since M9 the engine after the filter has no value buffer or match arena: the packed
  slots, below.) Since 2026-12-22 the default selection pass is the cooperative Bloom
  filter (`src/stage1/filter_bloom.cu`), whose capacity story is different and narrower:
  pass 1's survivor buffers are sized to the batch's entry count, so they cannot overflow
  at all, and pass 2 bounds-checks its stores into the candidate arrays while its counter
  keeps counting, so the batch is redone exactly as above. It has no bucket table and no
  per-slot hash budget, so those two replays and the two hash counters do not exist on
  that path and read as zero; `--packed-filter` selects the older engine, which is also
  the fallback where a cooperative launch is impossible, and the run's log names whichever
  one actually ran.
- **(p1, p2) order.** The admission test computes q·p1·p2 in double, which rounds
  differently with p1 and p2 swapped, and which of a pair the GPU lists first is a race.
  The port puts the smaller first, so the hit set is deterministic. msieve's can differ
  only when a hit's ratio to the bound is within an ulp of 1.
- **The run directory.** `polyselect stage1` keeps `stage1/settings.json` (the a_d sequence,
  norm, audit window, batch capacity; a rerun resumes and may not change them),
  `stage1/hits.log` as designed above (`src/stage1/hitlog.h`), and on completion
  `stage1/hits.ms` (msieve's format, units in sequence order, each sorted) for `polyselect
  import`, and `stage1/summary.json`. One GPU worker runs the units in order. Ctrl-C once
  finishes the coefficient in progress; twice stops at the next batch. `--num-polys K`
  writes the STOP record at the first unit where the published polynomials reach K.
  That counts what `hits.ms` will hold; msieve's `num_polys` counts valid collisions,
  including any that stage 2's |c3| filter drops, so where the filter drops hits, the
  port stops at the same unit or a later one.
- **Left out:** the sort engine, the CPU stage 1, the special-q randomization (it needs
  more than 51 pieces of at most 50, so it never ran), the per-coefficient deadline
  (100 days), and the provenance sidecars (open question 3).
- **Tests and gate.** `tests/test_stage1.cpp` covers the prime sieve and root finder
  against brute force, C157's coefficient parameters against msieve's log, the a_d
  sequence against its rule, the hit log, and the host reference. `make test-crash` adds
  `tests/crash_stage1.sh`, a small CPU-reference run killed at each hit-log commit point,
  at the stop, with units completed in reverse order, by Ctrl-C and at fixed times.
  `make gate-stage1` (`tests/gate_stage1.sh`, GPU) compares the msieve-s goldens, the same
  with `--test-caps`, and the GPU against the CPU reference on slices that cover all
  three transform kernels. `tools/stage1_golden.sh` makes a golden from msieve-s.

Passed 2026-11-13 in the clean environment (status log); M5 done.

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

Work plan (2026-11-14, from M4's driver and M5's stage 1):
- **`polyselect run`**: one command and one run directory, under `canonical-v1`. It takes
  `polyselect stage1`'s settings and `polyselect ropt`'s, each fixed by the first run as
  those commands fix them. The order is stage 1, then the e0 stream, then `rank` (the
  top `--extract` by the stream's ranking, `pipeline/top_input.ms`), then the ropt
  pipeline from resopt to export, unchanged. The e0 stream runs after stage 1 by
  default, with the GPU and `--sopt-threads` host threads to itself, because streaming
  didn't pay (below). `--stream` runs it beside stage 1 with its sopt on the GPU,
  `--stream-cpu` with it on the CPU port, and `--no-stream` asks for the default; the
  results are the same each way, and a resume may switch. Exit status 0 done, 3
  interrupted (Ctrl-C), 1 a problem with the run, 2 the GPU or I/O.
- **`canonical-v1`** is `legacy-v1` with one change: the e0 ranking breaks exp_E ties by
  the raw polynomial's CADO text (`cado_poly_text` of the e0 pair's raw, bytewise), not
  by input order. Every other ranking already depends only on its inputs: seeds sort
  on (exp_E, msieve line) over `top_input.ms`, and score sorts are stable over the
  pipeline's own order. Dedupe keeps the first copy of identical texts, so which copy
  is kept doesn't matter. A canonical-v1 result is thus a function of the set of
  published polynomials. `polyselect import --policy canonical-v1` ranks that way, and
  `polyselect stage1 --policy` names the policy of a run directory it starts. ropt
  follows the run's policy.
- **The e0 stream** (`stream/e0.log`, framed like `hits.log`, the frame code shared).
  It takes published units in sequence order. Each unit's records are read from
  `hits.log` (the backlog stays on disk) and parsed as `polyselect import` parses
  `hits.ms`, then deduplicated against every earlier unit by their CADO text. The
  polynomials new to the run go through sopt e0, numbered from the run's count of
  unique polynomials so far, so the blocks joined are the import's `e0.txt` byte for
  byte. A unit commits as `E <idx> <a_d> <count> <first>` plus the pairs, then
  `F <idx> <a_d> <count> <sha256>`, then fsync. Units commit in order, because each
  one's dedupe depends on all before it. On open, a torn tail is truncated. The
  committed units must be a prefix of `hits.log`'s published ones with the same a_d and
  chained numbering; anything else is corruption. A resume rebuilds the dedupe set from
  `hits.log`'s first k units, checks each unit's count against its E block, and
  rebuilds the pool from the E blocks.
- **The pool**: the top `extract` by (exp_E as printed, raw text), parsed back from each
  committed block's text as `index_e0` parses `e0.txt`, with the same checks, so its
  values are the import's. Memory is O(extract). `rank` writes the pool's polynomials
  in rank order, as `select_inputs` would from the import's ranking.
- **Sharing the GPU** (`--stream`). The stream runs on its own thread with few host threads
  (`--stream-threads`, default 2). It uses one sopt GPU session for its lifetime, with a
  short launch slice (`--stream-slice`, default 0.25 s, against sopt's 10 s) so stage 1's
  kernels aren't held off for long. sopt's legacy-stream kernels don't serialize with
  stage 1's non-blocking stream. VRAM is the tight resource on a 12 GB card. sopt's
  64 KB stack is reserved across the context for every resident thread, about 4.7 GB on
  the 5070, and alone sopt also takes 2.7 GB of scratch and 1.5 GB of slots. So the
  stream asks for a quarter of the free VRAM for scratch and batches of at most 2048,
  leaving stage 1 room to grow its buffers. `--stream-cpu` runs the stream's sopt on the
  CPU port instead, with no VRAM. At C19x and larger hit rates (C208: 5.9 hits/s) two
  threads keep up. Both sessions close before root optimization.
- **Settings.** Both are checked before either is saved, so a first run refused for a
  stage 1 setting saves nothing. Then the search settings are saved, so a changed one
  stops a resume before stage 1 continues, and then stage 1's. A kill in the moment
  between the two saves leaves a run that needs the whole command again; after that,
  `--run-dir` alone resumes.
- **Ctrl-C** is handled through stage 1, the e0 and the rank step (exit 3); in root
  optimization it ends the process, as in `polyselect ropt`. A failed e0 stream stops
  stage 1 at its next batch.
- **Crash points:** stage 1's, then `e0:<torn | before-done | before-fsync | after-done>`
  at the n-th e0 unit (`POLYSELECT_CRASH_UNIT`), `rank`'s commit points, and the
  pipeline's. `tests/crash_run.sh` (CPU, the C125 of `crash_stage1.sh` with tiny ropt
  settings) kills at each of them, at fixed times, and with units completed in reverse
  order, and switches between streamed and not at some resumes. Each resume must leave
  the same results, `hits.log` and `e0.log`. It also checks the streamed run against
  `stage1`, `import --policy canonical-v1` and `ropt` in a second directory (the same
  `top_input.ms` and results, and an `e0.txt` equal to the joined E blocks), and against
  the default run. `make gate-run` does the same on the GPU, on a bounded C194 run, with
  kills during stage 1, the stream and ropt.

Measured 2026-11-14 (`measurements/20261114_run/`; C157, three a_d, five interleaved
rounds): **streaming loses, so it stays optional and the e0 runs after stage 1 by
default.** On the GPU, stage 1 lost about as much time as the stream's sopt took beside
it (+37 s of 344), because stage 1 keeps the GPU busy, and the stream's small sessions
cost 0.98 ms of GPU per polynomial against the import's 0.57 ms. Time to best.poly was
+33.4 ± 1.0 s (7.2%), and +19.3 ± 0.5 s (4.0%) once each batch's stats were formatted
while the next batch ran. At the import's efficiency it would only tie. The CPU stream
(2 threads) left stage 1 within noise (+4.0 ± 2.3 s) but couldn't keep up with this
C157's 175 unique polynomials/s: +147.6 s. The default `polyselect run`, the e0 in the
same process with the import's sizes and threads, ties the three commands (+0.4 ± 0.9 s
of 477 s). The non-sopt category in process: dedupe 24–41 s and ranking 17–35 s on the
C188 (the reference's 134 and 175 s), and the expected stats, about 1.5 ms of CPU per
polynomial, made on 8 threads while the GPU runs the next batch.

Passed 2026-11-14 in the clean environment (status log); M6 done.

**M7: kernel and pipeline work**, measured against M6. Candidates:
- **Stage 1 host/GPU overlap.** On the live C208 the host thread was saturated and the
  GPU idle about 11% of the time (open question 5). Double-buffer batches so the
  found-array readback, candidate processing and next-batch setup run while the GPU
  works. The upper bound is about 11% of stage 1 time, which is more than all of stage
  2/3. Confirm with an nsys timeline first. The M5 A/B (`measurements/20261113_stage1/`)
  adds a lead: on a_d = 420, system time was 80% of the wall time in both msieve and the
  port, about 60 s over 12,456 batches (5 ms per batch). Find out whether that is the
  CUDA driver waiting under WSL2 before choosing a design.
- Stage 1 Option B: drop `gpu_root_array` and keep values in `bucket_storage`.
- Sharing the GPU across stages. M6 measured this for sopt e0: beside a busy stage 1 it
  only displaces stage 1. It could pay only where stage 1 leaves the GPU idle, which is
  the overlap item above.
- ropt breadth and depth (1585 s, now the largest stage 2/3 cost).
- The driver's host work on a shared machine (`measurements/20261112_driver/`): at nice 19
  against the user's nice-0 jobs, score_breadth took 2.6× the reference's time, breadth
  about 20% longer, and murphy 21–33% longer. On a quiet CPU all three matched or beat
  the reference, so the work is a priority or thread count for the host-heavy steps,
  not a slow algorithm.
- The sopt LLL and descent phases (1667 s on C188). A cheaper e0 screen could choose the
  top 1000 out of 1.56M, but it changes selection, so it needs a new policy version and
  test sieve evidence.

Rules for every M7 change: results don't change unless a change says so and is
measured as the ground rules require (stage 1's hit sets: `make gate-stage1`; the
driver's outputs: the gates of the steps touched); speed is an A/B of at least five
interleaved pairs on the wall clock, in `measurements/`.

Work plan (2026-11-14), stage 1 first:
- **What the gaps are** (nsys, `measurements/20261114_stage1_gaps/`). Under WSL2 the
  CUDA driver's blocking sync doesn't sleep: a waiting thread burns a core in system
  time, as `cudaDeviceScheduleYield` does, so the 80% system time is waiting, and the
  live C208's saturated host thread was mostly waiting too. Each sync leaves the GPU
  idle for about 60 µs before the next launch reaches it. A stage 1 batch has six
  syncs (the engine reads back its bucket maximum, candidate count, dedup count and
  match total, then the found count and the hits), and between batches the host makes
  the next batch's special-q and checks the hits. On a C157 slice the GPU was idle
  16.4% of the time, on a C194 slice 11.4%.
- **Lanes**: two batches in flight. The backend gets lanes, each with its own stream,
  transform and engine buffers, run by its own thread; the batches are still made one
  after another on the coefficient's thread, which also checks each batch's hits, in
  batch order. So a batch's shape and its hits don't change, and a coefficient's hits
  are the same set; `HitLog` sorts them anyway. Batch i runs on lane i mod lanes, so
  each lane grows its buffers and counts its replays the same way every run. The lane
  count is not a run setting: `--lanes` (default 2; 1 runs the batches on the
  coefficient's thread), cut to what the free VRAM holds. The host reference takes
  lanes too (default 1: each holds a batch's arrays), so the CPU tests cover the
  threading. The engine's last three waits become one (the found count, the first 63
  hits and the flags; the arena path's hits are emitted before its match count is
  read, and the emit kernel stops on the device if the arena overflowed). So a batch
  on the arena path, nearly all of them, waits four times; the scan path five, and a
  batch with more than 63 hits once more. (Since M9, three: the packed slots have no
  match count.)
- **How a lane waits**: `--gpu-wait poll` (the default) polls the stream with 20 µs
  sleeps on a 1 µs timer slack; `--gpu-wait block` is the context's blocking sync,
  which under WSL2 burns a core per lane. Not a run setting either.
- Done 2026-11-14 (status log): two lanes polling are 6.7% faster than M6 on the C194
  golden's slice (blocking: 7.7%, at four times the CPU), the GPU idle 3.6% of the time
  instead of 11.4%, every hit set unchanged.
- **sopt's descent** (`measurements/20261115_sopt_descent/`). Done 2026-11-15, nothing
  adopted. 89% of the descent is CADO's FP64 skewness root finder (`dp_falseposition`,
  `dp_eval`). The `Int<128>` alpha discriminant is 0.3%, so converting it isn't worth
  doing. More warps don't help: throughput levels off at the default 12,288 workers,
  and launch bounds giving 20% more workers left the descent unchanged. Any further gain
  means less FP64 work, which changes results. It's a measured item (the user,
  2026-11-14: relaxing bit-identity is acceptable if quality is measured), valued mainly
  for streaming (below).

### After M7: stage 1 time, and stopping at a target (2026-11-15)

**The user's direction.** Stage 1 dominates so completely (stage 1 : sopt : ropt is
often 50:1:1 or more) that sopt and ropt speed matter mainly as room to search harder
for the final polynomial. Two things matter more:
1. **Less stage 1 time for the same final polynomial**: the kernels (Option B), and how
   the search is spent (which leading coefficients, which special-q, how deep each
   coefficient goes).
2. **Streaming for what it allows, not for the time it saves**: aiming at a target and
   stopping when it is reached. Stock msieve can, because it runs every stage as it
   goes, so it always has a best polynomial so far. It stops on a time budget
   (`poly_deadline`) and prints an expected-E band from a fit by size (`poly_skew.c`).
   This pipeline can't: its first final score exists only after stage 1 ends. Many users
   would take that even at a 10% slowdown. Cheaper sopt (the FP64 work, M7) matters
   mostly because it makes streaming cheaper.

**What the evidence says so far.**
- **The ratio.** A C208's stage 1 is about 64 h on the 5070 (open question 5). All of
  stage 2/3 here is about an hour: C188 e0 about 1,670 s, breadth about 600 s, depth
  about 800 s (`measurements/20261112_driver/`). In msieve-s, a C204's stage 1 took
  about 24 h on a rented 5090 against 2 h of CPU post-processing.
- **Search allocation has been studied in msieve-s, and looks nearly flat.**
  - Sources: `POLYSELECT_OPTIMIZATION_NOTES.md` (the AS660 C196 corpus: eight
    coefficients, 1.69M candidates, all scored), and a 14-job tail study of a_d in
    the msieve-s memory `project_stage1_ad_policy`.
  - By coefficient: per elapsed hour, the eight coefficients found 559–697
    candidates at exp_E ≤ 56, and no optimum was established. Per hit, each doubling
    of a_d costs about 10% of the tail, 3^2 gains 11%, and 5^2 and 7^2 lose. Per hour,
    the chains tie.
  - By depth: within a coefficient, quality didn't fall across the traversal, and
    larger q was slightly better. The C196's CADO winner was found 94.6% of the way
    through its coefficient.
  - So searching each coefficient less deeply has no support yet, and coefficient
    choice looks worth 10–20% at most.
  - If good hits come at a roughly steady rate per stage 1 hour, the best score so far
    improves like a record of a steady stream: quickly at first, then slowly. That
    makes stopping (on a target, or when returns fall off) the larger lever, and makes
    the time to a target predictable from the run so far.
- **Streaming's cost scales with the hit rate.**
  - M6 measured it on a C157 at 175 unique polys/s. The stream's sopt took 0.98 ms of
    GPU per polynomial and took that time from stage 1 one for one: best.poly came
    7.2% later.
  - Estimates, from the measured cost per polynomial times measured hit rates: at a
    C208's 5.87 hits/s the stream is about 0.6% of the GPU; at a C188's ~25/s, about
    2.5%. For the large jobs, where a stopping rule matters most, the e0 stream is
    already well under 10%.
  - The FP64 work would cut that further (the descent is about three quarters of e0's
    GPU time: 10.7 s of 14.2 s on a 20k C188 sample), and matters most for mid-size
    jobs with high hit rates.
  - The stream's small sessions cost 70% more per polynomial than the import's. At a
    large job's hit rate, sessions can be much bigger.
- **The hard part of a stopping rule is the final score, not e0.**
  - exp_E ranks predict ropt outcomes poorly: a C204's winner was exp_E rank 5, and
    the c146's ranks barely predicted (msieve-s). So "best so far" needs resopt and
    ropt of the current leaders as the run goes.
  - Estimate: over N hits in random order, a hit enters a running top k about
    k·ln(N/k) times. For a C208's ~1.36M hits:
    - the top 1,000 for resopt: about 7,200 entries at ~0.05 s each, about 6 min;
    - the top 20 for breadth ropt: about 220 entries at ~1.9 s each, about 7 min.
  - Together with the e0 stream that is about 1% of a 64 h stage 1, and about 4% for a
    C188.
- **Six real jobs (2026-11-15, `measurements/20261115_funnel/`).** These come from the
  run directories of `measurements/20261115_backups/` (C156 to C210), after a review by
  another model session; its figures were checked.
  - **e0 filters well, but orders the top weakly.**
    - Every winner was within the e0 best 150 of 0.36–2.0M hits, and five of six within
      the best 6. The C170's was e0 rank 145, seed rank 156.
    - Resopt barely reorders: 4–7 of the 300 seeds come from e0 ranks 501–1000.
    - Only the e0 best 1,000 are ever root-optimized, so whether a hit beyond them could
      win is untested.
    - So the top 20 in the estimate above is too narrow for breadth ropt online.
  - **Depth makes winners, and is rationed.**
    - On the C170 and C210 the winning family was breadth rank 11 and 6, lifted 9.4% and
      8.5% by depth and murphy. Breadth's leader would have been 4.7% worse on the C170.
      On the C210 the gap is 0.65%, at the noise of comparing breadth scores with final
      ones.
    - 11 of the 96 deepened families gained 1% or more, up to 11.6%.
    - The 17th family, never deepened, is within 0.1–0.4% of the 16th by breadth score.
    - The cell caps truncate most searches on the larger jobs: breadth reached the full
      `--budget 3` in 8–21% of searches on the C188 to C210, depth in 2–3 of 16 on the
      C170 to C210.
  - **From the C188 up, special-q is clamped at 2^32, inside what the size bound
    allows.** (Corrected the same day: the first version said the norm cap set this.)
    - `coefficient_ranges` (`src/stage1/search.cpp`, as msieve-s's GPU sieve)
      clamps special_q_max to 2^32 − 1. (Since 4a an explicit `--qmax` above that lifts
      the clamp up to the size bound, `measurements/20261115_wide_q/`.)
    - With msieve's default norm, the bound asks for 1.0–3.2 × 2^32 on the C188 and
      24.1 × 2^32 on the C207 and C210. The C156 to C170 ask for 0.02–0.13 × 2^32 and
      aren't clamped. The user's live msieve-s stage 1 on the C208 is clamped the same
      way.
    - The norm cap (1637.8 m0^0.7, `coeff_bounds`, from msieve-s's `stage1.c`) binds
      every coefficient of the C207 and C210 (0.45–0.78 of the default). But it doesn't
      keep special-q below 2^32: its constant is derived from msieve's CPU sieve. In the
      GPU sieve's geometry, 2^32 comes at about 630 m0^0.7.
    - So the norm is one constant, and loosening it with special-q clamped only narrows
      the p range. Searching the q above 2^32 needs 64-bit special-q in the engine.
    - The "size bound" figures are stock msieve's formula. msieve-s widens p 64 times
      after computing special_q_max (`p_max *= 64`, the user's change at Gimarel's
      suggestion; msieve-s 32dcfe5, ×32 before it), and this tree ports that. So P at a
      given q is about 4096 times what the formula assumes, and the clamp is the only
      limit on q. How far above 2^32 hits keep paying is for the exact norm check to
      decide, and for a sample band to measure.
    - The e0 best 1,000 sit like all hits by raw |c3| on the C156 to C188 (47–55% below
      the median) and lean small on the C207 and C210 (67–69%), the two most clamped.
      Possibly the clamp's effect; not tested.

**Proposed** (the order is the user's call):
- **Next, from the six real jobs** (`measurements/20261115_funnel/`). The order
  suggested, with the review's:
  1. **Test sieve** the C170's winner against its breadth leader's best (4.7% apart by
     the window), and the C210's winner against the CPU pipeline's best (0.73%; the
     CPU's best comes from the hit of that job's breadth leader, 0.07% below
     polyselect's best rotation of it). This checks the window estimate and the depth
     lever together. The C170's gap is the one a test sieve can resolve. It needs the
     GPU, so it waits for the user's Lanczos. The polynomials are in
     `measurements/20261115_funnel/c170_top.poly` and
     `measurements/20261115_backups/c210_top.poly`.
  2. **Funnel width on the six imports**, with no stage 1 and no code (the settings are
     all options): more depth families (`--depth-seeds`), cell caps scaled to the job
     (`--maxcells`, `--depth-maxcells`), and more seeds (`--extract`, `--seeds`). The
     default funnel's ropt took 17–29 min a job; wider ones take longer.
     *First data, 2026-11-15* (`measurements/20261115_as3366/`): on AS3366's C208, 4×
     both cell caps, 32 depth families and 8 murphy families took 2.3 h against 47 min
     and gave the same winner. Depth at 4× the cells was identical on all 16 families
     both runs deepened. The question is
     how far the window estimate moves, and
     whether a seed from beyond the e0 best 1,000 ever wins. A test sieve judges the
     result.
  3. **Special-q sub-range work units** (see "Run directory and crash recovery"):
     needed before M8 can act more often than every few hours on a large job.
  4. **The norm and geometry sweep** (M9's search allocation), measured as hits under
     an exp_E threshold per GPU hour, not hits per second. There are two levers:
     - the norm, one constant (the cap);
     - from the C188 up, the special-q clamp at 2^32. Opening it needs 64-bit
       special-q in the engine. (msieve's formula allows 24 times the searched range
       on the C207 and C210. With msieve-s's ×64 p range that is no real bound, so
       how far up it pays is measured.)
     *Evidence, 2026-11-15* (`measurements/20261115_as3366/`):
     - On AS3366's C208, hits come at the same rate per special-q root at every q up
       to 2^32.
     - The share of e0's best 10,000 per hit rises from 0.91 (q ~ 1e8) to 1.04
       (q ~ 1e9.5).
     - It falls with a_d, from 1.20 (360360) to 0.81 (3243240).
     - So searching q above 2^32 on the small coefficients would likely give about
       40–50% more good hits per GPU hour than new coefficients. That makes 64-bit
       special-q (4a) worth building.
  4a. **64-bit special-q.** *Built and gated 2026-11-15; split layout 2026-11-17*
     (`measurements/20261115_wide_q/`, status log). The first layout (40-byte records)
     cost +1.1% below 2^32 (C194 slice A/B). The split layout (msieve's 24-byte
     `SpecialQ`, the high words in `SpecialQHi`, kernels on `kWide`) costs nothing
     measurable there (+0.1% ± 0.3%). AS3366's C208 on 2^32..2^33: all 9 units done
     2026-11-18 (`measurements/20261115_as3366/`).
     - The kernels use q² and q's root only mod p² (msieve's `q_batch[q].pp % pp` and
       `.root % pp`, now read through `s1_q_pp` and `s1_q_root`). So they can take q
       as 64 bits and its root mod q² as two words, reduced mod p² per (p, q) pair.
     - The factory's q bounds and products widen to 64 bits, and its roots mod q² to
       128 bits. p's path is unchanged.
     - `Found`, `handle_collision`, `CoeffRanges`, `SearchOptions` and `--qmin/--qmax`
       widen too.
     - The clamp stays the default (msieve's ranges). A q window above 2^32 is opt-in,
       up to the size bound.
     - Gates:
       - the msieve-s goldens and every existing stage 1 gate byte for byte below 2^32;
       - a CPU-reference slice above 2^32;
       - the C194 slice timed against the current build.
     - First use: a band just above 2^32 on a_d 360360 of AS3366's C208, sized with
       the factory's root count (`measurements/20261115_as3366/qroots.cpp`) to a few
       hours. Measure its hits, norm rejections and e0 tail per hour against the
       coefficient's own hits below 2^32. How far up hits keep paying is unknown: the
       24 × 2^32 of msieve's formula predates the p widening.
  5. **M8**, built on 3 and sized by 2.
  6. **More scatter kernel work** last: likely less return than 2 and 4.
- **M8 handoff from polynomial selection to sieving**
  - As stage 1 commits work, size-optimize new hits, run breadth ropt on promising
    seeds, and deepen selected families. Batch this work and reuse completed searches.
    Once the first finalist is validated, checkpoint the best polynomial and its skew
    with the evidence for choosing it. A stop decision hands that polynomial straight
    to the siever. A fixed-budget research run can still finish the full funnel.
  - Use the driver's sieve parameters, q band, relation target and available machines
    to estimate the remaining sieve time with the current polynomial. At each decision
    point estimate the return from searching more stage-1 hits and from refining
    candidates already found. Continue if either is expected to save more sieving
    time than it adds to the job. Estimate both the chance of beating the current
    polynomial and the sieve time saved when that happens, using comparable jobs at
    similar search effort and incumbent quality. Measure the extra elapsed time,
    including GPU contention and any confirmation sieve, so overlap is counted once.
  - A requested quality target or search budget can also trigger handoff. Use
    msieve's historical 3–5% of anticipated sieve time as a starting budget and a
    baseline for comparison. On the C208, the extra band cost 55.7 GPU-hours.
    At the 1.35B raw-relation target, matched test sieves projected 42.12 GPU-days
    with the previous winner and 41.62 with the new one, about 12 GPU-hours saved.
    [Msieve's polynomial-selection guidance](https://github.com/azet/msieve/blob/master/Readme.nfs#L170-L175)
    and [C208 test sieves](measurements/20261120_as3366_testsieve/README.md).
  - During data collection, record where the policy would hand off and continue to
    the planned budget. For example, at one quarter, one half and all of the planned
    stage-1 work, save elapsed cost and the winner available from the hits seen so far.
    Collect these snapshots in discovery order because the hit export sorts each
    coefficient's records. Compare distinct winners on fresh, matched q windows.
    Start with small jobs, where the C157 and C158 runs spent roughly 34–35 minutes
    after stage 1 out of 62–63 minutes total. With the 420-only winners on the RTX
    5070, the C157 took 2h 47m 25s of active sieving and the C158 took 3h 31m 56s.
    Each needed a second chunk targeting another 5M raw relations. A 5% selection
    budget on those totals would be 8m 22s and 10m 36s respectively. Use separate
    numbers to evaluate the fitted rule. [Selection and two-chunk sieve timings](measurements/20261125_as1464_as3270_420/README.md#sieve-totals-on-2026-11-26)
  - The completed factorization of AS9336 term 1309 (C144) used the November 27 pilot
    polynomial. Stage 1 found 30,143 hits at `a_d=420` alone, and the selector wrote
    `best.poly` in 212.08 s end to end. On the same RTX 5070, the production sieve used it at
    its exported skew and collected 72,079,539 raw relations in one 4,108 s session
    (17,546 relations/s). Selection took **5.16% of active sieve time**. The selector
    ranked finalists at `logI=14, J=8192` and the production sieve used `logI=13, J=4096`.
    [Selection log](runs/as9336_c144_5min.out) · [Production sieve log](../code/cuda-sieve/work/AS9336-1309/sieve.runlog)
  - Check that a resumed run honors its committed decision and produces identical
    output for the same recorded observations. Require the fixed-budget full funnel
    to match or exceed the batch reference's best score on the same hits. Evaluate
    adaptive handoff by selection time plus time to the relation target on held-out
    jobs, and measure the overhead of interleaving on a C188-class run.
  - Open:
    - The scale of an explicit quality target. With CUDA, msieve's fit is
      10^-(0.0635·digits + 1.608) × 1.15 on its own MurphyE scale. This pipeline scores
      with CADO's MurphyE and the job's parameters. So a target needs calibrating, or
      the user gives it.
      *Data, 2026-11-15* (`measurements/20261115_as3366/`):
      - The aliquot tracker's records give a calibration on msieve's scale (its
        skewopt, msieve SVN 839's public-domain routines). A regression of the best E
        per size over 150–216 digits falls 13.5% a digit with a residual sd of ×1.08.
      - The driver now writes the tracker's skewopt score to `results/best.poly`.
        [Winner export](src/driver/pipeline_cmd.cpp)
      - The two scales can disagree by about 2% (two of the six jobs,
        `measurements/20261115_backups/`). Check an explicit tracker target on
        msieve's scale. Calibrate the automatic handoff against the job's test sieves.
    - Whether online depth ropt is needed, or a breadth score predicts the final well
      enough. *Leaning yes, 2026-11-15:* on two of six real jobs breadth's leader lost
      to a family that depth lifted. A breadth-only best so far would have been 4.7%
      short on the C170 (`measurements/20261115_funnel/`).
    - Needs special-q sub-range units first (step 3 above), or its commit points come
      hours apart on a large job.
- **M9: stage 1 time.**
  - **Option B: bound it first** (days, not msieve-s's estimate of 2–4 weeks for the
    rewrite):
    - Use throwaway kernel variants on the C194 slice.
    - Measure what the root array costs: the transform's stores, the scatter's loads,
      and the match count's scan of all n entries (9% of device time).
    - Measure what Option B adds: 12-byte bucket slots for the scatter, which is
      L2-throughput-bound at 34% of device time, so 50% more bytes a slot may cost more
      than the root array saves. Also, the transform uses the root array as scratch for
      the qq_prod walkback.
    - Build it only if the bound shows at least 10% of stage 1. In msieve-s, Option A
      (fusing the scatter into the transform) lost 25% (registers 56 → 72).
    - 2026-11-15 (`measurements/20261115_option_b/`): msieve-s's Option B includes
      that same fusion, so the bound measures a packed-slot design instead. The
      transform and scatter stay apart. The bucket is the top 14 bits of
      h = key × mix mod 2^key_bits. The 8-byte slot holds h's other bits and the
      entry's index (61 of 64 bits on the C194, 63 on the C207). The filter's
      survivors then give the collisions directly, with no match count, dedup or
      secondary hash.
    - **Done 2026-11-15** (status log). The bound was 14.8% of the C194 slice's
      wall time (10.3% keeping the value array), so it was built. The real build
      saves the same 14.8% with the hits unchanged. What it changes:
      - The emit reloads keys from the root array, so the slot's hash bits can be
        cut when the index needs the room. Nothing falls back; the coefficient line
        counts the batches cut (`hash cuts`), and `--test-caps` forces a cut.
      - An entry's q and p come from its position (a per-coefficient p table).
      - The transform writes no values; the host reference still does. So the GPU
        lanes have no value array (200 MB each at the default capacities), and
        pp32_r64 keeps its scratch in the root array, as the other two kernels do.
      - The value buffer, the match arena and their replays are gone, and the log
        line with them.
    - Next in the engine, from the variants: the scatter is now 41% of device time.
      It is limited by its random 8-byte stores (the root array's load is only 10%
      of it). The transform is 27%, the filter 23%.
  - **Search allocation.** The AS660 corpus and the tail study are the data. Not yet
    tested:
    - the norm and geometry sweep, which changes the p range and the q bounds;
    - special-q selection, by joining final scores to the saved q bins.
    - From the C188 up, special-q is clamped at 2^32 − 1, below what msieve's formula
      allows (24 times on the C207 and C210, though msieve-s's ×64 p range makes that
      formula no real bound; above). Lifting the clamp is the engine change (64-bit
      special-q). The norm itself is one constant either way.

    With M8's online scores, the allocation could also adapt during a run: more time
    on the coefficients giving the best tails, decided at commit points so it stays
    deterministic.
- **sopt and ropt speed** is valued as funnel width (more seeds, more depth), judged
  by test sieving. In msieve-s the depth pilots gave +7–11% yield (C179, C192, C196).

## Stage 1 implementation handoff

**2026-12-08.** Sol can start with either of the first two experiments. The offset trial asks whether the search finds better polynomials per hour. The collision replay asks whether the same search can finish sooner. Hand each back for independent review with its diff, commands, raw results and interpretation. A measured loss is a useful stopping point for either experiment.

**Baseline.** Start from the corrected `trans.h` and `check_equal_prefix_transforms` in `tests/test_stage1.cpp` (verified build `f0014c085fd6`). Confirm these changes are present in the checkout Sol receives. All three transforms now group consecutive roots by their actual q. At C116, p = 29,893 and q = 21,436,883, the GPU returns the exact offset 142,987,898. The host backend shares the transform code, so keep an independent modular-arithmetic check when changing it. [Fix, regression case and baseline timings](measurements/20261208_stage1_prefix/README.md)

### First experiments

1. **Asymmetric offset centering.** Add an experimental single-offset window `[-α p², (1−α) p²)`. Start with α = 0.50 (the current search) and 0.25. Use integer boundaries and check that each emitted offset fits its signed key width. Run both arms with `--aprog 1` on the same bounded C185–C194 input, leading coefficient and q window. AS2484 C185 and AS1134 C193 have saved run settings. Verify the control reproduces the baseline hits. For the shifted arm, check boundary residues against exact arithmetic and generate the newly covered hits. The original C214 winner was at −0.1955 of the smaller p², which is why 0.125 and 0 are follow-ups. [Offset-sign audit and archived winners](measurements/20261208_stage1_offset_sign/README.md)

   Compare unique hits passing a common e0 score cutoff per stage 1 hour. Carry equal-time pools through the same sopt, ropt and final lattice scoring. Record how much of any gain comes from newly admitted families and which strong control families disappear. Use matched test sieves of the finalists if the result supports changing the default.

   [AS2484 and AS1134 results, resume checks, and reproduction commands](measurements/20261208_stage1_offset_window/README.md)

2. **Collision detection per special-q root.** Capture or regenerate actual transform outputs for the C194 reference slice (`a_d=60060`, q = 100M–102M) and a bounded AS4788 C217 slice (`a_d=332640`, including q above 2³²). Replay identical inputs through the current packed scatter/filter/emit path, a chunked 4-byte bucket design, and a 16 MiB two-bit counting filter with exact survivor verification. Partition by the **q-root record index** returned by `entry_q_p`. Distinct roots of one numerical q have different indices. Compare across all offset planes of a record, preserving every equal-nonzero-key pair with coprime p values, including pairs that cross a chunk boundary. [Current emitter](src/stage1/stage1_gpu.cu) · [C194 profile](measurements/20261115_option_b/kernels_real.txt)

   Compare sorted collision multisets, including multiplicity. Exercise repeated roots, hash collisions and capacity replay. Time clearing, partitioning, verification, emission and launches. Record peak working memory per lane and time a two-lane stage 1 slice before proposing production integration. On the C194 one-lane profile, scatter and filter occupied 4.21 of 6.62 seconds. A proposal to replace them should show how much of that time it recovers on both sizes.

   [C194 and C217 collision replay results and reproduction commands](measurements/20261208_stage1_collision_replay/README.md)

   The full 16 MiB table reused per q-root record reduced survivors to
   1.01% on C194 and 4.59% on C217. Packed matched the collision multisets
   and won all six paired timing rounds on both slices. The full-table
   path took 22.49% and 4.75% longer at the paired medians. Close the
   collision throughput experiment and continue to the short-batch
   transform. [Full-table replay results and commands](measurements/20261208_stage1_collision_replay/README.md#follow-up-with-the-full-table-per-record)

### Follow-up work

3. **Short-batch transform.** On C217, record the distribution of distinct q values per batch. Specialize batches with one to three distinct values using explicit group boundaries, register-held prefix products and one batch inversion per p where applicable. Keep the general path for larger batches. Measure this change separately from precomputed per-p reductions, skipping gcd for proven prime p above the q factor-base ceiling, and improving occupancy for the 25-root p group. Check exact residues, zero slots, repeated q roots and wide q. Report registers, spills, transform time and coefficient wall time. The C116 fix already showed how differently kernel and whole-search timings can move. [Transform baseline](measurements/20261208_stage1_prefix/README.md)

   The pp64/r64 prototype matched every checked transform key. On the
   wide C217 slice, paired medians fell 10.83% for CUDA transform time
   and 2.74% for two-lane Stage 1 wall time. [Results and reproduction commands](measurements/20261209_stage1_short_transform/README.md)

   Production selects the short kernel for wide pp64/r64 batches with
   up to three q groups. The regression prefills reused single-plane
   output to check the noncoprime zero stores. The integrated build
   passed `make test` and `make gate-stage1`. Its two-lane C217 replay
   reproduced all 12 polynomials from the packed baseline.

   **2026-12-19.** The kernel only had `Wide = true` instances, so narrow
   batches fell back to the general transform even though 86-92% of the
   C217 narrow windows have the batch shape the specialization needs.
   `k_trans_pp64_short<Groups, Wide>` now has six instances and
   `use_short_q` no longer requires `wide`. Measured on the GPU 2026-12-19
   and this is the larger half of the win: on a narrow C217 window the
   transform runs **1.22x** HEAD, against 1.04x on C172, whose batches
   carry more than three distinct q and so keep the general kernel. The
   host equality checks are with item 5.

4. **Progression range.** Sweep the p-max multiplier 32, 48 and 64 against `kPScale` 2.4, 4 and 6, beginning on C170 with 64 and 2.4 as the control. Hold the coefficient and q windows fixed and record the offset-plane counts, since `kPScale` also affects automatic offset selection. On C208+, score the same sampled hits with production sopt and the existing Y1-independent candidate spread. Record P/|ν|, e0 tail per hour and finalist quality. Even the saved C188 top-1,000 pool had median P/|ν| of only 15 before narrowing p. [Spread experiment](measurements/20261124_q_quality/README.md) · [Measured ratios](measurements/20261124_q_quality/small_jobs.txt)

   **2026-12-27.** Decoupled `max_aprog_vals` into `kMaxAutoAprogVals = 5` and added a 64-bit clamp (`kMaxPMax = 0x7fffffff`) on `p_max * p_max_mult` in `src/stage1/search.{h,cpp}`, plus `planes max` telemetry in `stage1.log` (defaults remain 64 / 2.4; `make test` 11/11 and `make gate-stage1 STEPS="golden caps reference"` 0 failures). Swept all 9 arms on C170 (`a_d = 15120`, `q = 100M-150M`) and C208 (`a_d = 360360`, `q = 1.00e9-1.025e9`, plus a 3x combined `1.00e9-1.075e9` window on the four finalist arms), scored C208 with both production sopt and Y1-free `PS_MULTI=1`, and ran equal-Stage-1-time 32-seed `import` + `ropt` finalist checks on both jobs. **`p_max_mult = 48, kPScale = 6.0` (`m48_s6.0`) wins every aggregate finalist metric on both jobs**: **1.59x** (C170) and **2.29-2.61x** (C208) more deep-tail `e0` polys per Stage 1 hour on production `sopt`, and **+3.2% / +5.5%** (C170) and **+13.3% / +11.0%** (C208) higher top-10 / median-32 finalist scores (**+12.9%** top-10 MurphyE on C208) at equal Stage 1 GPU time. Lowering `p_max_mult` alone (`s = 2.4`) is flat/worse in the tail, and `m32_s6.0` regresses C170's deep tail and top-10 finalists (-1.8%) while flooding small-job `sopt` 5.4x. Defaults are left at 64 / 2.4 pending user decision / test sieve. [Method and results](measurements/20261227_pscale_sweep/README.md)

5. **The pp64 record step: scale the special-q root instead of reducing it.** `montmul64`
   distributes over the record step's subtraction, so `montmul64(start - root, inv)` is
   `montmul64(start, inv) - montmul64(root, inv)`. That removes the `% p²` per record
   (nvcc's inline fast path for `%` is guarded on both operands fitting 32 bits, so every
   pp64 batch took a 54-instruction subroutine call), shares one scaled root across all of
   p's roots, and lets the single-root group - 87.5% of the C217 transform's device time,
   70.6% of the C172's - hoist its scaled start out of the record loop. The wide high word
   contributes `root_hi · inv` with no 2^-64 of its own, and `root_hi ≤ 3` for every q
   below 2^33, so it costs one to three additions of the live inverse.

   **2026-12-19.** Written and verified on the host: identical to the previous transforms
   on 19.6M output slots over 108,000 configurations, and `hits.ms` byte for byte on nine
   CPU-reference windows. The record step alone cost 16 registers; an outside review of
   the diff found the cause was not the record step but the multi-plane write loop sitting
   in the record loop, and that the five-root group was still not hoisting its starts. Both
   checked out, so the transforms now take two more template parameters: `kOnePlane` (a
   batch gets several offset planes only when its special-q could not fill it, so every
   batch of a big job is single-plane) and `kNR` (five hoisted scaled starts for the
   five-root group, 9% of the C217 transform and 21% of the C172). Together they take the
   hot instances to 40-56 registers, **above HEAD's occupancy class rather than below it**:
   `k_trans_pp64_r64<false>` 64 to 48 (66.7% to 83.3% of 48 warps), the narrow one-group
   short kernel to 40 (100%). 24 pp64 instances, no spills. One trade is left for the
   timing run: for a wide batch the five-root hoist costs `short<1>` and `short<2>` their
   100% ceiling (to 66.7%) in exchange for four fewer `montmul64`s a record; narrow gets it
   free. **Measured 2026-12-19**: `make test-gpu` and `make gate-stage1` (six steps) pass
   with 0 failures, transform time is 1.22x on a narrow C217 window, 1.13x on a wide one and
   1.04x on C172, and stage 1 wall time on C217 is **1.054x (95% CI 1.047-1.062)** over eight
   counterbalanced pairs on a quiet machine. The trade turned out not to exist: achieved
   occupancy on a wide window is 54-59% for every instance, below even the five-root
   ceiling of 66.7%, and the five-root instances achieve more than the others, so the hoist
   stays on wide batches. [Method, diffs and results](measurements/20261219_stage1_record_step/README.md)

   **Step 1 is done**: the Hensel lift of `modinv32` in place of `modinv64` shipped on
   2026-12-25 and is worth **1.24x of stage 1's wall time on C217**, 1.05x on C193 and
   1.02x on C172, hit sets unchanged. The spread is the lesson. The win is set by how little
   the inversion is amortized, not by the arithmetic: `trans_pp64_r64` inverts once per
   special-q tile of many q, while the short-q path inverts once per q group of at most
   three, and C217 runs the short path exclusively. So this kind of saving grows with N,
   and a figure measured on C172 understates it by an order of magnitude.
   [Method and results](measurements/20261225_transform_item4/README.md)

   **Step 2 is done**: R^2 mod p^2 precomputed per p on 2026-12-26, worth **1.08x of wall
   time on C193**, 1.05x on C217 and 1.01x on C172, hit sets unchanged. It replaces
   `montmul64_r` (a 21-35 iteration loop plus three `montmul64`s, run once per tile per p
   in `trans_pp64_r64` and once per q group per p in the short kernel) with a load, and
   every `q.pp_lo % p^2` with one `montmul64`. Its profile across N is **not** step 1's:
   this one pays best in the middle, because a wide window loses two divisions per p per
   tile where a narrow one loses one, and the `r64` path takes the division twice per
   distinct q where the short path takes it once. It also cost up to 8 registers on the
   `Wide` instances and that turned out not to matter, confirming the 12-19 reading that
   these kernels are not occupancy-bound.
   [Method and results](measurements/20261226_transform_r2/README.md)

   **Step 3 is done**, and is the smallest of the three: skipping `gcd(p, q)` for the
   large-prime suffix is **1.022x on C217** and not measurable on C193 (1.002x) or C172
   (1.006x, one round of five going the other way). C217 leading was the prediction from
   the coverage measurement and is step 1's shape, not step 2's, for the same reason: a
   short-path tile holds at most three q, so a per-p gcd is a visible share, while `r64`
   performs more of them and buries each in a tile of many q. It costs no registers, which
   is what separates it from the 12-25 ILP batching that was refused at a comparable wall
   gain. [Method and results](measurements/20261226_transform_coprime/README.md)

   Item 5 is complete. Together the three steps are **1.34x of stage 1's wall time on
   C217**, 1.13x on C193 and 1.03x on C172. (This item was numbered 4 while the work was
   done, and the measurement directories and status rows call it "transform item 4"; the
   list has since gained an entry above it, so item 4 is now the Progression range sweep,
   measured above.)

6. **M8 stopping.** Replay prefixes on AS2664 and AS276 around the 1.2M-hit mark. Compare the best family available at each prefix and minimize selection time plus projected time to the job's relation target. Evaluate the rule on held-out jobs. Use the results to size deterministic sub-coefficient work units for stopping and eventual multi-GPU partitioning. Measure checkpoint cadence separately. Leading-coefficient reordering has lower priority given the roughly 1% difference in the C208 breadth-versus-depth comparison. [Checkpoint measurements](measurements/20261130_stage1_checkpoint/README.md) · [C208 allocation comparison](measurements/20261123_c217_ad/README.md)

### Independent review

Sol's handoff should identify the baseline and candidate builds, exact input and settings, and where to reproduce the results. Keep raw paired timings and output hashes with the measurement. For GPU timings, follow the repository's idle check, warm up both builds and alternate at least five pairs. For a production throughput change, include `make test` and `make gate-stage1` results. For a quality experiment, include both arms' finalist scores and the selection budget. The reviewer will inspect the diff, check the arithmetic and replay semantics, assess whether the controls support the claimed gain, and reproduce any disputed result before recommending integration.

## Quality proxies: what predicts a good final polynomial (2026-11-24)

This section collects the user's questions of 2026-11-23/24: a degree-5 C217 plan, skew,
sopt's multiplier λ, special-q, and the stage-1 norm.
- **What the pipeline does:** each stage cuts the candidates by a proxy for the final
  sieving speed, and the test sieve is the judge.
- **How to read the evidence:** ρ is Spearman's rank correlation with the next stage's
  order, and paths are under `measurements/`.
- **ν** = c3 + c2·Y1/|Y0| is the c3 left after the real x²·g rotation that zeroes c2.
  - To first order it is stage 1's per-collision `coeff`.
  - Opposite signs of ν and c5 predict a real translation and rotation that cancel c3
    and c2 together. Seven of the 263 same-sign hits in the C148's e0 best 1,000 also
    have a real solution. See `20261124_sopt_roots/`.
  - **Exact test.** Write g(x) = P·x − m, with P = Y1 and m = −Y0. For these stage-1
    hits m = |Y0|. Eliminating r from f(x+k) + r·x²·g(x+k) gives A·k² + B·k + C = 0,
    where A = 10m·c5 + 2P·c4, B = 4m·c4 + 2P·c3 and C = m·c3 + P·c2.
    For A ≠ 0 a real solution exists exactly when Dk = B² − 4AC ≥ 0. When A = 0,
    use B·k + C = 0 directly. At large sizes Dk/m² is approximately −40·c5·ν.
  - Write S = 5c5·c3 − 2c4². For A ≠ 0, a translation root gives the ideal rotation
    through A·r = 4S·k + 2(5c5·c2 − c4·c3). The rotation resultant in
    `src/sopt/sopt_exact.cpp` has leading coefficient (A/2)², so its discriminant is
    S²·Dk. For S ≠ 0, Dk gives its sign directly. Both identities were checked on all
    20,750 sampled C214 hits.
  - On that sample the double solver missed real roots on 141 hits (0.68%) and
    reported roots on 157 with negative exact discriminant (0.76%). Its decision
    disagreed with the exact test on 298 of 20,750 hits (1.44%).

| stage | number | what it predicts | evidence | used for |
|---|---|---|---|---|
| choosing the work | a_d | Per hit, the e0 best 10,000's share falls about 10% a doubling: 1.20–1.27 at 360360 × 1, 0.70–0.81 at the largest. a_d with 7², 3⁴, 11², 13² are weakest. | `20261123_c217_ad/` | coefficient allocation |
| | special-q | More high-q hits reach the e0 cutoff on large jobs. On matched C208 hits, a common set of candidate spreads narrowed the low/high-q mean e0 gap from 0.216 to 0.026 nats. At the job's best-10,000 cutoff the shares were 1.00% and 1.27% (69 and 89 hits). The measured trend is flat on small jobs. | `20261124_q_quality/` | compare candidate spreads |
| | stage-1 norm B | Nothing directly, since stage 1 keeps every collision. Through the geometry it does change quality per hit. p_max ∝ (m0/B)^(2/3), and \|ν\| ≲ m0/max(p1, p2)², which is coeff_max/2048 ∝ B^(4/3) at p_max. The formula's q bound is 2·B^(10/3)/m0^(7/3); where the 2^32 − 1 clamp binds, q stops there. | `20261124_proxies/`, `20261115_funnel/` | where stage 1 searches |
| raw hit, before sopt | raw lognorm or sup norm; raw \|c3\| on small jobs; a_d | Nothing: ρ 0.01–0.07 against e0. | `20261124_proxies/`; msieve-s's 2026-10-19 audit | nothing |
| | sign of ν·c5 | The strongest: ρ 0.67–0.79 against e0. Opposite-sign hits are half of all hits and 74–83% of the e0 best 1,000. | `20261124_proxies/` | nothing: 3 of 11 winners came from same-sign hits |
| | \|ν\|; P/\|ν\|; a lookup of sign, \|ν\| and P/\|ν\| | ρ 0.20–0.25 and 0.15–0.20; the lookup ρ 0.70–0.78, AUC 0.70–0.75 for the e0 best 1%. P/\|ν\| is the sopt artifact. | `20261124_proxies/` | could order work; not a filter |
| effort-0 sopt | e0, exp_E: the lognorm at the combined skew, plus projective alpha, plus the affine alpha expected from the rotation space | The main cut: winners at e0 rank 2–7 in 7 of 9 runs, 16 for the C208 union (in its own input) and 145 for the C170. Every winner survived the cuts by construction, so these ranks can't show the margin. | `20261115_funnel/`, `20261124_proxies/` | e0 best 1,000 → effort 50 |
| effort-50 seeds | exp_E | ρ 0.22–0.46 against the family's best breadth window. | `20261124_proxies/` | best 300 → seeds |
| | lognorm alone; lognorm plus the current alpha | ρ −0.11 to 0.31 and −0.10 to 0.22. The norm alone is a poor proxy, and ropt replaces the current alpha. | `20261124_proxies/` | nothing |
| | exp_E + 0.05–0.2 nats per doubling of \|λ\| | ρ 0.52–0.78 on all nine jobs (in-sample, one parameter). At weight 0.1, every replacement fell below the depth cutoff on both C214 and C158. | `20261123_sopt_lambda/`, `20261124_proxies/`, `20261126_lambda_replays/` | keep exp_E for the 300-parent cut |
| breadth ropt | the family's best breadth window | Its leader won 4 of 6 backups. Depth lifted another family by 8.5–9.4% on the C170 and C210; breadth alone would have cost 4.7% and 0.65%. On the C170 the breadth-rank-15 family ended 0.012% behind the winner after depth, so the cut at 16 is close to binding. | `20261115_funnel/` | 16 families → depth |
| final | the window: MurphyE's ρ model over the lattice siever's q band | On C208, +0.47% in the model for +3.5% in its band and +1.0% at the target band. On C214, both matched sieves favored the lower-scoring s0008. In msieve-s the model matched 30 test-sieve points within 0.04 in yield ratio. | `20261120_as3366_testsieve/`, `20261126_lambda_replays/` | model-ranked best.poly |
| | MurphyE at the job's bounds; skewopt (msieve's E, the tracker's scale) | Wrong sign on that pair: −3.6% and −6.4%. They overrate skews above about (I/J)·q. | `20261120_as3366_testsieve/` | reporting |
| judge | test sieve | | | finalists |

**What follows.**
- **Stage 1 can't eliminate fewer: it already keeps every hit.** On the C208 above 2^32
  and on a small job, every collision was admitted and none were over the norm.
  - The norm chooses where stage 1 searches, not what it keeps.
  - Open: a sweep of the norm or the p range at one a_d, in good hits per GPU hour. A
    larger p gives a smaller |ν|, better per hit; the opposite-sign |ν| quintiles span
    about 4× in best-10k share. But each special-q root costs more, roughly in
    proportion to the number of p.
  - Compare the norm or p settings over the same special-q bands with one sopt
    configuration. Report unique hits crossing a fixed e0 cutoff per GPU hour in each
    band. Y1 still enters the integer rotation lattice and the rational polynomial.
- **No filter before sopt.**
  - Sign and |ν| carry real signal. But keeping the predicted-best half would lose
    15–26% of the e0 best 1,000, including the original lower-band C214 winner (a
    same-sign hit at the lookup's 80th percentile).
  - What a filter would save depends on job size. e0 sopt is under 1% of stage 1's time
    on the C208, but 35% on the C148 (218 s against 626 s). On small jobs the time is
    real, but so is the risk: the C146's winner was a same-sign hit at the lookup's 54th
    percentile.
- **The cuts that matter are the e0 funnel's: 1,000, then 300, then 16.**
  - The winners' ranks can't show how much margin these widths have: the C170's winner
    was e0 rank 145 and seed 156, and msieve-s's C146 winner was seed rank 84.
  - The closest call is depth's: the C170's breadth-rank-15 family. A trial deepening
    families 17–32 on a finished job would test that cut.
- **Sopt candidates and seed ranking.**

  1. **Exact root recovery in sopt's candidate generator** (`20261124_sopt_roots/`).
     The generator adds missing real rotations within sopt's bound (|r| ≤ 10¹⁰) to the
     ones the double solver returns. It passes them through the existing rational
     approximation and integer translation steps.
     - On the 141 missed-root hits, mean e0 fell by 0.406 nats. Changes exceeded 0.005
       nats on 83 improved hits and one worsened hit. Four met the stock sample's
       best-1% cutoff before recovery and nine met that same cutoff after it.
     - Removing the spurious roots made 30 of the 157 affected hits worse by more than
       0.005 nats. The mean loss was 0.186 nats over all 157.
     - Both CPU timings were about 42 s on eight threads. The benchmark patch calls
       `exact_q2_roots` on every hit in both modes, so those timings measure only the
       extra candidate evaluations. The full C214 replay below also timed effort 0 on
       the GPU, under different host loads.
  2. **Effort-50 seed ranking.** The trial fixed the penalty at 0.1 nats per doubling
     of |λ|, where λ = c5_opt/c5_raw. Sopt flipped c5's sign on 472 of the original
     lower-band C214's 1,000 parents. The key would replace 82 of 300 on that pool.
     The completed replays used the combined C214 pool and an independent C158.
     [November 27 experiments](#november-27-experiments)

     - The earlier C208 test-sieve pair favored the larger |λ| (40 against 4) by 1.2%,
       a skew effect.
  3. **Y1-free candidate translations** (`20261124_q_quality/`). On matched C208 samples:
     0.14–0.33 nats of mean e0, at about 10× effort-0 sopt time on opposite-sign hits.
     - Add them only where P/|ν| is small. Small jobs are already saturated, and there e0
       is 35% of stage 1.
     - Compare candidate sets at equal GPU time, judged by their finalists over the
       sieving band.
- **The C217's allocation** (`20261123_c217_ad/`, "Checked against the C208 union").
  At the C208 union's best-1,000 cutoff, plan B (fewer a_d over 1..2^33) yielded 10.13
  unique hits per recorded stage-1 hour and plan A yielded 10.02, a difference of about 1%.
  - Start with 360360 × 1, 2, 4.
  - Reallocate by the number of unique hits crossing one fixed e0 threshold per
    stage-1 GPU hour in the first units.
- **Why exp_E beats the norm,** as the user remembered: it adds the alpha ropt can be
  expected to find, from the size of the rotation space. Ranking seeds by their lognorm
  alone gives ρ about 0.1.
  - msieve's own stage 2, a size optimization ranked by msieve's norm, isn't measured
    here. msieve-s replaced it with CADO's sopt.

### C214 replay for root recovery

The GMP host path and the shared CPU/GPU port implement add-only recovery, with GMP
fallback when the port reaches its integer or candidate limits. The CPU port and GMP
agreed on the 20,750-hit C214 sample and on the c146 and C188 fixture comparisons
at efforts 0 and 50.
[CPU comparisons and sample sizes](measurements/20261124_sopt_roots/README.md#add-only-implementation-and-cpu-validation)

On November 25 the stock and recovery builds replayed `runs/c214/import/hits.poly`
(2,074,991 records) followed by `runs/c214_band/import/hits.poly` (1,509,472).
The bands shared 13,887 raw polynomials. Keeping the first occurrence gave **3,570,576
distinct inputs**, SHA-256 `6e85dcc716cab683fdaa814fa5eea1ec253e226ede7148375db4e3ede8610202`.
Both builds ran on the same RTX 5070 with the saved `legacy-v1` settings. Each sent
its best 1,000 e0 hits to effort 50, took the best 300 parents by exp_E and deepened
16 families.

Recovery gained two parents and lost zero at the stock e0 cutoff of 60.31. After
tie-breaking, two entries in the top 1,000 and one of the 300 parents changed.
The builds produced byte-identical `finalists.poly` and `best.poly`. The union's model
winner, s0003, matched the earlier upper-band export (window 1.905621e9, 7.7% above
the lower-band winner). Effort 0 took 2,894.5 s for stock and 2,617.4 s for recovery,
with the same two GMP fallbacks.
Heavier concurrent CPU work during the stock run confounds the timing comparison.
[Full GPU replay](measurements/20261124_sopt_roots/README.md#full-gpu-replay-on-2026-11-25)

### November 27 experiments

**Effort-50 seed ranking.** On each number, both keys ranked that run's 1,000 saved
effort-50 outputs. The trial took the 300 parents with the lowest
`e50 + 0.1 log₂(|λ|)` and compared them with the 300 selected by exp_E alone.
The 16th-highest family breadth score sets the cutoff for depth.

| Saved pool | Parents replaced out of 300 | New breadth searches run | Best replacement | Depth cutoff | Shared finalist configurations |
|---|---:|---:|---:|---:|---:|
| Combined C214, recovery build | 80 | 24 | 1.627203e9 | 1.662183e9 | 376 |
| AS1464 (C158), 420-only run | 72 | 72 | 7.179553e7 | 7.381826e7 | 338 |

The earlier C214 band runs supplied 56 exact seed matches among the 80 replacements.
The best of the 24 newly searched parents scored 1.482778e9. Across all replacements,
the strongest fell 2.10% short of depth on C214 and 2.74% short on AS1464.
Each trial selected the same 16 depth families and four Murphy refinement
families as its baseline. All finalist polynomials and declared skews matched, and
each `best.poly` was byte-identical to its baseline. Keep exp_E for seed selection
at this funnel width. [Replay results and cache provenance](measurements/20261126_lambda_replays/README.md)

**C214 finalist choice.** Both stock sopt and add-only recovery found s0008. The
lattice model scored it 5.28% below s0003. The first matched sieve projected 2.89% more
relations/s for s0008. The repeat used the same binaries, declared skews and lattice
(`logI=17`, `J=32768`). It sampled seven fresh, 5,000-wide q windows near the
original seven across 95M–555M. Each polynomial ran twice per window, reversing
their order on the second pass. [Original four-family comparison](measurements/20261124_sopt_roots/README.md#matched-finalist-test-sieves)

On the fresh windows s0008 projected **156.52 relations/s** against **154.84** for
s0003, a **1.09%** lead (+1.07% and +1.10% on the individual passes). Its projected
yield rose 1.69% (95% interval +0.61% to +2.79%, clustered by special-q prime),
with 0.60% more time to cover the full band. The throughput projection has two
timings per window and no reported confidence interval. Prefer s0008 for a C214
relation target at this geometry and band.
[Repeated sieve measurements](measurements/20261126_lambda_replays/README.md#1-c214-seed-ranking-and-test-sieves) · [s0008 polynomial at its tested skew](runs/c214_root_testsieve/sources/recovery_s0008.poly)

**Small-job stage 1 allocation.** The controls searched multiples of 420 to each
coefficient's usual q bound. The original runs extended q on `a_d=420` alone. Both
arms aimed for about 400,000 written hits and used the same downstream settings on
each composite.

| Composite | Written hits, 420 only | Written hits, bounded multiples | Change in winner's lattice score for bounded multiples |
|---|---:|---:|---:|
| AS1464 (C158) | 395,375 | 437,522 | +3.37% |
| AS3270 (C157) | 396,945 | 495,842 | −3.96% |

MurphyE and tracker E agreed with the lattice ranking on both numbers. The bounded
runs finished stage 1 sooner on both, with 10.7% and 24.9% more hits because the
stop takes effect at a coefficient boundary. The arms ran on different nights and
source builds. Only the 420-only winners have full sieve timings. Keep polylocal's
bounded multiples as the reference. Compare the two saved winners for each number on
matched windows across its production sieve range. On AS1464 the 5M top-up began at
q=27.6M, already above the 25M upper bound used to score the finalists. Comparing
the allocations themselves calls for a common stage-1 time budget on one build.
[Allocation controls](measurements/20261126_lambda_replays/README.md#3-as1464-and-as3270-allocation-controls) · [Production sieve runs](measurements/20261125_as1464_as3270_420/README.md#sieve-totals-on-2026-11-26)

### Command-line usability

```sh
build/polyselect "$N" --show-settings
sh tests/gpu_free.sh && build/polyselect "$N" > chosen.poly
```

The preview shows the proposed search and sieve settings without creating a run directory or
using the GPU. The second command runs the existing `polyselect run` pipeline, sends progress
to stderr, and writes the bytes of `results/best.poly` to stdout. Repeating it from the same
working directory resumes `runs/c<digits>-<hash>`. Use `--run-dir DIR` for a second search.

1. **Progress through all three stages is implemented.** Stage 1 reports the percentage and
   ETA for the current leading coefficient. Stage 2 reports effort-0 hits and size-optimized
   inputs. Stage 3 reports breadth, depth and final scoring, including the leading score when
   available. The display updates in place on a terminal and writes timestamped progress
   lines to redirected stderr.
2. **Stage 1 checkpoints within a leading coefficient.** The default interval is 4,096
   batches. The journal saves validated hits and the resume position even across zero-hit
   intervals. Stage 2 receives hits and stage 1 checks its hit target at whole-coefficient
   boundaries. On the RTX 5070, the C125 committed and torn checkpoint tests reproduced the
   uninterrupted winner byte for byte. The C194 wide-q restart reproduced all 72 hits.
   [Checkpoint and timing measurements](measurements/20261130_stage1_checkpoint/README.md)
3. **The one-number command reads editable defaults.** `search` sets the stage-1 coefficient
   multiplier, hit target, q cap, optional progression range (`p_max_mult`, `p_scale`),
   and downstream search effort. `sieve` sets the lattice and
   scoring band. Each table independently selects its first `through_digits` at or above
   the digit count. Numeric funnel options use their names from `settings.json`. Explicit
   run options override the file on a new search. The run saves the effective settings in
   `selection.json` before stage 1 starts and uses them on resume. Edits take effect on the
   next new search without a rebuild. A deployed binary looks beside itself for the file,
   or accepts another path via `--defaults FILE`. [Editable defaults](polyselect-defaults.json)

**What the defaults rest on (December 1).**
- Each `sieve` row has a `source`. Most rows are the user's own settings for a job of that
  size. Two are guesses, labelled "not the user's": C178–C179 and C180–C186.
- The C180–C186 row comes from CADO's params.c180/c185. It ranked AS1464's C180, AS1632's
  C182, AS2232's C183 and AS2484's C185. The scoring parameters only rank polynomials in
  stages 2/3, but these two rows want the user's confirmation.
- The sieve parameters depend on the siever, not smoothly on size (the user, December 2).
  - From about C195 the user sieves with cuda-sieve, which gets far more relations per q
    range than ggnfs. Below that, jobs go to NFS@Home's ggnfs queues: 14e, 15e and 16e only.
  - So the C187–C194 row (the user's C188, 15e, 50M–240M) fits only its low end.
  - C195–C200 is the user's cuda-sieve setting for a C198: 32/33, 15.5 (`16,16384`), q from
    80M.
  - When a job's siever and parameters are known, pass `--params`, `--lattice` and
    `--qband`.
- The rows through C143 come from Gimarel's ggnfs table for yafu
  (`~/yafu/ggnfs-params-Gimarel.txt`: per-digit lpb, 12e or 13e, start q).
  - The table gives no end q: ggnfs gets fewer relations per q than CADO and goes deeper
    (the user). So each row's q top is 5 times its start, a guess.
  - The ranking barely depends on these rows. AS3373380's C116 finalists were rescored on
    the CPU under three settings, and all three ranked the same five polynomials in the
    same order: 13e 29/30 as run, 12e 27/28 (CADO's c120) and Gimarel's 12e 29/29.
    The rescores are in `runs/c116-c6031bfb4652b0a7/rescore/`.
- Each `search` row's `reference` records the measured baseline or retune basis for that
  tier (printed as `Reference:` by `--show-settings`). The top tier is split at C210 with
  the same settings, so a C211–C220 job shows the C214's pace and not the C204's.

**Stage 1 time.** The stage 1 cost of a special-q root grows with the coefficient's p range.
- Across this week's jobs, roots per second came to about K / (p-range width), where K is:
  - on the RTX 5070, 1.05–1.2e11 from C178 to C208, but less on narrow ranges: about
    1.0e11 at C167, 0.85e11 at C158 and 0.7e11 at C148;
  - 1.22–1.26e11 on the RTX 4080 SUPER (sm_89, `make CUDA=89`), measured on AS3432's C194;
  - 1.39–1.45e11 on the RTX 5070 Ti, measured on AS2982's C196;
  - 1.76e11 on the RTX 5080 at C204, about 1.6–1.7e11 at C214, and 1.52e11 at a C172's
    2.5–3.5M widths (a second 5080).
- Each figure's runs and sources are in
  [the stage 1 rate measurement](measurements/20261201_stage1_rate/README.md).
- To size up a new box before a job, run `sh tools/bench_box.sh` on it: three fixed stage 1
  windows, 4.3 min on the 5070, timed against the 5070 with the hit sets checked
  ([the box benchmark](measurements/20261212_bench_box/README.md)). Its reference seconds are
  per selection pass and were re-measured on 2026-12-22 when the cooperative filter became
  the default, so a box benchmarked before that date is not comparable with one after it.
- The p range is about 1M wide at C150, 7–9M around C193 and 50M at C217.
- `measurements/20261115_as3366/qroots.cpp` counts a coefficient's roots in seconds.
- Polynomials per root fall with size: about 3.0e-3 at C157, 1.5–1.6e-3 at C192–C193 and
  1.1–1.2e-3 at C214. Their product gives how many coefficients a hit target needs.
- These projections came within about 5–10% of the AS1134, AS1632 and AS2484 runs.
- Two cautions:
  - The first minutes of a coefficient's ETA can mislead (AS3373380).
  - The target is met only at whole coefficients, so a 2^33 tier can run one long
    coefficient past it. AS1134, the C192 and AS3432 capped the count with `--max-coeff`
    instead.
- A C217 at the top tier needs about 1.9 billion roots: about 245 h of stage 1 on an RTX
  5070.

**Lattice choice.** Through **C150 inclusive**, the default is **13e** (`logI=13, J=4096`).
C151 starts **14e** (`14,8192`). The recent C144 and C148 production sieves both used 13e,
with rational/algebraic large-prime bounds 29/30 and q starting at 10M. The C148 was still
collecting at q=25.67M, so that tier scores 10M–27M. C157 and C158 used 14e. The C158 top-up
started at 27.6M, within the 10M–30M scoring band for C151–158.
[C144 sieve](../code/cuda-sieve/work/AS9336-1309/sieve.runlog) · [C148 sieve](../code/cuda-sieve/work/AS3373380-2759/sieve.runlog) · [C157 and C158 two-chunk sieves](measurements/20261125_as1464_as3270_420/README.md#sieve-totals-on-2026-11-26)

**Sensitivity of the saved finalists, December 1.** On the CPU we rescored all 181 C144,
340 C148 and 343 C151 polynomial/skew configurations at both 13e and 14e. Both arms used
29/30 bounds, seven q points from 10M to 27M, each candidate's saved skew and the pipeline's
final-validation settings. Each geometry used its corresponding MurphyE area. On all three
numbers the geometries selected the same polynomial and skew, and the same five best distinct
polynomial pairs. On C151 alone we also extended the 14e band to 30M. The winning polynomial
stayed the same and its preferred skew moved from 11.33M to 10.88M, reproducing the original
export. The two skews scored within 0.005% of each other in both 14e bands. To measure the
sieve crossover, use the saved C151 polynomial at fixed skew and compare usable relations
per second across matched early, middle and late q windows.
[Lattice comparison, score table and reproduction commands](measurements/20261201_lattice_cutoff/README.md)

When the actual sieve job is known, supply its `--lattice logI,J` and `--qband qmin,qmax,points`.
The selector computes MurphyE's effective exponent as `(logI + log2(J) + 1) / 2`, which makes
its area equal to `2^logI × J × qmin` and handles half steps. An explicit `--params` supplies
the MurphyE bounds verbatim. To rank by MurphyE alone, give `--params` and either
`--lattice ''` or `--qband ''`. The stage-1 `--qmax` controls collision search independently.
Repeating the number alone restores the saved window. To specify an absolute cap on a new
search or repeat it on a resume, give `--no-q-bound --qmax Q` together.
Larger sieve tiers start from the archived scoring jobs, including the unusually high q band
of the C204 run. Their boundaries and q ranges are provisional. The default work targets keep
the measured polylocal tiers, with a 30,000-hit pilot through C144. Adaptive handoff to the
sieve remains an M8 experiment.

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
- **Streaming may not pay.** It didn't (M6, 2026-11-14), so it stays optional. See Why
  and M6.
- **Tuned on WSL2 only.**
  - Every timing comes from this WSL2 machine, and so do the lanes and the polling
    waits. Here a blocking sync spins a core and leaves the GPU idle about 60 µs
    (`measurements/20261114_stage1_gaps/`).
  - Stage 1 often runs on rented native-Linux 5090s.
  - Re-measure lanes and polling there before trusting these defaults.
- **Disk.** `make clean` is `rm -rf build`.
  - *Addressed 2026-11-15.* Run directories meant to last are kept in `runs/`
    (git-ignored): `runs/backups`, trimmed to about 1 GB.
  - `build/` holds only build products, plus caches and scratch that its gates and
    measurement scripts recreate, such as `build/gate_driver`. Scratch is deleted once
    its measurement is written up. That cleared about 10.7 GB from earlier sessions.
  - The user wants the disk kept clear: trim or delete large outputs that can be
    regenerated.

## Open questions

1. **What triggers `SOPT_FAIL` on the four known polys?** *Answered 2026-11-10.* These
   are C188 sopt e0 input indices 423956, 816790 and 829261, and C180 index 1040095, all
   logged "port flagged it". The port's caps, nothing else: rebuilt with one cap raised
   at a time, the port finishes each poly and its result is CADO's. The three C188 polys
   need `special_val0` deeper than `PS_VAL0_MAX_DEPTH` = 12 (816790 and 829261 need 13,
   423956 needs 14 to 16); C180 1040095 needs `best_norm2` recursion deeper than
   `PS_SOPT_MAX_RECURSION` = 128 (129 to 256). Wider integers change nothing. The caps
   stay: a deeper recursion stack grows every GPU worker's scratch, and the exact path
   costs seconds for a few polys in 1.56M.
2. **Should a later policy use full-precision exp_E and scores?** That needs test sieve
   evidence.
3. **Are stage 1 provenance sidecars (`*.jsonl.zst`) needed** for future corpus studies,
   or is the hit log enough?
4. **Which compute capabilities should be embedded?** sm_120 covers the local 5070 and
   rented 5090s.
5. **How much GPU does stage 1 leave idle?** *Partly answered 2026-11-09*
   (`measurements/20261109_c208_stage1_live/`). On a live C208 the GPU ran a kernel
   88.6% of the time (p10–p90 86–91%) at 208 W of 250 W, while the stage 1 host thread
   was at 100% of a core. The context uses blocking sync, so that is work, not spinning.
   Hits came at 5.87/s.
   - Streaming sopt e0 would need about 0.65% of the GPU, so GPU capacity doesn't limit
     M6.
   - But it can save at most about 2100 s against a stage 1 of about 64 h for a 1.36M
     target, under 1% of time to best.poly.
   - The bigger lever is the saturated host thread. Overlapping host work with GPU work
     could gain up to about 11% in stage 1 (M7).
   - M6 (2026-11-14): on a C157 stage 1, sopt e0 streamed beside it took the GPU from
     stage 1 nearly one for one (+37 s of stage 1 for 36.7 s of sopt). So whatever idle
     time there is, the stream's launches don't fill it.
   - *Answered 2026-11-14* (M7, `measurements/20261114_stage1_gaps/`): nsys on a C194
     slice shows the same 11.4% idle, almost all at the host's waits: seven per batch,
     each leaving the GPU idle 50–120 µs. The saturated host thread was waiting, not
     working: under WSL2 blocking sync doesn't sleep but burns a core in system time.
     Two lanes leave 3.6% idle and stage 1 6.7–7.7% faster.
7. **Licence: LGPL-2.1 or GPL?** *Resolved 2026-11-09: stay LGPL-2.1.* CADO's
   `utils/lll.c` (and so msieve-s's `lll_exact.h`, a port of it) is GPL by its header.
   With exact parity no longer required, the user chose to keep LGPL, so
   `src/sopt/lll_integral.h` is this project's own integral LLL (Cohen, Algorithm 2.6.7,
   delta = 1, halves rounded toward zero), one template for host (GMP) and device
   (fixed width). It reproduces CADO's reduced bases anyway: every sopt check stayed
   bit-identical.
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
| 2026-11-09 | M0 | Skeleton: Makefile (source-hash build identity), `polyselect version`, test runner, FP-contraction tests on host and device (pass under the project flags, fail with contraction on), `check-standalone`, `check-fixtures`, `check-clean-env` (namespace sandbox; passes with GPU tests, same source hash as the in-tree build). `fixtures/reference_env.json` recorded: the three golden runs share s23_sopt `2107e32f`, s23_ropt `4d9545b8`, cado_murphy `c35419df`, byte-identical to the current msieve-s builds; toolchain is CUDA 13.4 (not 12.8), gcc 13.3, glibc 2.39, GMP 6.3.0 in `/usr/local`. Fixtures frozen (6,557 files in `fixtures/large/`, 18 large ones hard-linked). Coeff 420 golden regenerated: 12,739 records, md5 `ef7d7676…`, identical to May. Left in M0: the CADO dump tool, and measuring stage 1's spare GPU capacity on a live run |
| 2026-11-09 | M0 | Live C208 stage 1 sampled passively for 600 s (`measurements/20261109_c208_stage1_live/`): GPU busy 88.6%, 208 W of 250 W, host thread 100% (blocking sync, so real work), 5.87 hits/s. Streaming e0 needs about 0.65% of the GPU but saves under 1% of time to best.poly. Host/GPU overlap (up to about 11% of stage 1) added to M7. CADO dump tool `tools/reference/ref_dump` (CADO-linked, outside the build) wrote `fixtures/numeric/`; `verify_dumps.py` confirms all 1,001 C188 e0 stats lines and all 691 C188/C194 final MurphyE values reproduce exactly. Found while writing it: the stats line's proj alpha uses B = 2000, not 100 (M1 updated). CADO's compile flags are recorded. **M0 done** except the nsys timeline, which needs a free GPU window |
| 2026-11-09 | M0 | Correction from a code review: this row's first version said CADO is unfused because it builds in ISO dialects. That holds only for its C files. g++ contracts in ISO C++ mode too, so `murphyE.cpp.o` has 12 FMA instructions and `double_poly.cpp.o` 249; no C object has any. The msieve-s memory `project_cado_fp_rounding` already said so. CLAUDE.md's floating-point rule now says to objdump each CADO object before porting it. Also fixed from the review (see the next row for M1): Makefile flag order, stale tests, toolchain in the build identity, `gpu_idle.sh` failing open, `check-standalone` pattern gaps, the clean environment exposing other CADO and msieve trees, hard-linked goldens left writable, stage 1 fixture provenance, and tool robustness |
| 2026-11-09 | M1 (part 1) | Scoring core ported and bit-identical to CADO on every `fixtures/numeric/` dump (`tests/test_numeric.cpp`, in `make test`, 6 s): `src/core` (mpz wrapper, exact resultant and discriminant, CADO-format reader and printer, `dpoly.h` from msieve-s plus fused `dp_mul`), `src/score` (norms and combined skewness, GMP port of `get_alpha` and its projective and affine parts, a Sturm real-root count that refuses non-square-free input, `expected_growth`, rotation gain, expected stats and their text, rho, MurphyE). 1,001 C188 e0 polys and 4 fallback polys x 19 columns, 691 final rows x 23 columns (MurphyE at K = 1000 to 256000), the rho and `expected_alpha` grids, and all 1,001 printed stats lines match. Negative checks: an unfused MurphyE evaluation fails 8 columns. An unfused `dp_mul` passed the skewness columns (one factor is always linear there), so `ref_dump -dpoly-mul` now dumps CADO's own products (t*t, t = f mod x^4, and f*g); an unfused `dp_mul` fails that check, the fused one matches all 2,002. **Next, M1 part 2:** port msieve-s `cado_murphy.cpp`'s two production modes (default best-skew grid search; `-lattice` with `-qband`, `-nlat`, `-npts`, `-latseed`, `-useskew`, `-K`/`-Keval`) and `murphy_search.h`/`murphy_quadrature.h`, then reproduce `scores/*.tsv` for C188 and C194, then the `legacy-v1` policy module (Python float `repr`, `msieve_ms_line`, `normalize_row`). Notes for it: cado_murphy is built `-O2 -ffp-contract=off` without `-march=native`, so its own code is unfused; its integral takes cos and sin from a cached angle grid where CADO's `MurphyE` calls `sincos`, so check the two agree bit for bit; `lattice_rel` evaluates F with its own unfused Horner, not `homogeneous()` |
| 2026-11-09 | M1 | **Gate passed; M1 done.** `polyselect score` (`src/score/scorer.cpp`, `src/driver/score_cmd.cpp`) ports msieve-s cado_murphy's two production modes and takes its arguments. `make gate-scores` replays every C188 and C194 score step with the reference pipeline's recorded arguments (`fixtures/gates/scores.tsv`, from the checkpoints) and reproduces all 22,409 rows of the 10 `scores/*.tsv` files byte for byte: breadth, depth, final, and both skew-proposal sets. That took 26 min at nice 19 on 4 threads, almost all of it C188 breadth while ECM held the CPU (C194 breadth took 93 s). `src/policy/legacy_v1` has Python's float `repr` (identical to Python on 22,387 values, `fixtures/policy/float_repr.tsv`), `cado_poly_text` (rewrites both golden `final.poly` files byte for byte), `msieve_ms_line` (a C188 line identical, which also confirms the effort-50 stats) and content normalization. Exact translation and the resultant check pass on 1,692 golden polys (`tests/test_core.cpp`). The rest of `legacy-v1` (input-order tie-breaks, stable score sort, dedupe on normalized text) belongs to the M4 driver, which uses these pieces |
| 2026-11-09 | M1 | A code review found 15 issues; all fixed. The reader now has two modes: strict, and CADO's `cado_poly_set_plist` (ignores unknown keys, accepts `N`, requires n, divides content on both sides, checks the resultant), which `polyselect score` uses. Degree is capped at 6 for DPoly, and `dpoly_from` throws past it. Alpha refuses a zero discriminant (CADO would recurse forever) and a prime bound above 2^16; the recursion cap is now log2 \|disc\| + 64, so it can't stop short on input CADO finishes. The scorer reports per-polynomial failures (exit 1, nothing written) and counts NaN rows. `normalize_content` requires n > 1. The text rules count zero leading cN keys, as Python's degree does. There is now one MurphyE integral (`Angles::sincos` for CADO, `Angles::cos_sin` for cado_murphy), with polynomials converted once per poly. Gate script fixes (`BIN`, stale marker). Failure-path tests added; `print_cado_poly` is now checked against all 1,001 sopt output blocks. The M1 checklist was corrected: one reader covers the msieve and CADO formats, and the `alpha_proj.h` device port moves to M2. Full gate rerun: all 22,409 rows identical, 223 s with the CPU less busy |
| 2026-11-09 | M2 (host) | **Exact GMP size optimization** (`src/sopt/sopt_exact.*`, `lll_mpz.*`): CADO's `size_optimization` (degree-5 path) and its exact LLL (`utils/lll.c`, GPL per its header: open question 7), ported line for line; it is the fallback for everything the port can't finish. **Fixed-width port** from msieve-s (`sopt.h`, `sopt_lll.h`, `lll_exact.h`, `alpha_proj.h`, `mpint.h`, in `ps::dev`), with a CPU batch driver (`sopt_batch.*`) and the GPU driver (`sopt_gpu.cu`: phase kernels, time slices, device log check; built but not yet run). `core/host_log.h` (msieve-s's glibc log port) means device norms equal host ones without an ODR split: `matched_log::log` is `::log` on the host. `polyselect sopt` (CPU port by default; `-exact`, `-gpu`) prints s23_sopt's pair format; only the first line, which names the implementation, differs, and the gates skip it. Gates passed so far, byte for byte against CADO and s23_sopt: the c146 set on the exact path (13,000 at effort 0, 3,000 at effort 50; 633 s); C188 and C194 resopt (1,000 each at effort 50) through the CPU port with 0 fallbacks; the four fallback polys and all 1,001 C188 e0 sample pairs on both paths (the port flags exactly the four known polys); the first 3,000 C188 e0 polys. **Forced fallback** (`test_sopt_caps`, `test_sopt_narrow`, which compile the CPU driver with recursion caps of 2, a 2304-bit LLL integer, or 96-bit coefficients): 720 and 1,001 of the 1,001 sample polys fall back, and all outputs are CADO's. Not forced: the host-log mismatch path (GPU only; it falls back to the CPU port, which uses the host log), a dependent LLL basis and non-finite values (no input found that triggers them). Running: c146 through the port, then all 1,563,110 C188 e0 polys on the CPU port. Left in M2: the GPU runs |
| 2026-11-09 | M2 | **The user loosened the parity rule:** exact parity with CADO or msieve-s is not required; a change may alter results if it is deterministic and no worse in quality (CLAUDE.md, "Port first"; gates above reread that way). **Licence kept LGPL-2.1** (open question 7): the GPL-derived LLLs (`lll_mpz.cpp`, a port of CADO's `utils/lll.c`, and msieve-s's `lll_exact.h`) are deleted; `src/sopt/lll_integral.h` is the project's own integral LLL (Cohen 2.6.7, delta = 1), one template over GMP (host exact path) and Int<L> (device port). It still reproduces CADO: every committed sopt check (both paths, the caps builds) stayed bit-identical. The full gates (c146, resopt, C188 e0) rerun with it next |
| 2026-11-10 | M2 (host) | **Full sopt gate passed with the project's own LLL** (`make gate-sopt`, nice 19, 4 threads, 7.4 h wall with ECM sharing the CPU). The c146 set: 13,000 at effort 0 and 3,000 at effort 50 identical to CADO on both the exact path and the CPU port (31 min). C188 and C194 resopt: 1,000 each at effort 50 identical (52 min). **C188 effort 0 over the full input: all 1,563,110 polys identical** to the run's `cado_sopt_unsorted.txt` (6.1 h). The port flagged the same 3 polys s23_sopt sent to CADO (423956, 816790, 829261), and the candidate counts equal s23_sopt's log (15,250,859; 15,243,531 kept after dedupe). For scale, the GPU s23_sopt took 1698 s for that step. Left in M2: the GPU runs (`polyselect sopt -gpu`; the c146, resopt and e0 gates again on the GPU, and its speed against s23_sopt's) |
| 2026-11-10 | M2 | **GPU gates passed; M2 done.** `polyselect sopt` on the GPU, byte for byte: the c146 set (13,000 at effort 0, 3,000 at effort 50), C188 and C194 resopt (1,000 each at effort 50), and all 1,563,110 C188 effort-0 polys, with the same 3 polys flagged and redone on the exact path and the same candidate counts as s23_sopt. The first GPU run showed the project's LLL 2.1x slower than s23_sopt's (C188 e0 LLL phase 1597 s against 759 s): every `Int<128>` operation walked all 128 limbs in local memory. The device LLL now runs on `src/sopt/szint.h` (sign and size, only the limbs in use; tested against GMP in `tests/test_szint.cpp`), and the generic LLL copies values only through `set`/`exchange`. LLL phase: C188 resopt 94.9 s to 8.7 s (s23_sopt 33.6 s), C188 e0 1597 s to 138 s (s23_sopt 759 s); descent is unchanged and now the largest phase (907 s at e0). All gates rerun with it: identical. GPU phases total 1076 s for C188 e0 against s23_sopt's 1698 s (`measurements/20261110_sopt_gpu/`). The GPU is now the default (`-cpu`, `-exact` otherwise); `make gate-sopt SOPT_PATH=gpu` runs the gates there, and `make test-gpu` includes `test_sopt_gpu`. Open question 1 answered: the four known fallbacks are the port's recursion caps (`special_val0` depth 12, `best_norm2` 128) |
| 2026-11-10 | M2 | A code review found 14 issues; all addressed. **GPU setup** no longer exits when a CUDA call fails: `SoptGpu::open` reports the GPU unavailable (no device, too little VRAM; the run uses the CPU port) or broken (the device log differs from the host's: exit 2, since that needs fixing, and `-cpu` still works), and a CUDA failure during a batch throws, so the batches already done are printed before the run stops with exit 2. `run()` splits any number of polys into device batches and skips empty ones. **Device log:** `device_mode` is per .cu file (no `-rdc`), so `check_device` is now static per file, and a kernel that takes a log in an unchecked file traps instead of returning NaN. **Skew floor:** where CADO's integer LLL skew truncates to 0 (\|g0\| < \|f_d\|), CADO's sopt aborts and ours stopped the run; the skew is now at least 1 on both paths (`sopt/sopt_skew.h`, shared by the exact path), and such pairs are optimized. No input CADO can optimize changes. Shared host helpers for the CPU and GPU drivers (`sopt/sopt_port_host.h`); fallback reasons are an enum. The gate's e0 step fails on an empty or short input. **Host work overlaps the GPU:** stats and printing run on a printer thread one batch behind the GPU; five interleaved wall-clock pairs on 50,000 C188 polys: 68.2 s to 45.5 s mean, faster in every pair (`measurements/20261110_sopt_gpu/`, which now also states the limits of the single-run LLL timings). Gates rerun: `make test`, `make test-gpu` (with chunked and empty GPU runs and the skew floor on every path), c146 and resopt on the GPU, the first 2,000 e0 polys on the CPU port and 300 on the exact path, and all 1,563,110 C188 e0 polys on the GPU: identical, the same 3 fallbacks, GPU phases 1076 s, 1804 s wall (2486 s before; load 5 to 18). The VRAM-shortage fallback couldn't be forced here (WSL2 pages VRAM out rather than fail an allocation); the no-device fallback and the trap were tested |
| 2026-11-10 | M3 (started) | **Root optimization ported** to `src/ropt/` (work plan in M3 above) with `polyselect ropt-search` (s23_ropt's search mode, single or `-batch`), `tests/test_ropt.cpp` (tables against brute force, block top-k against an exhaustive sort, refinement alpha within 2e-15 of CADO's, exact cells, pools, MurphyE fallbacks and audits; passes) and `make gate-ropt`. Checked so far: all 658 C188 and C194 breadth and depth pools replayed on the CPU give the reference outputs byte for byte (2 cells through the CADO-alpha fallback); C188 breadth s0001 searched in full on the GPU gives the reference pool and output byte for byte (one run; its speed is measured with the gate, in `measurements/`). `test_ropt_gpu` (in `make test-gpu`): GPU and CPU pools and outputs identical on three seeds, one a content seed, and MurphyE on the GPU passes its audit; it also forces the scalar sieve kernel (4096-cell blocks, k = 16), which the reference used for 1 launch in about 240,000. `make test`: 9 programs pass. Next: the full gate (breadth, depth, murphy for C188 and C194), waiting for the user's stage 1 run to free the GPU |
| 2026-11-11 | M3 | A code review found 15 issues; all addressed. **No partial MurphyE**: the reference already redid GPU-failed cells on the host, so exit 3 meant cells with no value; the port leaves those out, counts them in the log and exits 0, and redoes a whole MurphyE stage on the host after a device failure (so which cells ran where can't depend on the thread schedule; forced-failure test with a fake device in `test_ropt`). **Exact writing**: `rs_written_poly` and `rs_exact_cell` are GMP (`rs_rotated`), so no cell is skipped for overflow, and the total translation prints exactly. `rs_exact_cell` catches only the non-square-free case; other exceptions and those inside OpenMP loops reach the job (exit 2). The evaluators detach from each job's flags; `host_refine` gives every cell CADO's values for a bound it can't do; `-murphy-check` without a GPU is refused; batch jobs need `-out` and reject NUL bytes; `line_best` uses the total order; test files go next to the test binary; the MurphyE kernel's CUDA `log` is documented as the one exception (CLAUDE.md). `gate-ropt` now fails unless every job's sieve, refinement and MurphyE ran on the GPU |
| 2026-11-11 | M3 | **Gate passed; M3 done.** `make gate-ropt` on the GPU, byte for byte against the reference run directories: C188 333 replays, 317 breadth searches (pools and outputs, 34 content-derived seeds), 16 depth searches, 4 murphy jobs; C194 325, 309 (18 content-derived), 16, 4; every job on the GPU. All 658 pools also replay identically on the CPU (`ROPT_PATH=cpu`). `make test` (9 programs), `make test-gpu` (3, with the scalar-kernel case) and `check-standalone` pass. Speed (`measurements/20261111_ropt_gpu/`): one worker sieves at 5.9–6.6e10 cells/s, the device rate the reference's two concurrent workers shared; depth step wall 944 and 946 s against 902 and 1002 s; on a quiet CPU the host phases beat the reference's (size model 37 s against 53 s on 40 breadth seeds). Breadth is 40% host work, so one process takes about 960 s for C188 against the reference's 668 s with two; whether to run two workers or overlap host and GPU phases is for M4 |
| 2026-11-12 | M4 | **Gate passed; M4 done.** The driver is `polyselect import` (the reference's `preprocess`: read, dedupe, sopt e0, rank) and `polyselect ropt` (its `pipeline`: top 1000, resopt, seeds, breadth, depth, murphy, final validation, export), with step checkpoints in the run directory and legacy-v1 rows as Python dicts (work plan in M4 above). `make check-clean-env GPU=1 GATE=driver`, with home hidden, Python masked and `fixtures/large` read-only: `make test` (10 programs), `check-standalone`, `make test-gpu` (3), `make test-crash` (74 trials: a kill at each of the 67 commit points of 18 steps and 7 at fixed times, every resumed run leaving the same files), and `make gate-driver`. C188 and C194, each from its `inputs/source.raw`, came out byte for byte the reference's at every step: the deduplicated input, the e0 and resopt pairs, the top 1000, 317 and 309 seeds and `seeds.json`, every breadth, depth and murphy output and pool, every score step's pool, table and ranked rows, `best.poly`, `finalists.poly` and `summary.json`'s canonical keys. Every sopt step and search ran on the GPU. Wall time (`measurements/20261112_driver/`): C188 3418 s against 4036 s, C194 3594 s against 4234 s, under a load like the reference's (the user's 12-thread yafu at nice 0, against this program at nice 19); 2863 s for a less loaded C188 run. Most of the gain is in the import: sopt e0 is 41–46% faster, and reading, dedupe and ranking take 76 s instead of 309. Under that contention breadth was 19–21% slower and score_breadth 2.6× slower, though both were faster on the quieter run; murphy was 21–33% slower in every run (an M7 item) |
| 2026-11-12 | M4 | A code review found 15 issues; all fixed, then the gate rerun. **Diagnostics and failure**: `ropt_job` and the GPU refinement and MurphyE evaluators write to a stream the caller gives, so each search's fallbacks and failure reasons land in its own log; a failed search cancels its sibling (checks between stages, after sieve launches, between MurphyE cells; `RoptCancelled`, tested in `test_ropt`); a search's status 2 and sopt write errors exit 2. **GPU state**: sopt's 64 KB stack limit is restored when its session closes (root optimization in the same process inherited about 2 GB of extra reservation), ropt restores its own after the last session, and the pipeline closes its sessions after each phase; sopt's device-log check goes to the step log. **Resume**: `polyselect ropt` checks that the import's checkpoints chain (raw → sopt_e0 → index_e0, and the unique count); a murphy search's signature records MurphyE on the GPU or CPU; `config.json` records every build that continued the run, and `summary.json` carries it; `e0.txt` and `resopt_output.txt` no longer start with the batch-size line, which depended on free VRAM. **Cost**: the dedupe keys on each text's SHA-256 (about 100 MB on C188, not 0.8 GB); `select_inputs` parses only the pairs it keeps; the sopt step, its output check and the dict text rules are each in one place. **Gate rerun passed** in the clean environment (source `abcf906e`): `make test` (10), `check-standalone`, `make test-gpu` (3), `make test-crash` (74 trials, 0 failed; 6 of the 7 timed kills hit a running polyselect), and C188 and C194 identical to the reference at every step, every step on the GPU. On a quiet CPU the runs took 2663 s (C188, against 4036) and 2873 s (C194, against 4234), and murphy was level with the reference's (103 and 105 s against 104 and 99), so its gap in the loaded runs follows CPU load (`measurements/20261112_driver/`) |
| 2026-11-13 | M5 | **Gate passed; M5 done.** `polyselect stage1` (`src/stage1/`, `src/driver/stage1_cmd.cpp`; work plan in M5 above) is msieve's GPU stage 1 and msieve-s's Gerbicz engine in the binary, on the runtime API. It has no capacity drops: a full found array, candidate buffer or value buffer redoes the batch, and every replay is logged. It writes the framed `hits.log`, resumes, honours `--num-polys` and takes Ctrl-C. `make check-clean-env GPU=1 GATE=stage1` passed in 13 min: `make test` (11 programs), `check-standalone`, `make test-gpu` (3), `make test-crash` (the driver's 74 trials; stage 1's 29, with 17 commit-point crashes, the target-count stop, units in reverse order, Ctrl-C once and twice, and 7 of 7 timed kills hitting a running polyselect), and `make gate-stage1`. In the gate, the canonical hit sets equal msieve-s's for C157 a_d = 420 (12,739 records) and for two C194 a_d = 60060 slices made today with `stage1_qmin`/`qmax`/`aprog`: special-q 1e8–1.1e8 (631 records) and 1e6–3e6 with two offsets per progression (314). msieve's collision counters (batches, candidates, dedup, matched, max bucket, arena fallbacks) are equal on all three. The C157 set is unchanged with `--test-caps`, where every replay path ran (1 bucket, 1 candidate, 1 value and 3 found-array replays; the hash cap and the arena fallback in every batch). The GPU equals the exact CPU reference byte for byte on five slices covering pp32_r32, pp32_r64 and pp64_r64. Speed (`measurements/20261113_stage1/`, 5 interleaved pairs on a_d = 420): 72.1 s against msieve's 74.1 s, 2.7% faster, faster in every pair, 176.7 against 172.0 hits/s |
| 2026-11-13 | M5 | **GPU checks.** At 11:12 a stage 1 test ran for about 3 min alongside the user's CUDA linear algebra: the command printed the GPU state but didn't stop on it. The LA survived. Every GPU command now runs behind `tests/gpu_free.sh`, which refuses while msieve `-nc2`/`-nc3` or a CADO bwc runs and then applies `gpu_idle.sh`'s limits; `FORCE_GPU` skips only the idle limits. `make test-gpu`, gate-sopt, gate-ropt and gate-driver use it too, in place of `gpu_idle.sh`. `gate_stage1.sh` fixes: its run helper overwrote the caller's run name (sh has no locals), and its GPU check now retries for up to 2 min, because a run's own utilization stays in nvidia-smi's reading for a few seconds. `tools/freeze_fixtures.py` checks every `fixtures/stage1/` golden against its raw run in `fixtures/large/stage1_NAME/` (MANIFEST: 22 files added, none changed) |
| 2026-11-13 | M5 | A code review found 15 issues; all fixed, then the gate rerun. **CPU reference:** it cached each group's 32-bit roots by the group's address, refreshing only when the size changed. `search_coefficient`'s groups sit at the same stack address for every coefficient, and the 1-root group's p don't depend on a_d, so a coefficient with the previous one's p range searched stale roots. The roots are now converted per coefficient. `test_stage1` runs a_d 756 after 744 (same p range) on one backend and compares hits and counters with a fresh backend; the old cache gives 2 hits instead of 4. **Root width:** msieve uses 8-byte roots only when key_bits > 32, but its pp64 kernel always writes 8 bytes. With p_max exactly 65536 and one offset per progression (key_bits 32), its engine misreads them and the host reference overflowed its buffer. The port uses 8 bytes whenever p is 64-bit (`batch_root_bytes`), which changes no other batch. **LA check:** `gpu_free.sh` also refuses msieve `-nc` and `-ncr`. **Hit log:** a read error now throws instead of passing for a torn tail, which was then truncated away. A unit after the stop is refused when written, not only on reopen. The stop's a_d is kept and checked against the run's sequence. Published units and their running totals are kept incrementally; before, each unit cost two walks over all units. A frame's read buffer is now its own size, not 1 MiB. **Settings:** a coefficient-list entry of 0 or below, `--min-coeff` above `--max-coeff`, and a range with no admissible a_d are refused before the settings are written (4 new crash-test trials, 33 in all). **`--num-polys`** counts the polynomials written, while msieve's `num_polys` counts valid collisions before stage 2's \|c3\| filter. That is now documented, and the per-unit line prints both. **GPU:** blocking sync is set after `cudaSetDevice`, so it applies to the chosen device; a failure shows on the device line instead of stopping the run. The filter's dynamic shared memory leaves room for its static arrays. Dead state is removed. Per-coefficient times use the wall clock, and `arith.h`'s modsub and modinv are `trans.h`'s. **Rerun passed** in the clean environment (`make check-clean-env GPU=1 GATE=stage1`, 12.6 min): `make test` (11 programs), `check-standalone`, `make test-gpu` (3), `make test-crash` (the driver's 74 trials and stage 1's 33, none failed), and `make gate-stage1` with every hit set identical and the same replays. One a_d = 420 run took 68.9 s wall with 11.7 s user, so blocking sync is in effect |
| 2026-11-14 | M6 | **Gate passed; M6 done.** `polyselect run` (`src/driver/run_cmd.cpp`; work plan in M6 above) takes N, the job parameters and stage 1's bounds to best.poly in one command and one run directory, under `canonical-v1`. Its steps are stage 1 (M5); the e0, deduplicated and size-optimized per published unit, committed in order to the framed `stream/e0.log`, with the top extract kept online (`stream_e0.h`); `rank`; then the ropt pipeline unchanged. The frame code is shared with `hits.log` (`framelog.h`), the pipeline and stage 1 are libraries (`pipeline.h`, `stage1_run.h`), and `polyselect import` and `stage1` take `--policy`. `canonical-v1` breaks e0 exp_E ties by the raw polynomial's text, so a result depends only on the set of published polynomials. `make check-clean-env GPU=1 GATE=run` passed in 37 min (source `62c2067a`), with home hidden and Python masked: `make test` (11 programs), `check-standalone`, `make test-gpu` (3) and `make test-crash`. That last ran the driver's 74 trials, stage 1's 33 and `polyselect run`'s 55: kills at every e0 and rank commit point, at stage 1's and the pipeline's, with units in reverse order, at the target count's stop, by Ctrl-C once and twice, and at 7 fixed times (7 of 7 hit). Some resumes switched between streamed and not, and other settings and a damaged e0.log were refused. Then `make gate-run`, on a bounded C194 (a_d 60060, 120120 and 138600, special-q 1e8–1.1e8, 1,353 unique polynomials, best.poly in 255 s). The streamed run, the batch path (stage1, import --policy canonical-v1, ropt), the default run, and kills during stage 1, at the stream's second commit and during breadth all left the same top_input.ms, resopt output, best.poly, finalists.poly and summary.json. The import's e0.txt equals e0.log's E blocks joined. Legacy-v1 is unchanged: on the CPU the M5 binary and this one give the same outputs and checkpoints for import and ropt. gate-driver (legacy-v1 on the GPU, about 2.6 h) wasn't rerun |
| 2026-11-14 | M6 | **Streaming measured; it stays optional** (`measurements/20261114_run/`: C157 at a_d 420, 480 and 540, whole special-q range, 60,384 unique polynomials, cut-down ropt, five interleaved rounds, the same best.poly in all 30 runs). On the GPU, streaming sopt e0 beside stage 1 took the GPU from stage 1 nearly one for one: stage 1 was +37.0 ± 0.8 s of 344, for 36.7 s of sopt. Its small sessions (a quarter of the free VRAM, batches of 2048, 0.25 s launches) also cost 0.98 ms of GPU per polynomial against the import's 0.57 ms. Time to best.poly against stage1, import and ropt run in turn: +33.4 ± 1.0 s (7.2%). The CPU stream (`--stream-cpu`, 2 threads) didn't slow stage 1 beyond noise (+4.0 ± 2.3 s), but couldn't keep up with this C157's 175 unique polynomials/s: +147.6 ± 2.2 s. So `polyselect run` now runs the e0 after stage 1 by default; `--stream` and `--stream-cpu` turn streaming on, and the last of those and `--no-stream` counts. The default had the stream's weakness: CADO's expected stats (about 1.5 ms of CPU per polynomial) were made on 2 threads after each round's sopt. Now each device batch's text is made while the next batch runs, as `polyselect sopt`'s printer does, and the sequential e0 has `--sopt-threads` (8). Second measurement: the default ties the three commands (+0.4 ± 0.9 s of 477 s), and the GPU stream's tail halved (20.8 s, from 35.1), but it still loses, by +19.3 ± 0.5 s (4.0%). At the import's efficiency it would only tie. In process the non-sopt category is dedupe and ranking (24–41 s and 17–35 s on the C188, against the reference's 134 and 175 s), with the stats hidden behind the GPU |
| 2026-11-14 | M6 | A code review found 15 issues; 13 fixed and 2 declined, then the gate rerun. **Settings:** `polyselect run` checks stage 1's settings before it saves the search settings. Stage1Job checks in its constructor and writes in `open()`, so a first run refused for a stage 1 setting saves nothing. **Ctrl-C:** `Stage1Job::run` reset SIGINT to the default when it returned, so a Ctrl-C during the default e0 ended the process (130). A scoped handler (`Stage1Interrupts`, which restores the one before) now covers stage 1, the e0 and the rank step. An interrupted e0 sets status "e0 interrupted", and a Ctrl-C during rank exits 3 after it. **Failure:** a failed e0 stream sets the hard stop, so stage 1 stops at its next batch instead of finishing its coefficient (hours on a C208). **Export:** a rerun keeps `stage1/hits.ms` when `summary.json` has the same published units and the file's sha256 matches. **Frames:** `FramedLog::commit` is now the one commit sequence for `hits.log` and `e0.log` (data frame, done frame, fsync, crash points). It returns the payload offset, so stage 1's copy of the header size is gone. `split_words`, `parse_u64` and `crash_at_unit` are shared. **Memory:** an e0 block's payload is built once and the pool reads it in place. The dedupe set holds 32-byte digests (`DigestHash`, now in `core/sha256.h` and shared with the import). **Cleanups:** `check_run_config` returns the run's policy (`run_policy` removed). The unused members and accessors are gone. The streamed pipeline no longer repeats `pipeline_settings`, and `--stream-take` refuses negatives. `gate_run.sh`'s stream step removes its old snapshot. `ab.sh` checks the GPU before each command of the commands arm, which both measurements hadn't done for the import and ropt (noted in the README). **New crash trials** (59 in all): the refused first run, a finished run's rerun keeping `hits.ms` (same inode), and an injected Ctrl-C (`POLYSELECT_INTERRUPT_AT`) during the e0, per unit and in a round seen after rank. **Declined:** text only for ties in canonical index_e0. exp_E prints to two decimals, so 60,328 of the C157's 60,384 e0 values tie with another (and `polyselect run` keeps only the top extract). Also declined: reusing sopt_run's Printer, which writes to a FILE and stops at its first error, where the stream keeps its text for the commit. **Rerun passed** in the clean environment (`make check-clean-env GPU=1 GATE=run`, 43 min, source `014f530b`): `make test` (11), `check-standalone`, `make test-gpu` (3), `make test-crash` (74, 33 and 59 trials, none failed) and `make gate-run` (0 failures; streamed best.poly in 278 s) |
| 2026-11-14 | M7 | **Stage 1 lanes** (`measurements/20261114_stage1_gaps/`). nsys: on a C194 golden slice the GPU was idle 11.4% of the time (the live C208's figure; 16.4% on a C157 slice), almost all at the host's seven waits per batch (the engine's bucket maximum, candidate, dedup and match counts, then the found count, the end event and the hits) and the step between batches; each wait leaves the GPU idle 50–120 µs. Under WSL2 blocking sync doesn't sleep: a waiting thread burns a core in system time (`synctest.cu`), so the saturated host thread of open question 5 was waiting. Now a coefficient's batches run on lanes (`--lanes`, default 2: a stream, buffers, engine and thread each), made and checked in order on the coefficient's thread, so hits and counts are unchanged; the engine's last three waits are one (the arena path emits before its match count is read), and lanes wait by polling with 20 µs sleeps on a 1 µs timer slack (`--gpu-wait poll`, the default; `block` is blocking sync; polling on the default 50 µs slack made some runs 24% slower). A/B on the C194 slice, five rotating rounds at load 3–4, hits.log identical in all 40 runs: M6 40.21 s; two lanes blocking −7.7% at 1.96 cores; polling −6.7% at 0.50 cores (M6: 1.0); two lanes leave 3.6% idle. A third lane didn't pay. Gates: `make test` (11, with a lanes test on the host reference: 3 lanes equal 1, a lane's failure and a stop come back), check-standalone, `make gate-stage1` (every golden at two lanes, the tiny-capacity run, the CPU reference slices, and a new `lanes` step at 1 and 3), `make test-crash` (74/33/59), and `make check-clean-env GPU=1 GATE=run` (gate_run's C194 stage 1 80.2 s against M6's 89.9 s; best.poly in 250 s against 278 s). Found on the way: `tests/crash_run.sh`'s two Ctrl-C-in-the-e0 trials (M6) called `resume_and_compare` before it was defined, so they never checked the resumed run; moved after it, they run and pass (59 trials, 0 failed) |
| 2026-11-14 | M7 | **Lanes: review fixes** (`/code-review xhigh` of the lanes, 12 findings). The arena's emit kernel, now launched before the host reads the flags, read arena slots left unwritten when the match total passed the value cap (stale or never-written values whose q index could pass the batch: an out-of-bounds read); it now reads the overflow flag on the device and emits nothing. The host reference runs one lane unless `--lanes` says otherwise (two had doubled its memory, 1–2 GB a batch). Batches go to lane i mod lanes instead of a shared queue, so a lane's buffer growth and replay counts don't depend on which thread was free. A job is queued before it is submitted (a throw in between freed a job a lane was running). The Engine frees its pinned flags and events when its constructor throws (an extra lane that doesn't fit is now an expected failure). A lane's size is at least its transform output, in case another process freed memory between the two `cudaMemGetInfo` calls. The 1 µs timer slack is set for a batch and put back after it, not left on the thread (with `--lanes 1` that was the main thread, through the e0 and ropt). The coefficient line's engine time says when it is summed over overlapping lanes (the C194 slice: 48.8 s of engine in 37.2 s). `gate-stage1`'s lanes step runs one lane with `--gpu-wait block` (no gate covered blocking waits) and three polling. Not changed: lanes made per coefficient (a production coefficient is thousands of batches, so the boundary costs about one batch of overlap), and capacities shared across lanes (no golden grows any at the default capacities). Gates: `make test` (11; the lanes test also checks batch i on lane i mod 3), check-standalone, `make test-crash` (74/33/59), `make gate-stage1` (0 failures; its lanes step now runs one lane blocking and three polling). A third A/B on the C194 slice (`runs_c194_3.tsv`) ran under a load of 3–18 from the user's jobs: two lanes still beat M6 on average (blocking −5.7%, polling −3.2%), but the pairs spread over 6–10 s, so it can't say whether the review changes cost anything; a quiet rerun is still to do. hits.log was identical in all 15 runs. `tests/gpu_free.sh` gained `GPU_FREE_IGNORE_PIDS`, which leaves out of its linear-algebra check a process the user has said won't reach the GPU (their msieve `-nc2 ... all_matbuild=1`, which builds matrices and stops) |
| 2026-11-15 | M7 | **sopt descent: no bit-identical lever** (`measurements/20261115_sopt_descent/`). ncu on a descent launch: 89% of stall samples in CADO's FP64 skewness root finder (`dpoly.h`), 8% `mpint.h`, 0.3% the `Int<128>` alpha discriminant; 255 registers, 16.7% occupancy, 78% short-scoreboard stalls. Launch bounds for 168, 128 and 80 registers (five rotating rounds, 20k C188 e0 polys) gave 14,784 workers instead of 12,288 (the scratch memory caps them), and the descent stayed at 10.65–10.78 s against 10.68 s. Fewer workers (one run each): 2,944 took 23.1 s, 5,920 took 13.6 s, so throughput levels off by the default. All outputs identical to CADO's. Not adopted; the source is unchanged. The descent's lever is now less FP64 work, which changes results |
| 2026-11-15 | M7 | **Lanes: quiet retest** (`measurements/20261114_stage1_gaps/`, fourth A/B, load 1.8–2.8, after the user's LA). With the review fixes, two lanes polling are 5.2% faster than M6 (37.78 s against 39.87 s) and blocking 6.2%. Pairs within 0.4 s; hits.log identical in all 15 runs. Against the second A/B (load 2.7–4.1) the gain is 1.5 points smaller (M6 0.34 s faster, the lanes about 0.28 s slower). Two sessions apart, that can't be told from the machine; if it's real, the round-robin assignment is the likely cause. Left open: at most 0.8% of the slice |
| 2026-11-15 | M9 | **Option B as packed slots: stage 1 14.8% faster, hits unchanged** (`measurements/20261115_option_b/`). msieve-s's Option B includes Option A's failed fusion (+25%), so the bound measured a packed-slot design: throwaway builds on the C194 golden's slice, five rotating rounds at load 1.9–2.7. Bound: 14.8% without the transform's value array, 10.3% with it (nsys: the match count, dedup and secondary hash were 10.8% of device time, the value store 15% of the transform, one wait less per batch). Over the user's 10% rule, so built in the tree. The bucket is the top 14 bits of h = key × mix mod 2^key_bits; the slot holds h's low bits and the entry's index; the filter hashes those bits and writes each survivor's (bucket, bits) and index; a stable pair sort, then `emit_collisions_kernel` pairs equal keys (reloaded from the root array, so the hash bits can be cut when the index needs room; nothing falls back), taking q and p from the entry's position through a per-coefficient p table. The transform writes no values (`trans.h`'s `kValues`; the host reference still does). The dedup, the secondary hash, the rescan of all n entries, the match arena and the value buffer are gone, with their replays and the log line's value and arena fields; three waits a batch remain. Real build against base: 32.10 s against 37.66 s (−14.8%, pairs −5.52 to −5.62 s), equal to the bound; hits.log identical in all 10 runs; the emit is 12 ms of device time over 1,622 batches. msieve's dedup and matched counters equal msieve-s's on every golden (C194 q1e8 4,256,212 / 9,619,347); the filter's candidates are 0.04–1.4% fewer, since it hashes h's bits. Each lane's buffers after the filter are about 110 MB smaller at the default capacities (counted from their sizes, not measured). Gates: `make gate-stage1` (0 failures: three goldens, `--test-caps` with 2 bucket, 2 candidate and 5 found replays and the hash cap in every batch, five CPU-reference slices byte for byte, one lane blocking and three polling) and `make check-clean-env GPU=1 GATE=run` (`make test` 11, check-standalone, `make test-gpu` 3, `make test-crash` 74/33/59, `make gate-run` 0 failures: its C194 stage 1 68.7 s against M7's 80.2 s, best.poly in 240 s against 250 s) |
| 2026-11-15 | M9 | **Packed slots: review fixes** (`/code-review xhigh`, no correctness bug, 11 lower-severity items: 9 fixed, 2 declined). The GPU transforms take no `p_out` or `shift`; without values, pp32_r64 keeps its running products in the root array's first-root slots, as pp32_r32 and pp64_r64 do (the host reference keeps msieve's code, so the CPU-reference slices check the device against it). So the GPU lanes reserve no value array (200 MB each at the default capacities), and the lane-count estimate drops it. A batch whose slot hash bits are cut is counted (`hash cuts` on the coefficient line). `--test-caps` also caps a slot at 24 hash bits, so the emit gets runs of unequal keys: on the C157 the candidates rose from 68.3M to 131.7M with the hits and dedup/matched unchanged (17,344,960 / 35,196,261), which the gate's caps step now checks against the golden step's run. `key_root` is one PS_HD helper in `trans.h`, used by the emit and the host reference. Comments fixed: the file header (the reference's kernels end at the filter), the lane-memory note, `key_root`'s, and CLAUDE.md's note on the layout (three places encode it: `entry_q_p`, the p table, `run_batch`'s group bases). Declined: loading a run's keys once (the emit is 12 ms of 6 s on the C194 slice, runs about two entries), and moving the new kernels into `ps::dev` (the file's kernels sit in its anonymous namespace; the rule is about the log, which they don't take). Found on the way: `make check-clean-env GATE="stage1 run"` split the unquoted list in the Makefile and failed; now quoted. Gates: `make check-clean-env GPU=1 GATE="stage1 run"` (`make test` 11, check-standalone, `make test-gpu` 3, `make test-crash` 74/33/59, `make gate-stage1` 0 failures, `make gate-run` 0 failures: C194 stage 1 69.3 s, best.poly in 252 s) |
| 2026-11-15 | after M7 | **Six real jobs against the CPU pipeline** (`measurements/20261115_backups/`; the user's `~/msieve-s/backup_*`, made on this machine with its CADO, whose stage 2/3 ran only on msieve-s's `full_optimization_pipeline.sh`). `polyselect import` then `polyselect ropt` with the user's job parameters (I passed through as msieve-s's production runs use it: `job:32,33,15` with lattice `15,16384`, `16.5` with `17,32768`; 7 q points over the user's q range). Import: the deduplication (`cmp_polys.py`) and every e0 pair against the backup's `cado_sopt_unsorted.txt` (`cmp_sopt.py --skip-raw-stats`: CADO's sopt prints the raw polynomial's statistics, import doesn't) agree on all six, 6,585,774 pairs; 10 were redone on the exact path, as flagged. Quality, all scored by one scorer under the job's bounds and window, the CPU side's 32 best (of CADO ropt's 150, msieve -npr's best 5,000, and the C210's deep runs) given the same skew proposals as polyselect's final: polyselect against the CPU's best C156 −0.007%, C207 +0.002%, C166 +0.012%, C170 +0.009%, C188 0.000% (CADO ropt's best is polyselect's winner), each time the same stage 1 hit; C210 +0.731%, from a hit whose best CPU rotation (deep runs included) is 5.5% below polyselect's, since the CPU tools rank by MurphyE under CADO's default bounds. CPU-only hits among each job's 10 best are 3.6% or more below the best. Stage 2/3 25–52 min a job on the GPU. No test sieving (the user: the window estimate has worked well enough) |
| 2026-11-15 | after M7 | **The funnel on six real jobs** (`measurements/20261115_funnel/`). A review by another model session, pasted in by the user, read the six run directories; `funnel.py` and `geometry.py` check its figures and all reproduce. Winners came from e0 ranks 2–145 of 0.36–2.0M hits (seed ranks 1–156 of 300). Resopt barely reorders: 4–7 seeds from e0 ranks 501–1000. On the C170 and C210 the winner's family was breadth rank 11 and 6, lifted 9.4% and 8.5% by depth and murphy; picking by breadth alone would have been 4.7% worse on the C170 (0.65% on the C210, at the noise of comparing breadth and final scores; the review's "breadth under-calls by 5–8%" mixed these two measures). 11 of 96 deepened families gained ≥1%, up to 11.6%. The 17th family is 0.1–0.4% behind the 16th. The cell caps keep breadth at the full budget in 8–21% of searches on the C188 to C210, depth in 2–3 of 16 on the C170 to C210. With msieve's default norm, special-q is clamped at 2^32 − 1 from the C188 up, where the size bound asks for 1.0–3.2 × 2^32 (C188) and 24.1 × 2^32 (C207, C210). On the C207 and C210, the two most clamped, the e0 best 1,000 lean to small raw \|c3\| (67–69% below the median, against 47–55% on the C156 to C188). (Corrected the same day, next row.) Plan: "Next, from the six real jobs" under "After M7" (test sieve the C170 and C210 first, then funnel width on the imports, special-q sub-range units as an M8 prerequisite, the norm sweep with a tail-rate metric); the work-unit note; two risks (WSL2-only tuning, `make clean` and run directories). Window estimates only; nothing test sieved |
| 2026-11-15 | after M7 | **Correction: the special-q clamp, not the norm cap** (`measurements/20261115_funnel/`, second review by the same model session). The previous row's first version said the norm cap (1637.8 m0^0.7) holds special-q below 2^32 on the large jobs, so a looser norm needed engine work. `geometry.py` now ports `coeff_bounds` and `coefficient_ranges` (reproducing `test_stage1.cpp`'s C157 values) and shows otherwise. The cap's constant comes from msieve's CPU sieve. In the GPU sieve's geometry (this tree and msieve-s's), 2^32 comes at about 630 m0^0.7, so on the C207 and C210 the capped norm still asks for 24.1 × 2^32. The clamp in `coefficient_ranges` (`search.cpp`, MAX_SPECIAL_Q) cuts it, as it does on the C188 at the default norm (1.0–3.2 × 2^32). A looser norm is one constant and, with special-q clamped, only narrows p (C210 a_d 138600: p 20.3–48.8M to 17.3–41.5M without the cap). Searching q above 2^32 is the engine change. Also: the C210's 0.65% breadth-only gap is at noise level (final against breadth scores shift 0.0–0.6% where depth changed nothing), and the sign note on `c170_top.poly` now says to negate all six c_i |
| 2026-11-15 | after M7 (4a) | **64-bit special-q built; GPU checks pending** (`measurements/20261115_wide_q/`). Evidence first (`measurements/20261115_as3366/`): on AS3366's C208, hits come at the same rate per special-q root at every q up to the clamp; the share of e0's best 10,000 per hit rises from 0.91 (q ~ 1e8) to 1.04 (q ~ 1e9.5) and falls with a_d from 1.20 (360360) to 0.81 (3243240), so q above 2^32 on small coefficients should give about 40–50% more good hits an hour than new ones. msieve's size formula (24 × 2^32 there) predates msieve-s's ×64 p range (the user's change at Gimarel's suggestion, ×32 then ×64 in 32dcfe5), so how far up it pays is to be measured. The change: an explicit `--qmax` above 2^32 − 1 lifts msieve's clamp up to it (the formula still caps it); `SpecialQ` has a 64-bit q and high words for q² and its root mod q², `Found` the root's high word; the three transform kernels reduce them mod p² through `s1_mod_wide` (msieve's `lo % pp` when the high word is 0; otherwise out of line, with 2^64 mod p² cached per thread) and take q's gcd with p through `s1_gcd_q`; the factory's products and bounds are 64-bit, its CRT and roots 128-bit; `handle_collision` takes a 128-bit root; `--qmin` above `--qmax` is refused. Host tests (`make test`, 11 programs, 0 failed): the wide arithmetic on 600,000 cases; the ranges; the factory's roots on two windows above 2^32 (one at 3 × 2^32, 89% of roots past 64 bits) exact by GMP; the three kernels on 120 wide batches equal to msieve's narrow path. First search above 2^32 (CPU reference, C194 a_d 60060, q 2^32..2^32 + 3e5): 8,270 roots, 10 collisions, all passing Kleinjung's check, 10 polynomials. `/code-review xhigh`: no correctness bug, 12 smaller items fixed (the gate's reference window moved to 3 × 2^32 and must have hits; not-coprime counted; the empty window refused; the wide branch out of line; one u128 conversion; comments). Pending, after the wide-funnel ropt: `make test-gpu`, `make gate-stage1` with its new `wide` step, the C194 slice A/B against the committed tree |
| 2026-11-15 | after M7 (4a) | **64-bit special-q gated** (`measurements/20261115_wide_q/`). `make test-gpu` 3, 0 failed. `make gate-stage1` 0 failures: the three msieve-s goldens identical below 2^32, caps, five CPU-reference slices, lanes; the new `wide` step's two GPU windows above 2^32 (2^32 and 3·2^32, 1e7 each) gave 368 and 371 polynomials, every admitted collision passing Kleinjung's check and none sharing a factor with q, and a window at 3·2^32 equal to the CPU reference (6 polynomials). A/B on the C194 slice (five interleaved pairs, load about 9): 32.95 s against the committed tree's 32.59 s, +1.1% (+0.22 to +0.65 s in every pair), hits identical. Likely the 40-byte special-q records and the high-word tests; a split layout (high words apart, read only for wide batches) should recover it. The first attempt at these checks didn't run the gate (its GPU check, right after `test-gpu`, refused while utilization faded); the chain now retries |
| 2026-11-15 | after M7 | **AS3366's C208: stage 2/3, the wider funnel, and stage 1 above 2^32 started** (`measurements/20261115_as3366/`). The user's partial msieve-s stage 1 (a_d 360360 × 1..9, 1,363,534 hits, 66.8 h, every coefficient to the 2^32 clamp) through `polyselect import` (956 s; 1,330,524 unique) and `ropt` with the C207's parameters (1,642 s): skewopt 1.8044e-15, Res(f, g) = 4N, 8.9% below the tracker's regression line for the size (a fit of the best E per size over the tracker's records, `tracker_fit.py`: 1.98e-15 locally, sd ×1.10; msieve's own estimate 1.95–2.24e-15) and 15% above the tracker's 208-digit record (another composite). The six backups' winners on the tracker's scale: the same polynomial as the submitted one on the C166, C188 and C210; on the C156 and C170 the user submitted the polynomial msieve's scale rates 2.3% and 2.1% higher, which the job window rates 1.45% lower and the same (`measurements/20261115_backups/tracker_scores.txt`). The wider funnel (4× breadth and depth cells, 32 depth and 8 murphy families; 2.3 h against 47 min): the same winner, depth identical on all 16 common families. Then, at the user's request, stage 1 on the same 9 coefficients over special-q 2^32..2^33 (990 million roots, 0.86 of the pass below; perhaps 45–55 h), gated on the checks above, with a watchdog that stops it if CUDA linear algebra starts; started 22:25 |
| 2026-11-17 | after M7 (4a) | **AS3366's C208 above 2^32: 7 of 9 coefficients, the same winner** (`measurements/20261115_as3366/`). Stage 1 over special-q 2^32..2^33 on a_d 360360 × 1..7: 807,946 hits in 38.9 GPU hours, at the same hits per special-q root as below 2^32 on every coefficient (within 0.5%); every admitted collision valid, 0 not coprime. Stopped after 2522520 by one SIGINT (the user wanted the GPU); 2882880 and 3243240 remain (about 17 h; rerun `stage1_hi.sh`). Quality per hit (e0 at effort 0, each coefficient's two bands pooled): the new band holds 1.02–1.05 of its share of the best 10,000 on all 7, even at the best 1,000 and 100. CPU ropt of the new 360360 band (12 seeds, breadth only, while stage 1 had the GPU): 1.791289e9, identical to the GPU's later result for that family. Stage 2/3 on both corpora (`union.sh`, `union_ms.py`, queued behind stage 1's exit: an interrupted stage 1 exports no `hits.ms`; 2,116,267 unique hits; import 1,688 s, ropt 1,835 s): the new band is 37% of the hits, 47% of the seeds, 9 of the 16 deepened families and breadth's 2nd and 3rd, but the winner is the same polynomial (window 1.804737e9, skewopt 1.8044e-15), from a family 6th at breadth that gained 4.6% in depth. The new band's best: 0.75% below in the window, 3.9% below on skewopt |
| 2026-11-17 | after M7 | **A C214 (msieve-s stage 1 in `~/msieve-s/msieve.dat.ms`), and the tracker yardstick refit** (`measurements/20261117_c214/`, `measurements/20261115_as3366/`). 2,159,081 hits on a_d 360360 × 1..13, 2,074,991 unique; import 1,562 s, ropt 1,763 s with the C210's job parameters (the user's choice); winner murphy s0004, window 1.769938e9, skewopt 7.2764e-16, Res(f, g) = N, leading the runner-up by 10% on skewopt. The tracker fit placed every record mid-decade; the user noted that most records are world records, often on numbers starting with 1, so the fit now also uses each size's best's own log10 N (`tracker_best_prefix.json`, from `?digits=N&limit=1`: mean log10 mantissa 0.42, and 3.4–5.5 near 205–210 digits). On it the C214 is 1.9% below its local line (0.2 sd), AS3366's C208 3.5% (was 8.9%), and the C207 and C210 above theirs (+8.0%, +5.0%) |
| 2026-11-17 | after M7 (4a) | **Second review of 64-bit special-q: 9 fixes, the split layout** (`measurements/20261115_wide_q/`, "Second review"). The user's `/code-review xhigh` found no correctness bug and 10 smaller items. Fixed: `SpecialQ` is msieve's 24 bytes again (`p`, `pp_lo`, `root_lo`), with the high words in a separate `SpecialQHi` array that only a batch with a nonzero high word carries, and the transforms take `kWide` (the narrow instance is msieve's `pp % p^2`); reads go through `s1_q_pp`/`s1_q_root`, so the raw expression no longer compiles; `s1_two64`/`s1_mod_wide_hi` are `PS_HD_CALL_INLINE` (they were strong symbols under nvcc); the factory accumulates in 64 bits below 2^32; `special_q_max` is msieve's per-coefficient value again, with the formula's bound in `CoeffRanges::q_formula`; one 128-bit root in `check_batch`; the window refusals in `tests/crash_stage1.sh`; one test generator; stale line numbers. Measured, not changed: the factory walk ignores the stop flag, but the formula caps it at about 1e11 (5.7 s at 8.5e10). `make test` 11, 0 failed; crash_stage1 37 trials, 0 failed; `make test-gpu` 3, 0 failed; `make gate-stage1` 0 failures (the same 368 and 371 polynomials above 2^32). SASS: the 23 functions outside stage 1 identical. A/B on the C194 slice, five rounds of three builds, hits identical: the split layout +0.1% ± 0.3% against the committed tree, the 40-byte build +0.6% ± 0.3%. AS3366's resume keeps its starting build, `runs/bin/polyselect-503d579d` (`stage1_hi.sh`) |
| 2026-11-18 | after M7 (4a) | **AS3366's C208: stage 1 above 2^32 complete, and stage 2/3 on the last two units alone** (`measurements/20261115_as3366/`). 2882880 and 3243240 resumed on the build that started the run (`runs/bin/polyselect-503d579d`; another build is refused): 180,650 and 184,984 hits in 29,888 s and 30,700 s, every admitted collision valid; all 9 units, 1,173,580 hits in 55.7 GPU hours, exported to `hits.ms`. Stage 2/3 on these two units' hits only (the user: a subset, so a smaller funnel; `last2.sh`, `union_ms.py` with A_D arguments): 359,370 unique, `--extract 250 --seeds 75 --depth-seeds 8` (twice their share of an 18-band union), import 287 s, ropt 1,189 s. Winner murphy s0003 (a_d 2882880), window 1.813213e9, 0.47% above the union's 1.804737e9, but 3.6% below it in the job's MurphyE and 6.4% below on skewopt (1.6888e-15 against 1.8044e-15): the scales disagree, and only a test sieve can decide. `funnel.py`'s depth border now follows the run's depth count |
| 2026-11-18 | after M7 (4a) | **Third review of 64-bit special-q: 10 fixes** (`measurements/20261115_wide_q/`, "Third review"). The user's `/code-review xhigh` found no correctness bug and 11 smaller items. Fixed: a new stage 1 run whose q window misses every unit's special-q range is refused (status 1, before its settings are written), and a run that misses some names each on stdout and counts them; `check_wide_transforms` now also runs tiles of 1–11 special-q, and builds q next to neighbours with the same residue mod p or the same low word, compared against msieve's kernels through distinct 32-bit stand-ins (two kernel mutations, a tile-relative index and grouping by the low word, now fail it); the generator's draws are sequenced; the high words are kept only for windows past 2^32 − 1, and a batch is wide when it has a q of 2^32 or more; `s1_gcd_q<kWide>`, so the narrow transforms are msieve's code with `gcd32` (240–256 SASS lines shorter); `mpz_get_u128` throws out of range; `funnel.py`'s depth border from `depth.json`; `geometry.py` refuses outside the norm table; plan item 4a. Not changed: the wide reduction's doubling loop runs over at most 10 bits for any q the formula allows. `make test` 11, 0 failed; crash_stage1 38 trials, 0 failed; `make test-gpu` 3, 0 failed; `make gate-stage1` 0 failures; A/B on the C194 slice against the second review's build −0.2% ± 0.4%, hits identical |
| 2026-11-20 | after M7 (4a) | **AS3366's C208: test sieve of the two winners** (`measurements/20261120_as3366_testsieve/`). The user's settings for a C208 (lpb 33/34, mfb 64/96, lims 200M/300M, algebraic side, logI 16 J 32768), msieve-s's `pair_testsieve.py` over 17 matched windows of q 60M–1.6B, 1,253,749 verified relations in 1 h 10 min, the GPU idle before every window. last2's polynomial (window 1.813213e9, from a hit above 2^32) against the union's (1.804737e9): yield +14% at 60M, +7% at 156M, even near 350M, −2% to −5% above. At the user's target, 1.35B raw relations with qmax/qmin ≤ 6.5 (`target.py`), the bands are 113.7M–739.2M and 115.4M–749.9M, and last2 needs 0.988 of the GPU days (41.62 against 42.12), yield 1.0096 [1.0044, 1.0147] over the union's band. The window had the right sign (+0.47%, measured +3.5% over its 80M–500M); MurphyE (−3.6%) and skewopt (−6.4%) had the wrong one, the low-q skew effect msieve-s found. Stage 1 above 2^32 bought about 12 GPU hours of sieving for its 55.7 |
| 2026-11-20 | after M7 | **best.poly opens with an msieve-style comment** (the user: "at minimum CXXX, the window murphy, and the entire (skewopt) murphy"). Line 1: C<digits>, the window score and MurphyE under the run's ranking, and the settings; line 2: msieve's "# norm .. alpha .. e .. rroots .." at its best skew, e to skewopt's nine digits. `src/score/msieve_poly.cpp` is msieve SVN 839's analysis (public domain; the file the aliquot tracker's skewopt builds), with a skew search of its own that evaluates skewopt's points; report.txt gives the same E. `tests/test_numeric.cpp` matches the tracker's binary on 694 polynomials (`fixtures/numeric/skewopt.tsv`, `tools/skewopt_golden.py`): best skew and E as it prints them, all equal; two mutations (search precision, msieve's SIZE_EPS) fail it. `polyselect annotate --run-dir DIR` writes the comment into runs exported earlier, from summary.json, and refuses a best.poly that isn't the winner (done for `runs/as3366_c208_union` and `runs/as3366_c208_last2`). `gate-driver` compares best.poly after the comment; `crash_driver.sh` checks the comment, annotate's bytes against the export's, and the refusal. `make test` 11, 0 failed; crash_driver 74 trials, 0 failed; check-standalone clean |
| 2026-11-23 | after M7 | **Which a_d for a degree-5 C217** (`measurements/20261123_c217_ad/`; CPU only, read only, from the run directories). Per hit, the e0 best 10,000 fall with a_d on the C208 and C214 (360360 × 1: 1.20 and 1.27; ×7, ×9, ×11, ×13, which add 7², 3⁴, 11², 13²: 0.69–0.91). Per GPU hour, the C208 (the one job timed per coefficient) keeps the order: hits per root are flat (1.13–1.25e-3) and roots/s rise about 3% a doubling, so ×1..×4 run at 1.08–1.12 of the mean and ×7 at 0.82. Winners' raw a_d (final c5 / λ, λ = Res(f, g)/N) on the five jobs above 187 digits: 138,600 to 2,882,880. None came from the C210's 17-chain up to 7.1M or from the C214's ×7..×13. The C217's geometry (geometry.py's port), projected: 2.1–2.3 times the C208's entries per special-q, so about 2,000–2,500 roots/s and 16–20 h a coefficient on the 5070, and about 155k hits each. The same collision model gives the C214's hits per root to within 3%. Suggested: 360360 × k best first (1, 2, 4, 3, 6, 8, 5, 10, 12; skip 7, 9, 11, 13), then special-q 2^32..2^33 on ×1, ×2, ×4 before going further up in a_d. a_d is a second-order lever (about ±15% per hour) |
| 2026-11-23 | after M7 | **Skew at low q against a_d** (`measurements/20261123_c217_ad/`, "Skew at low q"; the user asked whether too small an a_d makes the skew crush low-q yield). Raw a_d moves skew only weakly. Effort-50 sopt multiplies f by λ (median 6–490 per coefficient), so the seeds' skew falls only 7–19% a doubling of raw a_d. In the window model (each seed's best breadth row, yield at the job's 7 q points), y(qmin)/y(qmax) falls 5.6–6.5% a doubling of skew at I/J = 2 (C207, C208) and 2.4–2.6% at I/J = 4 (C210, C214; flat up to about 2 (I/J) qmin), but moves only 0.5–1.5% a doubling of raw a_d. On the C208 test-sieve pair the model has 87% of the measured low-q slope, 2–4 points low throughout. Where skew bites: the C214 winner (skew 1.12e9 from λ = 1) is about 17% short at qmin relative to its qmax yield, against a typical seed, and wins the window on high q. So check the finalists' low-q profile and test-sieve a tilted winner. a_d's order stands |
| 2026-11-23 | after M7 | **When sopt multiplies the leading coefficient** (`measurements/20261123_sopt_lambda/`; CPU only: `polyselect sopt -cpu` at effort 0 on every 100th C214 hit and on the e0 best 1,000, plus the resopt pairs and seeds of eight jobs). λ = Res(f_opt, g_opt)/N = c5_opt/c5_raw is the denominator that realizes the real x²·g rotation q2 which, with a translation, zeroes c3 and c2 (`find_translations_deg5`, then LLL). On the C214's best 1,000, ‖λ·q2‖ has median 1.9e-6, against 0.25 for a random λ of the same size. The sign of raw c3·c5 agreed with the floating-point root test on 98.5% of the C214 sample. The exact condition uses the translation discriminant in Quality proxies above. The best 1% of hits are 84% opposite-sign, and on the C207–C214 the best 1,000 are 80–83%. Typical hits need λ in the tens of thousands (median 21,352), the best 1,000 68–267, and same-sign good hits 15–25. Effort 0 and 50 give the same λ on 996 of 1,000, and the raw a_d doesn't predict it. After breadth, given effort-50 exp_E, each doubling of λ costs 0.8–2.9% of the window on all eight jobs. Every winner's λ is 1–40, at the 1st–27th percentile of its job's best 1,000. Model scores only. The C208 test sieve preferred λ 40 to λ 4 (a skew effect). A λ-aware seed key is untested |
| 2026-11-23 | after M7 | **Skew against c5 and the norm** (`measurements/20261123_sopt_lambda/`, "Skew"). After ropt, log s = −0.38 to −0.44 · log c5 + 0.47 to 0.54 · lognorm on five jobs (residual ×1.4–1.5), the balanced model s = (K/c5)^(2/5). So at a given c5 a lower skew means a lower norm (about ×0.6 a nat). On the C214, two families with c5 1.1–1.25e8 and equal breadth scores have skews 3.5e8 and 1.2e8 at lognorms 66.96 and 65.18. The best 1% of breadth rows sit ×0.78–0.95 of the c5-only line, and the top families ×0.50–1.42. With λ, raw a_d and sopt skew in one fit over the seeds, given exp_E, per doubling: λ −1.2% to −2.2% (se about 0.2), raw a_d −0.7% to +1.3% (not significant), skew −0.4% to −2.0%. So the λ effect is not a c5-size effect, and a small raw a_d doesn't conflict with it. Suggests test-sieving a low-skew, low-norm finalist against a high-skew window winner (C214: lognorm 65.18, skew 1.2e8, 3.2% behind in the window) |
| 2026-11-24 | after M7 | **C217: the band 2^32..2^33 in the first pass** (`measurements/20261123_c217_ad/`, "The band in the first pass"; the user's question). The allocation model projected more good hits per GPU hour from fewer coefficients over 1..2^33. Its B/A estimate was 1.05–1.06 if the band is only equal per hit, and 1.08–1.10 with its C208 edge, for 4–9 base units (`plans.py`). Most of the gain comes from staying on ×1, ×2, ×4 (1.10–1.24 per hit) instead of moving on to ×3, ×6, ×8 (1.00–1.06). About half as many coefficients for the time (each is 1.86 base units, 30–37 h of 5070 projected). Run directories per (coefficient, band) keep units at 16–20 h. The C214's band (running) checks the edge. Expected gain is small: a fraction of a percent of sieving time |
| 2026-11-24 | after M7 | **Why hits from a larger special-q score better** (`measurements/20261124_q_quality/`; the user's question; CPU only). Across the sampled C208 q bands, the median \|ν\| (the c3 left after the real x²·g rotation that zeroes c2) is the same in every band, as are the sign split and the a_d mix. Only P = Y1 grows against \|ν\| (median 0.007 at q ≈ 3e7, 0.41 at 1e9.5). The gain is all in the opposite-sign hits that sopt translates (best10k/hit 1.52 → 1.76; same signs flat; the C214 the same). In sopt's candidate translations, Y1 multiplies each rational approximation's error. Small Y1 clusters the candidates near the same translation and LLL often returns the same λ. Y1 also enters the integer rotation lattice and the rational polynomial. Test (a patched copy of the exact sopt, matched C208 samples): shrinking the high-q hits' spread to low q's makes them score as low q (mean e0 61.557 against 61.579, median λ 80k against 84k), and widening low q's matches high q (61.363 against 61.363). The common candidate spreads narrowed the mean e0 gap to 0.026 nats (61.251 against 61.225). The shares reaching the job's best-10,000 cutoff were 1.00% and 1.27%. Both samples gained 0.33 and 0.14 nats, +23% and +10% in the best 10,000, at about 10× sopt time. It saturates near P/\|ν\| ≈ 1: the small jobs' best hits are at 15–215 (hence the flat C170), the C208's band above 2^32 at 0.64. Not a production change: it needs the port and GPU kernels, gate-sopt, a funnel run and a test sieve. |
| 2026-11-24 | after M7 | **Quality proxies, stage by stage** (`measurements/20261124_proxies/`; the user's question and follow-up; CPU only; written up as "Quality proxies" above). Stage 1 rejects nothing: on the C208 above 2^32 and on a small job, every collision is admitted, 0 over the norm. So it can't eliminate fewer; the norm only sets the geometry (p_max ∝ (m0/B)^(2/3), \|ν\| scale coeff_max/2048). Before sopt, against e0: a_d, the raw sup norm and raw \|c3\| on small jobs have ρ 0.01–0.07. The sign of ν·c5 has 0.67–0.79 (C146, C161, C208, C214); 74–83% of the e0 best 1,000 are opposite-sign. A lookup of sign, \|ν\| and P/\|ν\| has 0.70–0.78, AUC 0.70–0.75 for the e0 best 1%. It is no filter: 3 of 11 winners are same-sign hits, and the C214's sits at the lookup's 80th percentile. Over each job's 300 seeds, against the best breadth window: effort-50 exp_E 0.22–0.46, lognorm alone −0.11 to 0.31, exp_E + 0.05–0.2 nats a doubling of λ 0.52–0.78 on all nine jobs (in-sample). Winners were e0 rank 2–7 on 8 of 9 jobs, 145 on the C170. |
| 2026-11-24 | after M7 | **`--no-q-bound`: special-q past msieve's size formula** (`measurements/20261124_q_past_cap/`; the user's question about the C148's 7.4e7 bound, and a plan from another session). The formula's q_max = 2·norm^(10/3)/m0^(7/3) comes from the stage 1 norm (constant 1.04e11 from about C198, where the m0 cap sets the norm), and msieve-s's ×64 p range makes it a work budget, not a correctness limit. New opt-in `--no-q-bound` (stage1 and run): an explicit `--qmax` is absolute; recorded as `"bound": "none"` in `stage1/settings.json`'s audit (a resume must match); the default unchanged and writing nothing new. Without the bound the q factor base reaches min(q_hi, 200000). Tests: `test_stage1` `check_no_q_bound`, 4 new `crash_stage1.sh` trials (42/0), `gate_stage1.sh` step `nobound` (C157 a_d 420 at 10–10.7× its bound: 7,153 hits all valid; GPU = CPU reference at 10×, 17 hits); `make test` 11/0, `make test-gpu` 3/0, `gate_stage1.sh` 0 failures. C166 (AS9336) a_d 2520 and 5040, below the bound against bound to 10×: hits per root 1.015 and 1.001 times, the same roots/s, 0 of 225,442 collisions rejected; e0 per hit neutral within about 5% (the band below 1.05 ±0.02 in the pooled best 10,000, 0.99 in the best 1,000, 0.84 in the best 100). The C148 rerun (a_d 420, 840, 1260 to q 1.2e9) recovered the same below-bound winner. Its best above-bound family placed third. The C214 upper band was subsequently scored on its own with stock sopt. No default changed |
| 2026-11-24 | after M7 | **A review of the plan by GPT Astra, checked** (pasted in by the user; CPU only). Reproduced: (1) the exact condition for cancelling c3 and c2 together, (10c5 + 2t·c4)k² + (4c4 + 2t·c3)k + ν = 0 with t = Y1/\|Y0\|. The translation and rotation discriminants had the same sign on all 20,750 C214 sample hits, and on the C148, 7 of the e0 best 1,000's same-sign hits have a real solution. (2) The double solver missed real roots on 141 hits (0.68%) and reported spurious roots on 157 (0.76%), for 1.44% disagreement. Recovery lowered mean e0 by 0.406 nats on the 141. Removing spurious roots raised mean e0 by 0.186 nats over all 157, with 30 worse by more than 0.005. Both CPU timings included the exact-root calculation (`measurements/20261124_sopt_roots/`). The first sopt trial compares stock and add-only recovery on the C214 union. (3) On the C208 union, plan B (×1, ×2 to 2^33) gets 10.13 best-1,000 hits a stage-1 hour against plan A's (×1–×4 to 2^32) 10.02: about 1%, not plans.py's 5–10%. For the C217, start with 360360 × 1, 2, 4 and reallocate from measured rates. (4) The λ key e50 + 0.1 log2 \|λ\| admits 82 new parents of 300 on the C214; sopt flips c5's sign on 472 of 1,000. (5) e0 sopt is 35% of stage 1 on the C148 (218 s against 626 s), and under 1% on the C208. (6) The C208 union's winner is e0 rank 16 in its own input. Corrected in the READMEs and "Quality proxies": the proxies' AUC sample (now uniform; figures moved by 0.04 at most); the Y1 effect (candidate spread explains most of the matched mean e0 gap); "raw a_d has no effect" (no consistent effect; the C210 alone +1.27%, se 0.33); and "the widths have margin" (survivorship; the C170's breadth-rank-15 family ended 0.012% behind; a trial deepening families 17–32 would test it). |
| 2026-11-24 | after M7 | **`tests/gpu_free.sh`: matrix builds aren't linear algebra.** The user: msieve's `all_matbuild=1` and `only_matbuild=1` build matrices on the CPU and stop, so they shouldn't hold up GPU work (twice today their `-nc1 -nc2 ... all_matbuild=1` paused a run). gpu_free.sh now leaves out any line with either option, saying so on stderr; any other `-nc2`/`-nc3` msieve or bwc still refuses. Checked with stand-in processes: an `only_matbuild=1` and the user's live `all_matbuild=1` pass, an `-nc2 -nc3` refuses. `GPU_FREE_IGNORE_PIDS` stays for other processes the user clears |
| 2026-11-24 | after M7 | **C214: the band 2^32..2^33 wins** (`measurements/20261117_c214/`, "The band 2^32..2^33"). The user's RTX 5080 searched 11 of the 13 coefficients over 2^32..2^33 (92 GPU hours, 1,561,353 hits, all valid, 1.16e-3 a root as below 2^32). Stage 2/3 on the band alone (a union would redo `runs/c214`; no scoring change since): window **1.905621e9 against 1.769938e9 (+7.7%)**, MurphyE +5.3%, skewopt 7.8229e-16 against 7.2764e-16 (+7.5%), +5.6% over the tracker's local line (was −1.9%). The winner is a_d 1081080 at q 1.28 × 2^32, the band's e0 rank 1 and breadth leader; the band's second family (1.8051e9) also beats the old winner. Model ranking only |
| 2026-11-24 | after M7 | **Code review fixes for `--no-q-bound` and the gpu_free.sh matrix builds** (`/code-review xhigh` of the working tree, 8 findings, all fixed). **gpu_free.sh:** a matrix build counts only as msieve's own process (argv[0] `msieve...`) without `-ncr` or `skip_matbuild=1`; a shell or wrapper whose command line holds the build (it may chain linear algebra after it) refuses again. Checked with stand-ins: two msieve builds pass, a `bash -c '... all_matbuild=1 && ./msieve -nc2 ...'` and an `-ncr all_matbuild=1` refuse. **Settings:** `--no-q-bound` now records the window's top as `"qmax_absolute"` in place of `"qmax"`, so a build from before the flag stops at the missing key (even with `--allow-other-build`) instead of applying the bound to the units left; the first record, `"bound": "none"` beside `"qmax"` (`runs/as33733380_nobound`), is still read (checked on a copy: the window searched). A resume whose arguments a new run would refuse (`--no-q-bound` without `--qmax`) is now refused as a settings mismatch, with the reason. **Tests:** `check_no_q_bound` requires admitted collisions and a polynomial (the old window, 300 wide, had none: now 3000 wide, 125 roots, 1 polynomial); the crash trials check the key, run the directory-only resume with `--cpu-reference`, and require the mismatch refusal for two resumes (43 trials, 0 failed); `qroots --window-nobound` builds the unbounded factor base. Docs: CLAUDE.md and the Makefile list the `nobound` gate step. `test_stage1` ok; `gate_stage1.sh nobound` not rerun (CUDA linear algebra was running) |
| 2026-11-25 | after M7 | **AS1464 (C158) and AS3270 (C157) with a_d 420 alone, past its bound** (`measurements/20261125_as1464_as3270_420/`). The user's choice in place of polylocal's tier (multiples of 420 to 400,000): `polyselect run --coeff-list` 420 with `--no-q-bound --qmax` set by `qroots` and a 25 s calibration window for about 400,000 polynomials (5.96e9 and 6.24e9, 35x and 46x the size formula's bound), with the user's C156 job parameters. 395,375 and 396,945 polynomials (calibration within 1.2%), every collision valid, about 63 min each on the 5070. Winners: tracker E 2.461e-12 (0.913 of the records' line) and 3.188e-12 (0.977), their hits at q = 2.43e9 and 5.17e9 (14x and 39x the bound; 96–97% of the roots were past it). The default arm, the control, was left for later (the user wants the GPU back). Runs trimmed to 55 MB each, hits kept as `hits.ms.xz`. Nothing submitted |
| 2026-11-26 | after M7 | **C204 on the rented RTX 5080, done** (the user's run; `runs/c204` and `runs/c204_opt` are on the box). Stage 1: polylocal's C201–C215 tier (multiples of 360360, 2M target) with `--qmax 2^33`, six coefficients (360360–2162160); the target was crossed in the sixth, as `qroots` predicted on 2026-11-25 (about 1.30e-3 polys per root, 12,000 roots/s). Stage 2/3 there with `polyselect import` and `ropt`, the user's parameters `job:33,34,15.5,140000000`, lattice 16,16384, qband 140M–840M: 2,378,471 inputs; winner depth s0025, score 2.542754e9, MurphyE 7.080535e-09, tracker E 3.5574e-15 at skew 2.63e8, 0.983 of the records' line at log10 N 203.04 (3.620e-15, `measurements/20261115_as3366/tracker_fit.py`). Its stage 1 hit (c5 12972960 = 36 x 360360, the multiplier; Y1 628127231992114295717273) has q below 2^32 under every split of Y1 (2.2e9 to 3.4e9). `results/` copied here to `runs/c204_opt/results` (SOURCE.txt). Model ranking only |
| 2026-11-27 | after M7 | **C192 (stdkmd 91999_282) on the rented RTX 5080, done** (the user's run; the run directory is on the box, `results/` copied to `runs/c192/results`, SOURCE.txt). `polyselect run`, all three stages: polylocal's C187–C200 tier (multiples of 138600, 1.6M target) with `--qmax 2^33` (the size formula allows about 1.5e10), the user's 15e parameters `job:32,33,15,50000000`, lattice 15,16384, qband 50M–240M. 1,989,471 unique polynomials (a fourth coefficient ran). Winner breadth s0003, score 7.410909e8, MurphyE 1.487426e-08, tracker E 1.9651e-14 at skew 1.08e8: 1.003 of the records' line at log10 N 191.87 (1.959e-14). Its hit's q is 4,784,530,711 = 17·41·211·32533 (1.11 x 2^32; the other splits of Y1 would need a q prime above the factor base's 200000), so from the band above 2^32, which held about 46% of the roots. Model ranking only |
| 2026-11-27 | after M7 | **Seed ranking, C214 finalist choice and stage 1 allocation on the RTX 5070.** The frozen λ key reproduced the C214 and AS1464 finalists. Fresh matched windows favored C214's s0008 by 1.09% in projected relations/s. Bounded multiples of 420 won the model comparison on AS1464 and extended q on 420 won on AS3270. [Results and implications](#november-27-experiments) |
| 2026-11-27 | after M7 | **AS1512 (C173) on the rented RTX 5080, done** (the user's run; `results/` copied to `runs/as1512/results`, SOURCE.txt). `polyselect run`, all three stages: polylocal's C173–C186 tier (multiples of 27720 to 1.2M polynomials, q to each coefficient's bound, all below 2^32) with the user's C170 parameters `job:30,31,14,25000000`, lattice 14,8192, qband 25M–105M. 1,326,849 unique polynomials. Winner murphy s0001, score 1.664351e8, MurphyE 2.938792e-08, tracker E 3.1724e-13 at skew 9.08e6: 0.992 of the records' line at log10 N 172.74 (3.199e-13). Its hit is a_d 166320's at q = 1.42e9 (0.88 of the bound), times −2 in size optimization. AS2712 (C188) follows on the box. Model ranking only |
| 2026-11-28 | after M7 | **AS2712 (C188) on the rented RTX 5080, done** (the user's run; `results/` copied to `runs/as2712/results`, SOURCE.txt). `polyselect run`, all three stages: polylocal's C187–C200 tier (multiples of 138600 to 1.6M) with `--qmax 2^33` (138600's bound 6.8e9), the user's C188 parameters `job:32,33,15,50000000`, lattice 15,16384, qband 50M–240M. 1,680,441 unique polynomials. Winner murphy s0043, score 1.01132e9, MurphyE 2.049872e-08, tracker E 3.3333e-14 at skew 7.77e7: 0.901 of the records' line at log10 N 187.53 (3.700e-14; the records scatter about x1.06), the lowest of this week's jobs against it. Its hit's q is 3.6e8–8.7e8 under every valid split of Y1, far below 2^32. Model ranking only |
| 2026-11-28 | after M7 | **AS3408 (C177) on the rented RTX 5080, done** (the user's run, the first of four chained jobs: AS3408, AS2664, AS1464's C180, AS2232; `results/` copied to `runs/as3408/results`, SOURCE.txt). `polyselect run`, all three stages: polylocal's C173–C186 tier (multiples of 27720 to 1.2M, q to each coefficient's bound) with the user's C170 parameters `job:30,31,14,25000000`, lattice 14,8192, qband 25M–105M. 1,334,823 unique polynomials. Winner murphy s0050, score 1.117652e8, MurphyE 1.844738e-08, tracker E 1.5602e-13 at skew 5.89e7: 0.894 of the records' line at log10 N 176.98 (1.746e-13; records scatter about x1.05), the lowest of these jobs against it, but 0.974 of the mean of the tracker's 220 stored degree-5 polynomials (215 after leaving out this week's own submissions; −0.34 sd, 38th percentile; `measurements/20261115_as3366/tracker_all.py`, where this week's seven jobs average 0.986). Its hit's q is 6.7e8–1.5e9, within its coefficient's bound. Model ranking only |
| 2026-11-28 | after M7 | **AS2664 (C178) on the rented RTX 5080, done** (the user's run, the second of the four chained jobs; `results/` copied to `runs/as2664_box/results`, SOURCE.txt, since `runs/as2664` is the local 5070 run of 2026-11-27, `measurements/20261126_lambda_replays/`, whose polynomial was never submitted, so the composite was searched again by accident). The box used polylocal's C173–C186 tier with the C170 parameters `job:30,31,14,25000000` (the local run `job:31,32,14.5,35000000`, lattice 15,8192, with another build): both took 1,479,539 unique polynomials and exported the same polynomial (n, Y, c identical; seed s0198, depth here and murphy there; only the exported skew differs). Tracker E 1.5796e-13 at skew 6.11e7: 1.067 of the mean of the tracker's stored polynomials (+0.86 sd, 81st percentile; `tracker_all.py`). Model ranking only |
| 2026-11-29 | after M7 | **AS1464's C180 on the rented RTX 5080, done** (the user's run, the third of the four chained jobs; `results/` copied to `runs/as1464_c180/results`, SOURCE.txt). `polyselect run`, all three stages: polylocal's C173–C186 tier (multiples of 27720 to 1.2M, q to each coefficient's bound), `job:31,32,15,45000000`, lattice 15,16384, qband 45M–200M (from CADO's c180/c185). 1,205,921 unique polynomials. Winner murphy s0027, score 8.107846e8, MurphyE 1.800858e-08, tracker E 1.1689e-13 at skew 1.03e8: 1.034 of the mean of the tracker's stored polynomials (+0.45 sd, 67th percentile; `tracker_all.py`), 0.959 of the records' line. AS2232 follows on the box. Model ranking only |
| 2026-11-29 | after M7 | **AS2232 (C183) on the rented RTX 5080, done**, the last of the four chained jobs (`results/` copied to `runs/as2232/results`, SOURCE.txt). `polyselect run`, all three stages: polylocal's C173–C186 tier, `job:31,32,15,45000000`, lattice 15,16384, qband 45M–200M. 1,253,223 unique polynomials. Winner breadth s0010, c5 277200, score 5.934935e8, MurphyE 1.307087e-08, tracker E 7.0160e-14 at skew 7.22e7: 0.976 of the mean of the tracker's stored polynomials (−0.31 sd, 38th percentile), 0.918 of the records' line. This week's ten jobs average 0.998 of that mean (`measurements/20261115_as3366/tracker_all.txt`). Model ranking only |
| 2026-11-29 | after M7 | **AS1134 (C193) on the local RTX 5070, done** (`runs/as1134`, script `runs/as1134.sh` with the linear-algebra watchdog; no interruptions). `polyselect run`, all three stages, 22:52 on 11-28 to 19:32: polylocal's C187–C200 coefficients, the first four (138600–554400) each to q 2^33 (the user: four coefficients, 2^33), with the 15e parameters `job:32,33,15,50000000`, lattice 15,16384, qband 50M–240M. Stage 1 71,545 s (19.9 h; 1.04 billion roots at 13,400–15,400 roots/s, as projected from the AS2664 run's pace), 1,639,012 polynomials (1.49–1.65e-3 per root), every collision valid; e0 1,168 s; ropt 1,676 s; 20.7 h in all. 1,570,855 unique. Winner breadth s0011, c5 5544000, score 6.735312e8, MurphyE 1.349925e-08, tracker E 1.6625e-14 at skew 7.97e7: 0.985 of the mean of the tracker's stored polynomials (−0.19 sd, 43rd percentile), 0.976 of the records' line. Its hit's q is 3,932,608,357 (0.92 x 2^32, below 2^32). Trimmed to 171 MB (DELETED.txt). Model ranking only |
| 2026-11-29 | after M7 | **AS3270's C189 on the rented RTX 5080, done**, the box's last job (`results/` copied to `runs/as3270_c189/results`, SOURCE.txt). `polyselect run`, all three stages, the 15e parameters `job:32,33,15,50000000`, lattice 15,16384, qband 50M–240M. Stage 1 capped to fit the rental's last 10 hours: five coefficients (138600–693000, the user added the fifth to the four suggested) to 2^32, about 917M roots; 1,526,848 unique polynomials. Winner murphy s0001, c5 −277200, score 9.782047e8, MurphyE 1.988547e-08, tracker E 3.1795e-14 at skew 7.44e7: 1.009 of the mean of the tracker's stored polynomials (+0.12 sd, 53rd percentile; `tracker_all.py`, where all twelve jobs since 11-25 average 0.998), 0.974 of the records' line. Model ranking only |
| 2026-11-29 | after M7 | **AS3373380 (C151) on the local RTX 5070, done** (`runs/as3373380`, queue script `runs/as3373380_as9336.sh` with the linear-algebra watchdog; build f68f24b0, the working tree with the progress-line fixes). `polyselect run`, all three stages, 20:34–21:10: polylocal's under-C159 tier (multiples of 420 to 400,000, q to each coefficient's bound), the C148's parameters `job:29,30,14,10000000`, lattice 14,8192, qband 10M–30M. Stage 1 812 s, 15 coefficients (420–7140), 413,224 polynomials; e0 203 s; ropt 1,133 s; 36 min in all. 372,872 unique. Winner breadth s0001, c5 1260, score 1.907341e8, MurphyE 1.221947e-07, tracker E 6.3705e-12 at skew 1.13e7: 0.895 of the mean of the tracker's stored polynomials (−1.46 sd, 8th percentile; −1.31 within ±10 digits), 0.901 of the records' line, the lowest of these jobs. Trimmed to 55 MB (hits kept as hits.ms.xz). AS9336's C167 follows. Model ranking only |
| 2026-11-29 | after M7 | **AS9336 (C167) on the local RTX 5070, done**, the second job of `runs/as3373380_as9336.sh` (build f68f24b0). `polyselect run`, all three stages, 21:12–23:30: polylocal's C159–C172 tier (multiples of 2520 to 800,000, q to each coefficient's bound), the user's C166 parameters `job:30,31,14,25000000`, lattice 14,8192, qband 25M–85M. Stage 1 6,230 s, 20 coefficients (2520–55440), 819,980 polynomials; e0 431 s; ropt 1,592 s; 2.3 h in all. 757,532 unique. Winner murphy s0011, c5 40320, score 2.265639e8, MurphyE 5.12974e-08, tracker E 7.5308e-13 at skew 1.21e7: 1.070 of the mean of the tracker's stored polynomials (+0.89 sd, 82nd percentile), 0.987 of the records' line; the fourteen jobs since 11-25 average 0.995 of the mean. Trimmed to 89 MB (hits kept as hits.ms.xz). AS1632's C182 follows (`runs/as1632.sh`, started 23:33). Model ranking only |
| 2026-11-30 | after M7 | **AS1632 (C182) on the local RTX 5070, done** (`runs/as1632`, `runs/as1632.sh`, queued after AS9336; build f68f24b0; no linear-algebra stops, the user's msieve matrix build beside it from about 06:00). `polyselect run`, all three stages, 23:33–06:54: polylocal's C173–C186 tier (multiples of 27720 to 1.2M, q to each coefficient's bound), `job:31,32,15,45000000`, lattice 15,16384, qband 45M–200M. Stage 1 23,871 s (6.6 h; 6.9 h projected), 6 coefficients (27720–166320), 1,205,201 polynomials; e0 750 s; ropt 1,844 s; 7.4 h in all. 1,146,126 unique. Winner breadth s0040, c5 221760 (a 27720, 55440 or 110880 hit times 8, 4 or 2), score 6.596476e8, MurphyE 1.465175e-08, tracker E 8.4369e-14 at skew 5.38e7: 0.957 of the mean of the tracker's stored polynomials (−0.58 sd, 28th percentile; −1.44 within ±10 digits), 0.892 of the records' line; the fifteen jobs since 11-25 average 0.992 of the mean. Trimmed to 127 MB (hits kept as hits.ms.xz). Model ranking only |
| 2026-11-30 | after M7 | **AS2484 (C185) on the local RTX 5070, done** (`runs/as2484`, `runs/as2484.sh`, started 07:54 after five quiet minutes; no linear-algebra stops). It ran build 0adb415e, the 07:49 rebuild of the root tree with the first (P1) stage 1 checkpoint journal: 2,294 checkpoints written (each a line in `runs/as2484.out`), none used, and `in-progress.log` discarded at the end. `polyselect run`, all three stages, 07:54–18:37: polylocal's C173–C186 tier (multiples of 27720 to 1.2M, q to each coefficient's bound), `job:31,32,15,45000000`, lattice 15,16384, qband 45M–200M. Stage 1 36,028 s (10.0 h; 10.8 h projected), 5 coefficients (27720–138600), 1,281,709 polynomials; e0 849 s; ropt 1,711 s; 10.7 h in all. 1,216,952 unique. Winner breadth s0001, c5 55440, score 5.066947e8, MurphyE 1.113322e-08, tracker E 5.4400e-14 at skew 7.57e7: 1.031 of the mean of the tracker's stored polynomials (+0.40 sd, 64th percentile), 0.980 of the records' line; the sixteen jobs since 11-25 average 0.995 of the mean. Trimmed to 135 MB (hits kept as hits.ms.xz). Model ranking only |
| 2026-12-01 | after M7 | **AS3432 (C194) on a rented RTX 4080 SUPER, done** (the user's run; sm_89, `make CUDA=89`, build ff92f58a from commit 42b5c9a; `results/` copied to `runs/as3432/results`, SOURCE.txt). `polyselect run`, all three stages, from 00:38 UTC: the first four multiples of 138600 each to q 2^33 (`--max-coeff 554400`, about 1.21 billion roots), the 15e parameters `job:32,33,15,50000000`, lattice 15,16384, qband 50M–240M. 1,792,574 unique polynomials. Winner murphy s0001, c5 4989600, score 6.111924e8, MurphyE 1.232789e-08, tracker E 1.4366e-14 at skew 5.10e7: 0.988 of the mean of the tracker's stored polynomials (−0.16 sd, 43rd percentile), 0.986 of the records' line; the seventeen jobs since 11-25 average 0.994. Stage 1 21.8 h (4 coefficients, 1,866,362 polynomials, 1.50–1.59e-3 per root), run 22.8 h: K 1.22–1.26e11, 1.12x the RTX 5070 at the same widths (`measurements/20261201_stage1_rate/`). Model ranking only |
| 2026-12-02 | after M7 | **AS1734 (C172) on a second rented RTX 5080, done** (the user's run, a test of the card; build 6c9543ce; `results/` copied to `runs/as1734/results`, SOURCE.txt). `polyselect run`, all three stages: polylocal's C159–C172 tier (multiples of 2520 to 800,000, q to each coefficient's bound), the C170 parameters `job:30,31,14,25000000`, lattice 14,8192, qband 25M–105M. 754,843 unique polynomials. Winner murphy s0008, c5 15120, score 1.968958e8, MurphyE 3.322889e-08, tracker E 3.8284e-13 at skew 4.07e7: 1.080 of the mean of the tracker's stored polynomials (+1.02 sd, 86th percentile), 0.992 of the records' line; the eighteen jobs since 11-25 average 0.999. Stage 1 ran at about 47,000 roots/s over its first four coefficients (K about 1.55e11 at 3.0–3.5M widths), a healthy 5080. Model ranking only |
| 2026-12-02 | after M7 | **AS2982 (C196) on a rented RTX 5070 Ti, done** (the user's run, a test of the card; build 6c9543ce; `results/` copied to `runs/as2982/results`, SOURCE.txt). `polyselect run`, all three stages: the first four multiples of 138600 each to q 2^33 (`--max-coeff 554400`, about 1.14 billion roots), ranked with the C188 row (`job:32,33,15,50000000`, lattice 15,16384, qband 50M–240M; the user's cuda-sieve setting for this size, 15.5 from 80M, came later). 1,671,698 unique polynomials. Winner breadth s0002, c5 415800, score 5.258458e8, MurphyE 1.048622e-08, tracker E 1.0946e-14 at skew 1.42e8: 0.990 of the mean of the tracker's stored polynomials (−0.14 sd, 44th percentile), 0.999 of the records' line; the nineteen jobs since 11-25 average 0.998. Stage 1 19.3 h (4 coefficients, 1,742,363 polynomials), run 19.9 h: K 1.39–1.45e11, 1.29x the RTX 5070 at the same widths (`measurements/20261201_stage1_rate/`). Model ranking only |
| 2026-12-02 | after M7 | **best.poly and finalists.poly written as msieve reads them** (the user: msieve wants the skew right after n, and older versions dislike a negative leading coefficient). `export_poly_text` in `src/driver/pipeline_cmd.cpp`: when the leading coefficient is negative, f becomes −f (same roots, so m stays the common root and g is unchanged; Res(−f, g) = −Res(f, g); the absolute values of f, the skew, alpha and MurphyE unchanged), and the skew line moves to follow n. Seeds, pools, scores and summary.json keep the polynomial as found and the reference driver's order. `polyselect annotate` accepts either form. `tests/gate_driver.sh` compares best.poly and finalists.poly with the reference in one canonical form (skew last, leading coefficient positive) on both sides; checked on the C188 and C194 references (103 C188 finalists have a negative c5). Built in a separate tree (AS276 was running from build/): `crash_driver.sh` 74 trials, 0 failed; its 24 exported finalists, all negative c5 as found, came out with n then skew, c5 > 0, f = −f and g unchanged; f(m) ≡ 0 mod N on both best.poly. Runs exported before keep the old form. Not yet in build/ (after AS276) |
| 2026-12-02 | after M7 | **AS3373380's C116 and AS276's C177 on the local RTX 5070 with the one-number command** (`runs/as3373380_as276.sh`, build 0e6a6358; run directories `runs/c116-c6031bfb4652b0a7` and `runs/c177-6b166ea6147c6257`, best.poly also in `runs/as3373380_c116.poly` and `runs/as276.poly`). C116 (index 2775, a test): the ≤C144 tier, 30,677 polynomials from 2 coefficients, 2 min in all; its finalists rescored under 13e 29/30, 12e 27/28 and Gimarel's 12e 29/29 rank the same five best (`rescore/`). C177 (index 2164): the C173–C186 tier and the C170 row, 9 coefficients, 1,439,717 polynomials, stage 1 4.9 h, 5.6 h in all, 1,352,399 unique. Winner murphy s0002, score 1.20844e8, MurphyE 2.025992e-08, tracker E 1.7904e-13 at skew 2.27e7: 0.982 of the mean of the tracker's stored polynomials (−0.24 sd, 42nd percentile), 0.897 of the records' line; the twenty jobs since 11-25 average 0.998. Its c5 was −277200: re-exported with build 350d8052 (export step only) into the new form, c5 +277200 and skew after n, f(m) ≡ 0 mod N checked (`NOTE.txt`). Model ranking only |
| 2026-12-02 | after M7 | **Disk cleanup** (the user). `runs/` 17 GB → 6.8 GB, `df` 51% used. Trimmed as the week's other runs (`DELETED.txt` in each: effort-0 log, stage 1 resume record and breadth pools deleted, hits kept as `stage1/hits.ms.xz`, checked against `summary.json`): AS276's and the C116's one-number runs, and the other session's `as2664`, `as1464_control` and `as3270_control`. Compressed (`COMPRESSED.txt`, sha256 checked): `import/hits.poly` of `c214` (now the C214 corpus's only copy), `c214_band`, `as3366_c208_union`, `as3366_c208_last2`, and the one file `as3366_c208` and `as3366_c208_wide` share by hard link (re-linked as `.xz`). `as3366_c208_q2`'s stage 1 resume record deleted and its hits compressed; `as3366_q2_u*`'s `import/e0.txt` deleted (import rebuilds it). The sopt-roots reproduction command now reads the `.xz`; the lambda write-up notes its trimmed runs. Left: `runs/c214_lambda_sieve` (1.2 GB, test-sieve data its write-up retains), and in `build/` other sessions' trees (`progress-*`, `c214-root-recovery`) |
| 2026-12-02 | after M7 | **AS4788 (C217, index 12632) planned on two GPUs while the user is away (12-04 to 12-08).** Both runs are `polyselect run`, all three stages, each coefficient to q 2^33, ranked with the defaults' C210–C220 row (the user's C210 settings, `job:33,34,16.5,95000000`, lattice 17,32768, qband 95M–555M). The rented RTX 5080 (second box), after AS19560: the 360360 series 360360–1801800 into `runs/as4788`, about 1.30 billion roots and 1.43M polynomials at 1.1e-3, about 116 h. The local RTX 5070 (`runs/as4788_local.sh`, written but unqueued on 12-02: the user needs the GPU until leaving, and starts it then): an experiment off that series, 332640 = 2^5·3^3·5·7·11 and 277200, 554400 (no 13, more 2s, 3s and 5s), about 632M roots, about 90 h; 6126120 = 360360·17 (a new prime) runs first and separately, stage 1 only (`runs/as4788_x17.sh`, started 12-02 evening, about 17 h). On return: pool both hit sets for stages 2/3 here, and compare the three winners and each coefficient's share of the best e0 hits (as `measurements/20261117_c214/by_ad.py`) |
| 2026-12-02 | after M7 | **AS19560 (C198) on the second rented RTX 5080, done** (the user's run; build 6c9543ce; `results/` copied to `runs/as19560/results`, SOURCE.txt). `polyselect run`, all three stages: the first five multiples of 138600 each to q 2^33 (`--max-coeff 693000`), ranked with the user's cuda-sieve setting for a C198 (`job:32,33,15.5,80000000`, lattice 16,16384, qband 80M–450M). 1,859,217 unique polynomials. Winner depth s0001, score 1.173895e9, MurphyE 5.798793e-09, tracker E 8.8745e-15 at skew 1.65e8: 0.961 of the mean of the tracker's stored polynomials (−0.52 sd, 31st percentile; −0.11 within ±10 digits), 0.981 of the records' line; the twenty-one jobs since 11-25 average 0.996. Its c5 was −1663200, and the box's build predates the msieve form, so best.poly and finalists.poly were rewritten here with the new `tools/msieve_form.py` (the export's rules; c5 +1663200, f(m) ≡ 0 mod N, the gate's canonical form unchanged; originals in `as_exported/`). Model ranking only |
| 2026-12-03 | after M7 | **AS4788 ×17 test, stage 1 done** (`runs/as4788_x17`, local RTX 5070, build 350d8052, 12-02 21:34 to 12-03 13:52). 6126120 = 360360·17 to q 2^33: 134,007,541 roots in 58,683 s (16.3 h), 140,801 polynomials (1.05e-3 per root), every collision valid; K 1.09e11 at a 47.6M p range, the 5070's widest yet (`measurements/20261201_stage1_rate/`). Its hits wait in `stage1/hits.ms` for the AS4788 pool; polys per root alone says nothing about their quality, which the pooled e0 shares will |
| 2026-12-04 | after M7 | **AS4788 local run started** (`runs/as4788_local.sh`, the user, 12-04 00:09 EST; local RTX 5070, build 350d8052). `polyselect run`, all three stages, on 332640, 277200 and 554400 to q 2^33, with the 5080 run's settings (`job:33,34,16.5,95000000`, lattice 17,32768, qband 95M–555M). Projected with the root counter: 139.8M, 249.6M and 241.9M roots (p ranges 53.5M, 53.9M, 52.4M), about 19, 34 and 32 h at the ×17 run's K 1.09e11, so stage 1 ends about 2 pm EST Monday 12-07 (about 5 h later at K 1.03e11), and best.poly about an hour after; the first p range logged matches the projection exactly, and the first ETA for 332640 was 17.9 h |
| 2026-12-07 | after M7 | **AS4788 (C217) results, both runs.** Rented RTX 5080, the 360360 series 360360–1801800 to q 2^33 (`runs/as4788`, results only; build 6c9543ce, rewritten with `tools/msieve_form.py`, SOURCE.txt): 1,389,157 unique polynomials; winner breadth s0018, window 1.353945e9, MurphyE 1.407885e-09, tracker E 4.4665e-16 at skew 5.69e8 (c5 18·360360 after sopt). Local RTX 5070, 332640, 277200 and 554400 to q 2^33 (`runs/as4788_local`, build 350d8052, 12-04 00:09 to 12-07 20:25, 92.3 h): 702,188 hits (1.02e-3, 1.14e-3, 1.14e-3 per root), 672,522 unique; winner breadth s0094 from 554400, window 1.226962e9, MurphyE 1.273678e-09, tracker E 3.7555e-16 (c5 48·554400). Stage 1 ran 6 h past the projection: 277200 and 554400 at K about 1.0e11, 8% under 332640's 1.09e11. The 5080's winner is 1.19x in tracker E and 1.10x in MurphyE, from twice the roots, so this says nothing yet per coefficient: that waits for the pool (the box's hits.ms, this run's and the ×17 run's). Tracker: 0.81 (5080) and 0.68 (local) of the all-sizes line, which at C217 is extrapolated to the edge of the data (stored polynomials stop at C216, few above C204) |
| 2026-12-07 | after M7 | **AS564 (C205) on the user's laptop RTX 5070 Ti, done** (the user's run, `polyselect N` with the defaults; build 3ef87458; `results/` copied to `runs/as564_c205/results`, SOURCE.txt; rewritten with `tools/msieve_form.py`, c5 −1081080 to +1081080, originals in `as_exported/`). 2,097,753 unique polynomials; winner breadth s0001, window 2.598239e9, MurphyE 6.382282e-09, tracker E 3.2603e-15 at skew 2.87e8: 0.987 of the mean of the tracker's stored polynomials (−0.17 sd, 43rd percentile; +1.10 within ±10 digits). AS564 and AS4788 (0.807, past the tracker's data) added to `measurements/20261115_as3366/tracker_all.py`: the twenty-three jobs since 11-25 average 0.986, 0.995 without AS4788. The laptop's stage 1 rate waits for its logs/stage1.log. Model ranking only |
| 2026-12-07 | after M7 | **AS966 (C205, index 1158) planned on the rented RTX 5080** (the second box, after AS4788). N from the tracker's public gnfs-candidates list into `runs/as966_n.txt`. Settings are the defaults' C201–C210 tiers (as `--show-settings` prints them), with the hit target turned into a coefficient cap: multiples of 360360 to q 2^33 through 2162160 (six coefficients, 1.55 billion special-q roots by the root counter, about 1.9–2.0M polynomials at the C204's 1.27–1.31e-3 per root; the 2M target would sit right on the sixth, so a seventh would add about 9 h), ranked `job:33,34,16,80000000`, lattice 16,32768, qband 80M–500M (the user's C207 settings). About 41–44 h of stage 1 at K 1.65–1.75e11 (17M p ranges), so best.poly about Wednesday evening if started 12-07 night. The box pulls c4d3082 first, so its best.poly comes in the msieve form |
| 2026-12-07 | after M7 | **AS4788: the 5080's stage 1 hits and log copied here** (`runs/as4788/stage1/hits.ms`, 1,450,495 polynomials, every coefficient's count matching its log line; `runs/as4788/logs/stage1.log`). Stage 1 rates in `measurements/20261201_stage1_rate/` (`krate.py` now takes the digits from best.poly when a box run comes back without `stage1/`): the second 5080 at K 1.50–1.59e11 (median 1.56) on 50–53M p ranges, 119.2 h for the five coefficients, 1.06–1.16e-3 polys per root; the local 5070 1.08e11 on 332640, then 0.995–1.01e11 on 277200 and 554400 (about 1.5× between the cards at these widths). The pooled stages 2/3 (the 5080's, the local run's and the ×17 run's hits, 2,293,484 polynomials before dedupe) wait for the GPU: the user's CUDA linear algebra holds it |
| 2026-12-07 | after M7 | **AS564 laptop timings recovered** from the user's terminal (the run directory sat under the laptop's `build/` and was lost on the rebuild): RTX 5070 Ti Laptop GPU, six coefficients 360360–2162160 to q 2^33, 1.69 billion roots (the root counter), 2,160,405 polynomials (1.23–1.34e-3 per root), stage 1 84.1 h from 12-03 23:49, best.poly at 85.2 h (stages 2/3 67 min, the e0 after stage 1). K 0.87–0.92e11 (median 0.905) on 15.6–16.8M p ranges: about 0.85× the desktop 5070, 0.63× the rented 5070 Ti (`measurements/20261201_stage1_rate/`, `remote_stage1_lines.txt`) |
| 2026-12-08 | after M7 | **AS966 on the rented 5080: the box went down and the run resumed** (the user). Last checkpoint 19:42:16 UTC 12-08, during 1081080 at 64,512,000 of 321,159,591 roots (87,559 polynomials; 360360 and 720720 done); rerun of the same command at 23:50 UTC, `coeff 1081080: resumed at batch 2150400` with the same counts, no replays lost, progress continuing at 20.2%. About 4 h lost, so best.poly about 10:30–11:30 pm EST 12-09 (about 26–27 h of stage 1 left at the 10,300 roots/s it averaged before) |
| 2026-12-09 | after M7 | **AS966 (C205, index 1158) done on the rented RTX 5080** (the user; build 72d2a7cf, the msieve export form; `results/` and the console copied to `runs/as966`, SOURCE.txt). Six coefficients 360360–2162160 to q 2^33; survived a box outage (resumed 12-08 23:50 UTC from its checkpoint, ~4 h lost). 1,979,776 stage 1 polynomials, 1,917,524 unique; winner breadth s0001, window 2.547978e9, MurphyE 6.253384e-09, tracker E 3.1192e-15 at skew 3.00e8 (c5 2162160, the sixth coefficient): 1.003 of the tracker line (+0.04 sd, 49th percentile; +1.37 within ±10 digits). Stage 1 K 1.66–1.76e11 (clean coefficients 1.73–1.76) on 16.3–17.0M p ranges, confirming the C204 5080 figure (`measurements/20261201_stage1_rate/remote_stage1_lines.txt`). The twenty-four jobs since 11-25 average 0.987 (0.996 without AS4788). Model ranking only |
| 2026-12-10 | after M7 | **`--offset-alpha` quarter window: full C172 A/B, a wash at this size** (`measurements/20261209_offset_window_c172/`, local RTX 5070, build d5b0aaf, the user's real C172). Two full-pipeline runs of the same number, identical defaults, differing only in `--aprog 1 --offset-alpha 0.50` (center) vs `0.25` (quarter); both searched the same 15 coefficients (2520→42840) to the 800k hit target, 3:11 and 3:16 wall under heavy CPU contention (ecm -pp1). The stage-1 pools differ as designed (~25% exclusive each: center 190,342, quarter 189,406, shared 568,733 unique) and the e0 top-1000 feeding the funnel is 388/1000 genuinely-exclusive per arm — yet **best.poly is byte-identical** (window 1.954683e8, MurphyE 3.2955e-8, c5 65520) and 331/335 finalists are shared. The quarter-exclusive candidates have competitive e0 but none optimize to beat the shared top families; the best differing finalist is 7.5% below the winner. No test sieve (identical winner → no deliverable to choose). With the 12-08 pilots (C185 quarter won on model score, C193 center won) this says the best-family effect is instance-dependent and does not reliably favor the quarter window: **keep `--offset-alpha` opt-in**. Any real case would have to be made near C214, where the motivating negative-offset winner was |
| 2026-12-10 | after M7 | **AS4788 (C217) pooled stages 2/3, done** (`measurements/20261210_as4788_pool/`, local RTX 5070, build d5b0aaf; `runs/as4788_pool`, SOURCE.txt). The union of all three stage 1 runs (5080's 360360 x1..5, local's 277200/332640/554400, local's 6126120 = 360360x17), 2,293,484 records on one N, imported (2,199,358 unique, sopt_e0 1876.8 s, 33 min) and ropt'd with the C210-C220 settings (`job:33,34,16.5,95000000`, lattice 17,32768, qband 95M-555M, 314 breadth searches, 338 logs all 0 host fallbacks). Winner breadth s0005, window 1.383501e9, MurphyE 1.424274e-9, tracker E 4.47305790e-16 at skew 3.84e8, c5 -257297040, f(m)=0 mod N: 0.809 of the all-sizes line (z -2.81; C217 is past the data edge). It beats both standalone winners by a hair (5080's c5 6486480=18x360360 4.4665e-16, local's alt-smooth 3.7555e-16; +0.15% E, +1.2% MurphyE) and shares no Y1 with either. **The winner came from the x17 arm,** not the 360360 series: its sopt'd c5 factors both 42x6126120 and 357x720720, but the seed's Y1 30787368813498639964618699 (invariant under sopt/ropt) is only in `runs/as4788_x17/stage1/hits.ms` at a_d 6126120 (=360360x17). Per-family e0 enrichment (`by_ad.py`): the low multiples of 360360 lead the bulk (360360 top10k/hit 1.16, 720720 1.12); the x17 new prime is thin on average (top10k 0.87) but strong at the very top (top1k 1.09) and held the winner (overall e0 rank 5), which no standalone run found (x17 had no stage 2/3 of its own). The local alternate-smooth coefficients (277200/332640/554400, dropping the 13) landed 0.86-0.99 and produced no top finalist. So the 360360 series remains the bulk of the search, but a new-prime (x17) arm is worth pooling in; one polynomial at one size, so a reason to keep x17 in the pool, not to redirect. `tracker_all.py` AS4788 entry updated 4.4665e-16 -> 4.4731e-16 (the twenty-four-job averages 0.987 / 0.996-without-AS4788 unchanged at 3 sig figs). Model ranking only |
| 2026-12-11 | after M7 | **Three more one-number runs on the user's laptop** (the RTX 5070 Ti Laptop GPU of AS564, sm_120, 11.9 GiB; build eb8e57ca, the tree at c4d3082, built there with g++ 15.2 and CUDA 13.3, not this machine's gcc 13.3 and CUDA 13.5; run directories in the laptop's `build/runs/`, where a rebuild can lose them as it lost AS564's). `polyselect N` with the defaults' rows, canonical-v1, one after another 12-07 23:21 to 12-11 12:22. All stage 1 collisions valid, 0 host fallbacks in refinement and MurphyE; the C203's first coefficient replayed 2 buckets and cut hash bits once (counted, no loss). Tracker placement by `measurements/20261115_as3366/tracker_all.py` (the three added to its JOBS; `tracker_all.txt` regenerated) and the records' line by `tracker_fit.py` (local fit, own log10 N). **C167** (the C163–C172 row, `job:30,31,14,25000000`, lattice 14,8192): 21 coefficients 2520–57960 to their bounds, 813,240 polynomials (754,181 unique), stage 1 2.25 h, run 2.81 h (the defaults' reference: 5070, 2 h 18 m). Winner murphy s0001 (standard skew proposal), window 2.318036e8, MurphyE 5.232612e-08, tracker E 7.7164e-13 at skew 1.23e7: 1.038 of the mean of the tracker's stored polynomials (+0.49 sd, 68th percentile; −0.07 within ±10 digits), 0.958 of the records' line. **C181** (`job:31,32,15,45000000`, lattice 15,16384): 7 coefficients 27720–194040 to their bounds, 1,289,181 polynomials (1,225,122 unique), stage 1 9.03 h, run 9.87 h (reference: 5070, C182 7 h 21 m). Winner breadth s0003, window 7.083678e8, MurphyE 1.572787e-08, tracker E 9.4644e-14 at skew 6.50e7: 0.972 of the mean (−0.38 sd, 37th percentile; −1.16 locally), 0.904 of the records' line. **AS18528 (C203)** (`job:33,34,15.5,140000000`, lattice 16,16384): 8 coefficients 360360–2882880 to q 2^33, 2,290,396 polynomials (2,228,422 unique), stage 1 70.6 h, run 71.8 h (reference: 5080, C204 stage 1 about 42 h). Winner murphy s0001, window 2.699019e9, MurphyE 7.523424e-09, tracker E 3.9558e-15 at skew 3.73e8: 0.890 of the mean (−1.54 sd, 7th percentile; −0.50 locally, only 33 stored polynomials within ±10 digits), 0.953 of the records' line. The twenty-six jobs since 11-25 average 0.984 (geometric mean), 0.992 without AS4788. Stage 1 K on the laptop GPU: medians 0.72e11, 0.85e11 and 0.90e11, about 0.75x the desktop 5070 at the narrow widths of the C167 and C181 and 0.83x at AS18528's 13M (AS564's 0.85x at 16M agrees), from a 115 W part against the 5070's 250 W, so about 1.6–1.85x the work per watt at those limits (`measurements/20261201_stage1_rate/`). Model ranking only |
| 2026-12-12 | after M7 | **A stage 1 benchmark for GPU boxes, `tools/bench_box.sh`** (`measurements/20261212_bench_box/`; the user asked for a quick test of new rented instances). Three fixed `polyselect stage1` windows from logged jobs at three p range widths: AS1734's C172 a_d 2520 (3.5M), AS1134's C193 138600 (8.5M) and AS4788's C217 360360 (53.4M), the last two straddling 2^32. For each it reports the coefficient's wall time, roots/s, K, the ratio to the RTX 5070's time, the GPU's median clock, power, temperature and utilization, and whether the hit set (sha256, count) equals the 5070's. It stops on a build whose architecture can't run on the card and gates every run with `gpu_free.sh`. 5070 reference (three runs, within 0.1 s): 80.8, 87.8 and 85.1 s (K 1.08, 1.21 and 1.14e11, about 5% above whole coefficients because the windows leave out small special-q); 5,217, 1,869 and 197 polynomials, the same hit sets in every run. 4.3 min a run. Not yet run on a rented box. **Superseded 2026-12-22**: the reference seconds are per selection pass, and the cooperative Bloom filter became the default that day, so the same card now runs the three windows in 62.9 / 62.0 / 75.6 s. The polynomial counts and hit hashes are unchanged, so the only symptom was an identical 5070 scoring 1.28x / 1.42x / 1.13x against itself; the table now carries the new seconds, and a box benchmarked before that date is not comparable with one after it |
| 2026-12-12 | after M7 | **`tools/bench_box.sh` on its first rented box: an RTX 4070 capped at 150 W** (the user; vast.ai instance 65376233, i5-14400F, built there with `make CUDA=89`; output in `measurements/20261212_bench_box/boxes.txt`). 0.64x, 0.65x and 0.68x the 5070 on c172, c193 and c217 (K 6.9, 7.8 and 7.8e10), so slower on stage 1 than the user's laptop 5070 Ti. The host had set the limit to 150 W against a stock 4070's 200 W (max 210): the card drew 149 W throughout at 2580–2670 MHz of 3105, utilization 100%, so the cap, not the CPU, set its speed. All three hit sets equal the 5070's: the first check across architectures (sm_89 against sm_120). The script now prints the card's default power limit and flags a limit under 97% of it, and is executable (`tools/bench_box.sh`) |
| 2026-12-12 | after M7 | **`tools/bench_box.sh` on the second 5080 box: windows match its whole jobs** (the user; vast.ai instance 63576413, which ran AS1734, AS19560, AS4788 and AS966; Ryzen 7 5700X; between two coefficients of a C198 job; `measurements/20261212_bench_box/boxes.txt`). 1.38x, 1.42x and 1.42x the 5070 (K 1.49, 1.72 and 1.61e11), hit sets ok. Power capped at 250 W against a stock 5080's 360 W (249–250 W drawn, 84–87% of the maximum clock, utilization 100%). On the same N and a_d its windows match its whole coefficients within 1% (c172 42,573 roots/s against AS1734's 2520 at 43,004; c217 K 1.61 against AS4788's 360360 at 1.59e11), so the box is unchanged since those jobs and a window's K projects a box's jobs. The 5070's windows read about 6% above its whole coefficients (c193 1.21 against AS1134's 138600 at 1.14e11), so the earlier "windows skip the costly small special-q" reading was wrong; the likelier cause is CPU contention in the 5070's whole jobs (nice 19 beside sievers), untested (a whole AS1734 2520 on the 5070 with a quiet CPU, about 13 min, would settle it). If so, the GPU ratios in `measurements/20261201_stage1_rate/` are about 5% high |
| 2026-12-12 | after M7 | **`tools/bench_box.sh` on an RTX 4070 SUPER capped at 200 W** (the user; vast.ai instance 64776431, Xeon E5-2673 v4 with 80 threads at a load of about 49 from other tenants, PCIe gen 3; `measurements/20261212_bench_box/boxes.txt`). 0.76x, 0.77x and 0.74x the 5070 (K 8.2, 9.4 and 8.4e10), about 1.15x the 4070 capped at 150 W; hit sets ok (a second sm_89 box, another driver). The cap (200 W of a stock 220) bound on c193 and c217 (198–199 W) but not quite on c172 (185 W), at 80 C. GPU utilization stayed 99–100% despite the loaded CPU |
| 2026-12-12 | after M7 | **The 5070's whole coefficients against its windows: CPU niceness, not the windows** (`measurements/20261212_bench_box/`, "The 5070 against itself"; local RTX 5070, nice 0). AS1734's whole 2520 coefficient (q to its bound, the same 23,652,377 roots as the second 5080 box's run) ran at 30,378 roots/s, K 1.06e11, within 0.7% of the c172 window run just before (30,581), as the 5080 box's windows matched its whole coefficients within 1%: leaving out the small special-q doesn't speed a window. The user's `opn_benchmark.py` workers lifted the load to 15–17 during the run; under that load a c172 window ran 7.0% slow at nice 19 and 4.6% slow at nice 0 (GPU utilization 94% and 96%, against 97% on a light load), one run each. So the 6% by which the 5070's whole jobs (nice 19 beside sievers) trail its windows is the niceness under load, and the GPU ratios in `measurements/20261201_stage1_rate/` are about 5% high against the 5070 on a free CPU; its K values there stay right for local jobs run the same way |
| 2026-12-12 | after M7 | **`tools/bench_box.sh` on an RTX 5070 Ti with a host-limited clock** (the user; vast.ai instance 65524553, i5-9400F; dropped; `measurements/20261212_bench_box/boxes.txt`). 1.10x, 1.14x and 1.05x the 5070 (K 1.18, 1.37 and 1.19e11), hit sets ok. The SM clock held at 2595 MHz of 3090 on all three workloads at 62–63 C and 184–199 W, under its 250 W limit (of a stock 300): a host clock limit, not power, heat or CPU. Per SM and MHz it matched the second 5080 box within 3% at c172 and c193 (8% lower at c217); a stock-clocked 5070 Ti would be about 1.15–1.25x |
| 2026-12-12 | after M7 | **`tools/bench_box.sh` on an RTX 4070 Ti SUPER capped at 210 W** (the user; vast.ai instance 65530861, Ryzen 7 5700X; `measurements/20261212_bench_box/boxes.txt`). 0.88x, 0.90x and 0.94x the 5070 (K 9.5e10, 1.09 and 1.07e11), hit sets ok (a third sm_89 box). Power-bound at 209 W of its 210 (a stock 285), 51–57 C, 2670–2730 MHz of 3105. Five rented boxes so far, every one power-capped or clock-limited by its host. Per SM and MHz the Ada cards deliver about 0.67–0.79 of the 5070's and the GB203 Blackwell cards 0.81–0.90 |
| 2026-12-12 | after M7 | **`tools/bench_box.sh` on an RTX 3070 with its clock locked at 1200 MHz** (the user; vast.ai instance 65534651, EPYC 7352; c172 only, then dropped; `measurements/20261212_bench_box/boxes.txt`). 0.40x the 5070 (K 4.3e10), hit set ok (sm_86). The power limit was the stock 220 W, but the card drew 86 W at 1200 of 2100 MHz, 42 C. Per SM and MHz about 1.0 of the 5070's, the highest of six boxes: a slow core against full-speed memory |
| 2026-12-12 | after M7 | **Stage 1's kernels under ncu: why bigger cards fall short of their SM count** (`measurements/20261212_stage1_ncu/`; RTX 5070 at its own clocks, slices of bench_box's c172 and c217). Device time: `scatter_roots_kernel` 33–43% (L2 at 71–72% of peak, SMs issuing on 10% of cycles), the transform 31–44% (compute-bound only on the wide c217 range: SM 78%, the FMA pipe 67–69%), `filter_per_bucket_kernel` 22–25% (DRAM 42–48% at 25% occupancy); sort, reduce and emit under 1%. Scaling the scatter by memory bus, the filter by bandwidth and the transform by SMs × clock predicts the second 5080 box at 1.44–1.47x (measured 1.38–1.42; SMs alone 1.62–1.64), but the clock-locked 5070 Ti box at 1.32x (measured 1.05–1.14): its memory side ran no faster than the 5070's, so its host likely lowered the memory clock too. On wide ranges more than half the transform's simple integer operations ran on the FMA pipe's alulite subpipe, Blackwell's unified INT32 path, a likely part of Ada's lower rate per SM and MHz. `tools/bench_box.sh` now samples the memory clock (header: its maximum; rows: its median) |
| 2026-12-13 | after M7 | **A second clock-locked RTX 5070 Ti settles the scaling model: the L2, not the hosts' memory clocks** (the user; vast.ai instance 65539592, SM locked at 1342 MHz, memory at full speed; `measurements/20261212_bench_box/boxes.txt`). 0.63x, 0.62x and 0.60x the 5070, hit sets ok; the new power-cap note and memory-clock column worked on a rented box. Against the first 5070 Ti (2595 MHz) 1.75–1.84x apart for a 1.93x clock ratio: the L2-bound scatter follows the core clock. Revised model (`measurements/20261212_stage1_ncu/`): scatter by L2 size × core clock, filter by DRAM bandwidth, transform by SMs × core clock. With the 5070 Ti's 48 MB of L2 (the 5070's; the 5080 has 64) it predicts the 5080 box at 1.40/1.43x (measured 1.38/1.42), the first 5070 Ti at 1.09/1.13x (1.10/1.05) and this one at 0.63/0.65x (0.63/0.60). So the 5070 Ti trails its SM count for its L2; the earlier guess that the first box's host lowered its memory clock was wrong and is corrected. A stock 5070 Ti would be about 1.15–1.2x |
| 2026-12-13 | after M7 | **`tools/bench_box.sh` on a third RTX 5080, with a stuck utilization reading** (the user; vast.ai instance 65541090, Threadripper PRO 5975WX; `measurements/20261212_bench_box/boxes.txt`). The idle card read 100% utilization (dmon: sm 100%, mem 0%, 2 MB in use, 77 W), so gpu_free.sh refused; with `FORCE_GPU=1` it ran 1.36x, 1.38x and 1.32x the 5070 (K 1.46, 1.67 and 1.49e11), hit sets ok, at its 250 W cap (of 360), memory 14801 MHz. Within 1–3% of the second 5080 box at c172 and c193, 7% under at c217. `polyselect` doesn't read utilization, so jobs run normally there |
| 2026-12-13 | after M7 | **AS933436's C198 from the second 5080 box, `polyselect N`: 5th percentile** (the user, a search for someone on the forum; the sequence isn't on the tracker; `runs/c198-d67871d4b355dbc5/` holds results/ only). 1,729,956 polynomials into the e0; winner murphy s0023, window 1.115071e9, MurphyE 5.495595e-09, tracker E 8.14005105e-15. Among the tracker's stored polynomials 0.882 of the mean line, z −1.67, 5% (local z −1.48); the 28 jobs now average 0.981 (0.988 without AS4788). AS19560's C198 is the same size (log10 N 197.011 both) and ran the same scoring settings on 1.86M polynomials, at 0.961; this run's top four Murphy families all sit below AS19560's top four (5.50–5.31 against 5.80–5.52e-9, the runs' own MurphyE), so the number gave weaker polynomials rather than the search missing one. Model ranking only |
| 2026-12-19 | after M7 | **Stage 1's pp64 record step rewritten, and the narrow-q short transform enabled** (`measurements/20261219_stage1_record_step/`; host only, the GPU held by a linear algebra run). `montmul64` distributes over the record step's subtraction, so the root is scaled instead of reduced: the `% p^2` a record is gone (nvcc's inline fast path for `%` needs both operands under 2^32, so every pp64 batch was taking a 54-instruction subroutine call), one scaled root is shared by all of p's roots, and the scaled start hoists out of the record loop. The wide high word needs no scaled 2^64 of its own: `root_hi <= 3` below q = 2^33, so one to three additions of the live inverse, and `s1_mod_wide`'s ladder above. `use_short_q` also lost its `wide &&` gate, since the short transform's batch shape is as common below 2^32 (86-92% of the C217 narrow windows) but only `Wide = true` instances existed. A review of the diff (Gemini, relayed by the user) then found that the 64-to-80 register growth was not the record step but the multi-plane write loop sitting inside the record loop, and that the five-root group was still recomputing its starts per record; both checked out, so the transforms took two more template parameters, `kOnePlane` and `kNR` (five hoisted starts, and only with one plane: together with several planes they reach 128 registers). The hot instances now use **40-56 registers against HEAD's 56-72**, above HEAD's occupancy class rather than below it (`k_trans_pp64_r64<false>` 64 to 48, 66.7% to 83.3% of 48 warps; the narrow one-group short kernel 56 to 40, 100%); 24 pp64 instances, no spills, `stage1_gpu.cu` 18 s to compile. Verified on the host: four arms (HEAD, the general instances, `kOnePlane`, `kNR = 5`) identical on 19.6M slots over 108,000 configurations, and `hits.ms` byte for byte against HEAD on nine CPU-reference windows (pp32 and pp64, 1-3 offset planes, the quarter window, q at 2^32 and 3x2^32, `--no-q-bound`). `make test` passes with the short-transform check extended to 18 configurations. **No GPU timing yet**: `make test-gpu`, `make gate-stage1` and paired two-lane timing on C194 and C217 are queued, and must also settle whether the five-root hoist pays on a wide batch, where it costs `short<1>` and `short<2>` their 100% ceiling |
| 2026-12-19 | after M7 | **The pp64 record step and the narrow-q short transform on the GPU: equal, and the five-root hoist stays** (`measurements/20261219_stage1_record_step/`, "The GPU: equality, then time"). `make test-gpu` 3 programs 0 failed; `make gate-stage1` all six steps **0 failures** in 13 min, including the `aprog2` window that exercises `kOnePlane = false` and the five CPU-reference windows, which cross-check the specialized kernels because the host reference stays on the general ones; all ten runs of the timing A/B also matched the 5070's committed `hits.ms` sha256. Wall clock could not resolve the change (the CPU carried the user's `ecm` and PARI jobs at load 5.5-22.6 on 16 threads; 3-8% CV an arm against a few percent of effect), so **ncu kernel durations over the same launch window** decided it, with the untouched engine kernels as a clock-drift control: transform time **1.22x on c217 below 2^32** (control 1.004x), **1.13x above 2^32** (control 1.000x) and **1.04x on c172** (raw 1.09x, control 1.052x -- without the control that number would have been wrong). The larger half of the win is Item 2's, not the record step's: on the narrow c217 window HEAD ran `k_trans_pp64_r64<0>` for every batch and the new build runs the narrow short instances, while c172, whose batches carry more than three distinct q and keep the general kernel, gains only 1.04x. **The gain is capped low** because the collision engine is 55-70% of stage 1 GPU time and the transform 30-45%: Amdahl gives a whole-GPU-time ceiling of 1.09x on c217 and 1.03x on c172, and an **eight-pair counterbalanced wall A/B on a quiet machine (load 2.1-6.5) measured c217 at 1.054x, 95% CI 1.047-1.062** (mean difference 4.53 s on 87.9 s, sd 0.72, t = 17.9 on 7 df, all eight differences positive and the arms' ranges disjoint at 86.7-89.1 against 82.5-84.5), about 57% of the GPU-time ceiling, the rest being host time and lane overlap. The "3-5x" framing was always about transform time, not stage 1. **The open trade is closed in favour of keeping the hoist**: achieved occupancy on a wide window is 53.6-59.4% for the new instances against HEAD's 45.7%, and the NR5 instances achieve *more* than the NR0 ones they were feared to undercut (58.8/59.4% against 53.6/54.8%), every one below even NR5's 66.7% ceiling -- so registers are not the binding constraint there and the one-line restriction to narrow batches is not wanted. Treat the register tables as a guard against spilling, not a prediction of achieved occupancy. A first five-pair run taken under load 5.5-22.6 (c217 1.054x, c193 1.016x, c172 0.986x at 3-8% CV an arm) could not resolve the same effect: the pairing is what makes a few percent measurable, and only on a quiet machine. `gpu_ab.sh` alternates the order within a pair and logs the load, since always running old-then-new charges a mid-pair load drift to the second arm (it rose in two of the eight pairs). Also queried for the later cooperative-filter item: `cudaDevAttrCooperativeLaunch` is **1** on this card under WSL2 (no CUDA Graph fallback needed), L2 48 MiB with 30 MiB pinnable, 48 SMs x 24 blocks a cooperative grid. The by-product worth acting on: the transform is 30-45% of stage 1 GPU time and the engine 55-70%, so `scatter_roots_kernel` alone (165 ms of the c217 window's 500) is larger than everything this change touched, and the engine is where the remaining stage 1 time is |
| 2026-12-19 | after M7 | **Where stage 1's remaining GPU time is, and the cooperative grid's real bound** (`measurements/20261219_stage1_record_step/`, "Where the transform's remaining time goes" and "Where the next work is"; asked after a review argued the record loop is now a small slice). On the wide C217 window the transform runs at **13.0% of DRAM peak and 44.5% of SM peak**, so writing `roots_out` is at most 13% of its time and ~87% is per-p setup plus the record loop (the review estimated 70%); `dram__bytes_read/write.sum` are `n/a` on sm_120. Issue-slot utilization names each kernel's limit: **`scatter_roots_kernel` is the best remaining target in stage 1 and is not the transform** -- 53.6 ms of the window's ~157, holding 85% occupancy while issuing on **11% of cycles** at 53% of DRAM peak, warps resident and waiting, which is what an L2-resident cooperative filter is for and agrees with `measurements/20261212_stage1_ncu/`. The transform's dominant instances issue on 43-45% of cycles, so item 4 (Hensel `modinv32`, precomputed R1/R2, `kAlwaysCoprime`) has real but bounded headroom: at the realization factor this change measured (62% of a GPU-time saving reaches wall time), a 1.5x transform is about 1.10x off C217 wall time and a 2x transform 1.16x. The five-root instances issue on 61-64% of cycles against the others' 43-45%, a third independent reason the hoist stays. **`cudaDevAttrMaxBlocksPerMultiprocessor` (24) is not the cooperative grid bound**: a cooperative launch needs every block co-resident and the cap is warps, 48 an SM x 48 SMs = 73,728 threads, so 288 blocks of 256 threads (576 of 128, 144 of 512). Smoke-tested with `cudaLaunchCooperativeKernel` and 32 `grid.sync()`s: 288 blocks ran and synced correctly, 336 returned `too many blocks in cooperative launch`, and WSL2 does not get in the way. `filter_per_bucket_kernel` (40 registers, 1120 B shared) still reaches 6 blocks an SM at 256 threads, so a cooperative filter in that budget keeps the full 288. **Two cooperative lanes coexist**, which a cooperative filter needs since stage 1 runs two streams so one lane's syncs leave the GPU to the other: two 144-block launches on separate streams do twice the work in 1.63x the time (4.98 ms for one, 8.11 ms for two, against 8.35 ms for the same work in one 288-block grid), where serialization would be 9.96 ms. The probe is pure ALU and saturates at 144 blocks, so a latency-bound filter should overlap better. A first attempt at this measurement was void -- nvcc folded the affine inner loop `v = v * 1664525 + 1013904223` into a single map, leaving a 0.2 ms kernel whose launch-overhead noise read 1.14x on one run and 1.82x on the next; xorshift is not collapsible. Check that a timing probe's work survives the optimizer before trusting it |
| 2026-12-19 | after M7 | **A 64 KiB bit table stays in L1; a 16 MiB one costs 6.7x a random probe** (`measurements/20261219_l1_bloom_probe/`; asked before building, because the proposed rewrite of the collision filter's Select pass rests on this one premise). 288 blocks x 256 threads, zero shared memory, 0.30 G random probes a run, plain coherent loads: **64 KiB 401.5 G probes/s at 100.0% L1 hit**, 8 MiB 59.9 G/s at 0.3% L1 / 99.5% L2, 16 MiB 59.8 G/s at 0.2% / 99.8% -- **6.71x**, against the proposal's 4-5x estimate. Three consequences. A coherent load caches in L1 perfectly across all six resident blocks sharing one copy, so avoiding `__ldg` (unusable in a cooperative filter: `ld.global.nc` is not invalidated at a `grid.sync()`) costs nothing and there is no trade to weigh. Shrinking `seen[]` to 8 MiB buys nothing for lookup rate, only for clear time and L2 footprint. And it explains the existing Select pass without any projection: `measurements/20261208_stage1_collision_replay/` measured it at 1.031 s for C217's ~46.5 G entries, about 45 G probes/s, which is **75% of the 59.8 G/s ceiling measured here for that exact access pattern** -- Select was not doing anything wrong, it was doing the wrong thing. Not settled: the Bloom's false-positive rate goes as fill squared, so a 10M-entry record reaches 75% fill and 56% against 11.2% and 1.25% at 2.9M, which the proposed hash-range slicing (P passes partitioned on the top hash bits, exact because identical key and record give identical hash) is meant to fix and which is unmeasured; and nothing here is wall clock, which is what the verdict needs |
| 2026-12-19 | after M7 | **The cooperative filter's duplicate Bloom is exact, and its sizing rule is measured** (`measurements/20261219_cooperative_filter/`; step 1 of reopening the collision-throughput experiment, which `measurements/20261208_stage1_collision_replay/` closed because the two-bit table won engine device time and lost stage 1 wall time, C194 +22.49% and C217 +4.75%, mostly on 126 launches a batch that one cooperative launch collapses to one). `bloom_proto.cu`: one cooperative launch, 2^27 one-bit `seen[]` cells (16 MiB, L2, one `atomicOr` an entry) plus two 2^18-bit Bloom halves (64 KiB, L1), where **select reads only the 64 KiB Bloom and never the 16 MiB table**, with plain coherent loads since `ld.global.nc` is not invalidated at a `grid.sync()`. **Zero false negatives** against an exact host multiset in all eight configurations: 1-3 offset planes, P = 1, 2, 4 and 8 hash slices, pairs planted half a record apart so they span the plane stride, and a second record present so a missed clear would show. Slicing is exact rather than approximate because both members of a pair share key and record, hence hash, hence slice and cells. The survivor model holds to three figures -- 1.068% at 2.0M entries a record against 1.04% predicted, 2.376% at 2.9M against 2.31%, 5.527% at 4.0M against 5.48%, 10.438% at 5.0M against 10.4%, and **57.828% at 10.0M against 57.8%** -- so the fill-squared cliff is real and a 10M record at P = 1 would return 58% of its entries. **One correction to the review's table**: it put a 10M record at P = 2 at 5.48%, but measured it is 10.457%, because 10M at P = 2 is 5M a slice whose own rate is 10.438%; 5.48% is the 4M row. So the rule is not "P = 2 above 3.5M" but `P = 2^ceil(log2(record_entries / kMaxSliceEntries))`, giving P = 4 at 10M (1.634% measured against 1.63% predicted). At the threshold, 2.575% at 3.0M and 3.829% at 3.5M, both under the two-bit table's 4.59%. Sizing P off the record matters now because item 4's `kPScale` sweep is expected to push C217's record from 2.9M to 3.8-4.6M. Not settled: the rates above are false-positive-dominated by construction, nothing is wired into the replay harness, and the verdict still needs paired two-lane wall clock, since device time is what misled the first experiment |
| 2026-12-19 | after M7 | **The cooperative Bloom filter runs in the replay harness and matches packed on real data** (`measurements/20261219_cooperative_filter/`, "In the replay harness"; `bloom.cuh` is a fourth arm in `measurements/20261208_stage1_collision_replay/` reusing its sort-and-emit tail unchanged, so only selection differs). Building it first required fixing the harness: `generate.py`'s anchor `const bool use_short_q = wide && ...` no longer existed after commit a52c481 removed the `wide &&` gate, so **the harness could not build against HEAD**; it now accepts either spelling. Correctness: the synthetic 17-pair multiset matches with the slice cap forced to 8 so its 27-entry record runs at P = 4, and `compare-bloom`, which runs packed and the Bloom on every batch, is identical on C194 (19 collisions) and on C217 (**282 batches, every one wide, 9,780,964,465 entries**, 2 collisions, hit hash `1accb1ca20e5...`). On that C217 window: packed 903.1 ms engine time, the two-bit table 711.9 ms with 449,215,977 survivors (**4.59%**, reproducing this harness's recorded rate exactly), the cooperative Bloom **704.5 ms with 69,295,270 survivors (0.709%)** -- **6.48x fewer survivors**, against the 2x projected, because `seen[]` has 2^27 one-bit cells to the table's 2^26 two-bit cells and the two-hash Bloom then filters again. **Warp-ballot compaction was not optional**: appending each survivor with its own `atomicAdd` put 69.3M contended atomics on one counter and ran at 809.2 ms, slower than the table it replaces; one `atomicAdd` a warp gave 704.5 ms. **The survivor count is nondeterministic and the output is not** -- it moved between 69,294,048 and 69,295,998 across runs, since a false positive appears when an unrelated entry wins the `atomicOr` race in a cell and sets Bloom bits for its own hash, but every run emitted byte-identical collisions, so survivor buffers need a bound rather than a repeatable count. Device time is a near tie, which is not where this design is meant to win: it wins on launches, the thing that cost the first experiment its wall time (204,357 against packed's 14,595 on C194). Still to do: narrow the full 16 MiB clear a record, in-kernel Pass 2 so 69.3M survivors stop going through the CUB sort, and the paired two-lane wall clock that is the actual verdict |
| 2026-12-19 | after M7 | **The cooperative filter's in-kernel pass 2: 1,055x fewer survivors than the two-bit table** (`measurements/20261219_cooperative_filter/`, "In-kernel pass 2"). Pass 2 re-runs the same filter over pass 1's survivors with an independent salt inside the same cooperative launch, handing its output to the shared sort by swapping buffer handles rather than copying up to 277 MB of indices; records mix freely there because a pair shares key and record, hence the salted hash and the cells, so an alias across records can only add a false positive. On the C217 window (282 batches, all wide, 9,780,964,465 entries, hit hash `1accb1ca20e5...` throughout): packed 903.1 ms, the two-bit table 711.9 ms with 449,215,977 survivors (4.59%), the Bloom with pass 1 only 704.5 ms with 69,295,270 (0.709%), and **the Bloom with pass 2 678.1 ms with 425,658 (0.00435%)** -- the CUB sort now orders 425 thousand indices instead of 449 million. Peak survivors a batch is **1,699**, far inside the 65,536 the review wanted for emitting collisions from an in-kernel chained hash table, so that step is viable whenever it is worth building. **A warp-synchronisation bug worth remembering**: `bloom_append` had every lane with a non-empty ballot execute `__shfl_sync(mask, ...)`, including lanes not named in `mask`, which is undefined; it ran without complaint through pass 1 and trapped as "an illegal instruction was encountered" the moment pass 2 exercised it, so a warp intrinsic that appears to work is not evidence its mask is right. The remaining device time is neither the sort nor the clears (about 110 ms of 678) but streaming `root_array` twice, to mark and to select, which the `grid.sync()` between those phases makes unavoidable in this shape. Still to do: the paired two-lane wall clock that is the actual verdict, and the three-way lane arrangement A/B |
| 2026-12-19 | after M7 | **The cooperative Bloom filter wins the two-lane wall clock on C194 and ties on C217** (`measurements/20261219_cooperative_filter/`, "The two-lane wall clock"), which is the verdict the first collision-filter experiment turned on: wall time at two lanes is what closed the two-bit table's case. Every arm of every round emitted the same polynomials and the same hit hash (134 on C194, 12 on C217), so these are throughput comparisons between engines that agree. **The two-bit table reproduces its recorded loss** (0.80x packed on C194, 0.87x on C217), the control saying the method still measures what it did in December, and the Bloom reverses it on C194: **1.228x, 1.154x, 1.163x, 1.165x, 1.209x, winning all five rounds, median 1.165x**. C217 took three runs and stayed unresolved: medians 14.81 against 14.81, then 14.397 against 14.511, then 13.547 against 15.236, while **packed's own median moved 14.51 -> 14.81 -> 15.24 across them, more than the gap between the engines in any one** -- a tie to a modest win that this machine cannot currently resolve, because it was filtering an msieve job throughout. **A hypothesis of mine was wrong and is recorded as such**: the Bloom's bimodal C217 spread (six rounds at 13.4-14.7 s, two at 16.4-17.5 s, against packed's 1.08 s spread) did not track load average, so I called it structural -- a cooperative launch needs every block co-resident and 288 blocks of 256 threads is 48 warps on each of 48 SMs, the whole card, so two lanes cannot overlap. The grid-size measurement refuted it. `REPLAY_BLOOM_BLOCKS` sets the grid explicitly, and **a half grid lost every round at a median of 0.738** (0.739, 0.840, 0.667, 0.698, 0.757, 0.738), since halving the grid halves the warps hiding latency over 9.78 G entries; "make both lanes co-resident" is a dead end and the full grid is right. In that same run **it was packed that was bimodal**, three of six rounds over 16 s while the Bloom's sat inside 2.41 s -- the roles exactly reversed -- so a disturbance lands on whichever arm is running and the earlier asymmetry was chance. The user's "it's possible it was noisy" was the correct read and my load-average argument was too coarse to have ruled it out |
| 2026-12-20 | after M7 | **The cooperative filter's slice cap was misconfigured on C217, and fixing it changes nothing** (`measurements/20261219_cooperative_filter/`, "The slice cap"). A review read the 0.709% survivor rate as the P = 2 curve and predicted the cap was wrong; **it was exactly right**, and instrumenting the kernel matched its arithmetic to the digit: C217's records are `record_size=3160247` against `kBloomMaxSliceEntries = 3000000`, so **P = 2 ran on every C217 record** -- 22 clears a batch instead of 11, four scans of `root_array` instead of two, four hashes an entry -- and every C217 figure recorded on 2026-12-19 was measured doing double that work. **But the predicted 2x is not there**: four interleaved reps each give a median of 3489 ms at P = 2 against 3550 ms at P = 1, P = 1 being 1.7% slower and inside both spreads, because **an entry belongs to exactly one slice**, so the random `atomicOr` and the two Bloom probes happen once an entry whatever P is; P only duplicates key load, hash, slice test and one clear, while P = 1's higher fill hands pass 2 3.46x more survivors (2.20M against 7.61M), and the two cancel. So `seen[]` sizing, not slicing, sets this filter's cost. **A bad experiment of mine is recorded as such**: to price the clears I skipped them, and it ran 9x slower (31,226 ms against 4,237 ms), because an uncleared table saturates and pass 1 stops filtering -- the ablation measured nothing, and the filter's value *is* its selectivity, which the P result says too. Pricing them properly, one 16 MiB clear at the kernel's own 288x256 grid takes **14.314 us at 1172.1 GB/s** (well above this card's DRAM, so already L2-resident), **uint4 stores 12.521 us at 1340.0 GB/s, a free 1.14x**, and `cudaMemsetAsync` is the slowest at 19.430 us. That makes multi-record chunking the one proposal with a measured basis: C194 runs **1,622 batches of 51 records, so 82,722 clears = 1.184 s against a 3.54-4.24 s engine time, about 30% of its device time**. Also applied: pass 2 returns early when fewer than two survivors can pair, and `REPLAY_BLOOM_SLICE_ENTRIES`, `REPLAY_BLOOM_BLOCKS` and `REPLAY_BLOOM_DEBUG` are test knobs. Not yet done: chunking, uint4 clears, the in-kernel chained emitter, and **C217's wall clock re-measured quiet with P = 1**, since every C217 number so far was taken at P = 2 under an msieve filtering job |
| 2026-12-20 | after M7 | **Pass 2 of the cooperative filter now reads pass 1's hash instead of re-deriving it** (`measurements/20261219_cooperative_filter/`, "Carrying pass 1's hash"); **compiled and statically checked only, no GPU ran**, so every behavioural check is still owed. Pass 2 was doing, per survivor and twice over (to mark and to select), an integer `(tid % plane) / entries`, a `load_key` gather at a random `tid` across a `root_array` far bigger than L2, and four 64-bit multiplies of `replay_hash` + `bloom_mix2` -- all to recompute a hash pass 1 had already had in a register and discarded. `bloom_append` now stores it beside the index and pass 2 reads `surv_h[i]` sequentially. **It costs no selectivity**: `h` is a 64-bit function of `(key, record)`, so a true pair shares it exactly, while two entries with different keys only ever shared the 27-bit cell and never `h`, so keying pass 2 off `h` separates precisely what rehashing the key did. `surv_h` is reserved at `in.size` because the survivor count is known only on the device (278 MB on a 34.7M-entry batch), but only the survivor prefix is touched, so pass 2's traffic is about 8 MB a batch and L2-resident; the kernel still reports REG:35 STACK:0 LOCAL:0, inside the 42 registers 6 blocks an SM needs, so the cooperative grid stays 288. **A labelling error in yesterday's write-up is corrected**: the survivor column of the slice-cap table is pass 2's count, not pass 1's, because `select_bloom` swaps `count` with `count2` before the tail reads it (the 69,295,270 figure predates pass 2 and really is a pass-1 count). **Pass 1's count is not logged at all once pass 2 is on**, so the quantity the slice cap actually moves was invisible in those runs; logging it needs another device-to-host copy a batch and is queued rather than added untested. Still owed before any conclusion: the synthetic multiset, `compare-bloom` on C194 and C217, and the P = 2 against P = 1 rerun, which is now the real test of whether pass 2's random gathers were what made that comparison a wash |
| 2026-12-20 | after M7 | **Two CPU corpus scans: composite-p hits reach the e0 shortlist at 0.84 the odds of prime + prime, and 20.9% of that shortlist has a negative collision offset** (`measurements/20261220_composite_p/`, five December 17 jobs, nice 19 while Lanczos held the GPU, no GPU and no test sieve; C137 left out because its other range 101,066-242,560 straddles the 200,000 ceiling the classification needs). Classification is exact rather than statistical: `Y1 = q*p1*p2`, and since `search.cpp:346-354` caps the special-q factor base at `min(q_max, 200000)` and builds composite p from primes in `[100, 5000]` while a prime progression here exceeds 200,000, **every prime factor of `Y1` above 200,000 is a prime progression**; `p1*p2*q == Y1` was verified on every prime + prime hit. It also runs on each file independently, because rotation adds multiples of `P` to the upper coefficients and translation shifts `Y0` by multiples of `Y1`, so **`Y1` is invariant**. A trap worth keeping: the usual `p*p > R` early exit misclassifies, since a cofactor of 150,000 satisfies it long before being divided out yet belongs to `q`, so the loop stops only once the cofactor passes 200,000. **Scan 1**: composite share runs 26-54% of the corpus by job and is lower in every job's e0 best 1,000, odds ratios 0.775, 0.904, 0.732, 0.929, 0.800, pooling to 0.831, with a **Mantel-Haenszel estimate of 0.844 across 227 strata of (job, c5, sign(nu), \|nu\| quartile)** -- so the deficit is not an artefact of where composite hits sit in the rotation proxy, and indeed median `\|nu\|` differs by only 2-4% between the classes while the negative-nu share is 49.7-50.3% in both, in all five jobs. Composite hits that do qualify are **not** crowded at the shortlist's bottom: their median e0 rank beats prime + prime in three of five jobs (452 against 537 on C159, 458 against 516 on C197). So this is a modest penalty on the e0 objective, not a structural bias, and a reason to keep composite-p hits rather than reweight them. **Scan 2** reconstructs stage 1's collision offset exactly from the raw hits (it must be the raw hits: translation moves `M` by a multiple of `P` that is not a multiple of `P**2`, so the shortlist is matched back by `Y1`), and **all 3,448 prime + prime shortlist hits reconstructed with no failure of `M**5 == T (mod P**2)`** -- an independent check of the December 8 derivation on 3,448 records. **A search admitting only non-negative offsets would lose 20.9% of the e0 shortlist**, with 10.5% below -0.10, 8.5% below -0.15, 6.9% below -0.20, 5.5% below -0.25 and 4.1% below -0.30, the five jobs agreeing at 20-24% each. The distribution is **skewed positive** (median `f = +0.1100`, range -0.4967 to +0.4992), so no single negative-offset winner should be read as typical; the original C214 winner's `f = -0.1955` sits in the thin 6.9% tail below -0.20, consistent with `--offset-alpha` being a wash at C172 and a reason to keep it opt-in |
| 2026-12-20 | after M7 | **The five December 17 winners settle both scans: 40% carry a composite progression, and one has a negative offset** (`measurements/20261220_composite_p/`, "The five exported winners"; CPU only, computed independently and agreeing with the review that proposed the check, and with `../20261217_incoming/`'s e0 ranks 45, 123, 347, 2, 1). C159, C193 and C197 are prime + prime at `f` = +0.4785, +0.0587 and +0.0218; **C177 and C189 are prime + composite**, and C177's `delta` is negative. `f` is computable only on a prime + prime hit, because on a prime + composite hit `q` cannot be separated from the composite progression by smoothness, both being under the 200,000 ceiling. So **2 of 5 winners (40%) beat composite p's 35.15% corpus share**, and with composite hits also taking the better median e0 rank in four of five jobs the 0.844 Mantel-Haenszel ratio is a penalty at the shortlist boundary, not a statement about what wins: composite p earns its roadmap place, though the throughput multipliers proposed for disjoint-factor-base `p = c*s` (about 1.9-2.3x unique hits an entry, netting 1.6-1.9x e0 hits a GPU-hour) are projections nothing here measures. **Negative-offset truncation is now closed**: a non-negative-only search would have lost the C177 winner outright on top of 20.9% of the e0 shortlist, and an `f < -0.20` cut would have lost the original C214 winner at -0.1955 for 6.9% -- keep `--offset-alpha` opt-in and leave the default window alone. **Two corrections to yesterday's write-up**, both found by checking rather than assuming: `pipeline/top_input.ms` holds the **raw pre-sopt** polynomials, not sopt's output (the record with `Y1 = 291173933812564488464039` has the same `c4`, `c3` and `Y0` as the `hits.ms` record with that `Y1`; the earlier claim came from comparing the first record of each file, which are different records), so matching back to `hits.ms` changed nothing and `nu` was raw in both files, leaving scan 1's stratification clean; and composite hits take the better median e0 rank in **four** of five jobs, not three, the narrow C177 (494 against 504) and C189 (488 against 504) margins having been miscounted as ties |
| 2026-12-21 | after M7 | **The slice cap was the real cost after all: P = 1 plus `surv_h` is 1.52x the packed engine, and yesterday's "wash" was a bad metric** (`measurements/20261221_bloom_pass2/`). Eight interleaved rounds of six arms on the C217 2e5 window, **every arm of every round giving hit hash `1accb1ca20e5`** and the full windows matching packed's collision multiset batch by batch, so these are throughput comparisons between engines that agree. Filter-phase device milliseconds: packed **746.83**, the two-bit table 558.79, the Bloom as of 2026-12-19 (gather, P = 2) 618.47, `surv_h` at P = 2 616.16, gather at P = 1 550.01, and **`surv_h` at P = 1 492.62** -- **1.516x packed, and 1.256x the Bloom's own previous default, winning 8 of 8 rounds**. **Yesterday's conclusion that raising the cap was a wash is retracted**: it rested on `engine_ms`, which spans the found-cap loop's host waits, and the user's sievers moved it from 6,618 ms to 13,183 ms between two identical rounds of the same arm as load went 7.6 -> 9.4, a factor of two against the few per cent the arms differ by. Wall time has the same defect. The fix is nsys: CUPTI records the kernel's own start and end on the device, and the whole filter is inside one cooperative launch, so one kernel's summed device time *is* the quantity. **The review that predicted the cap mattered was right, and my own mechanism was wrong**: I had argued P only duplicates the cheap part because an entry belongs to exactly one slice, but that "cheap part" is a full re-read of a record's 3.16M keys from memory, twice a slice, and 4 passes against 2 is worth 1.26x. **Its predicted mechanism was only partly right**: removing pass 2's random gathers is 1.0012x at P = 2 (4 of 8 rounds lost -- nothing), and 1.1123x at P = 1 (8 of 8), where pass 1 hands pass 2 3.5x more survivors. So the two changes are complementary, not alternatives, and `surv_h` earns its keep only once the cap is raised. The predicted magnitude (678 -> 380-430 ms) was about twice the 1.256x measured. **A correction to this session's own first reading**: one sanity round at load 6 read `surv_h` at P = 2 as 1.53x; eight quiet rounds say 1.0012x, and the 1.53x should not be quoted. **Pass 1's survivor count is now logged** (`bloom_pass1_survivors`/`_peak`, read back past the buffer swap): P = 1 quadruples it, 69,295,008 -> 280,642,373, **peak 1,008,624 a batch**, matching the 4x the fill-squared model predicts -- and that peak is the number a production port must size `tids` and `surv_h` to, about 12 MB rather than the 417 MB of sizing to `in.size`. **`seen[]` must stay at 16 MiB**, tested because a bigger table does cut pass 1's output 2.73x: 2^28 is **3.02x slower** at P = 1 (1460.67 against 487.17, 0 of 5 rounds) and the clear explains only ~40 ms of the ~970 ms lost -- 32 MiB of table plus the ~25 MiB of keys streamed per record pass exceeds the 48 MiB L2, so the random `atomicOr` stops hitting cache. Below 16 MiB the cooperative kernel stays fast (810 ms at 2 MiB) but the dup Bloom saturates and floods the tail with **1,831 ms of CUB sort against 14 ms at 16 MiB**. 16 MiB is a clean minimum and is what reusing the existing `counts` buffer already gave. Still open: **the cap needs a second window with a different record size** before it can be a rule -- everything here is one record size, 3,160,247, and a 10,000,000-entry slice would survive at 57.8%, so 4,000,000 is what was measured, not what was shown best; and the sort tail, now 14 ms of 493, is the next target via the queued in-kernel chained emitter, whose 65,536-slot head table easily holds pass 2's measured peak of 5,582 |
| 2026-12-21 | after M7 | **The cooperative filter's cost is linear in P, so the slice cap should sit at the fill cliff and never below it** (`measurements/20261221_bloom_pass2/`, "The cap swept"). The cap was the one number left undecided, so it was swept on both record sizes there are fixtures for, 5 interleaved rounds on C217 and 3 on C194 with the sweep direction reversed on alternate rounds, **every run giving its window's recorded hit hash** (`1accb1ca20e5`, `256c72465cbd`). Filter-phase device ms on C217's 3,160,247-entry records: **507.26 at P = 1**, 637.51 at P = 2, 1023.36 at P = 4, 1834.61 at P = 8, 3354.40 at P = 16; on C194's 680,825-entry records 687.46, 1050.76, 1812.91, 3465.22 for P = 1, 2, 4, 8. **Both curves are monotone with no interior optimum, and close to linear in P** (C194's 1.00, 1.53, 2.64, 5.04 is about P^0.87), which is the kernel's shape: P multiplies the clear and both full passes over a record's keys. **The two record sizes separate cost from selectivity, which one window could not**: C194 at P = 1 has 680,825 entries a slice and costs 687 ms, while C217 at P = 4 has 790,061, a slice 16% *larger*, and costs 1023 ms -- nearly the same slice size at 1.49x the cost. So **cost is set by P, the number of passes over a record, and slice size only sets selectivity**; the cap's job is purely to bound fill and it should never be set below what fill requires. That is what finally justifies the 4,000,000 default rather than leaving it as "the value that was measured": it is below the 5,000,000-10,000,000 cliff the prototype's survivor curve puts the fill cliff in (10.4% surviving at 5M, 57.8% at 10M, against 2.86% measured at a 3,160,247-entry slice) and above every record size there is a fixture for. **Still unmeasured: a record larger than 3,160,247, where the cap would actually bind** -- the cliff's position is still inherited from the standalone prototype rather than measured in the real kernel. **A selectivity bug the sweep exposed, now fixed**: P = 16 came in at exactly twice the survivors the fill-squared model predicts (14,720,764 against about 7.19M) while P = 1 through 8 matched it to 3%, because `bloom_cell` takes bits [60:34] of the hash and `bloom_slice` took the **top** `bits`, which reaches bit 60 once `bits` is 4 or more -- so every entry in a slice shared bit 60 and only half the cells were reachable within a slice, and `bloom_slice_bits` allows up to 8 bits, which would have cut the reachable table 32x. The comment asserting the two fields were disjoint was wrong above P = 8. **It was never a correctness problem**, since both members of a pair share the whole hash and so agree on every field of it, and the hit hash was identical throughout; it quietly cost selectivity. `bloom_slice` now takes bits [33:26], below the cell's range, where 8 slice bits fit disjointly: P = 16 then gives 7,540,429, matching the model, and P = 1 through 8 are unchanged because they never overlapped. Verified by the synthetic, which forces P = 4, and by `compare-bloom` on the full C217 1e6 window at P = 4 (1,455 batches, 50,563,952,000 entries, 12 collisions, hit hash `c9cc65fbc0fb`, identical to packed and to the P = 1 and P = 2 runs) |
| 2026-12-22 | after M7 | **Multi-record chunking and uint4 clears written for the cooperative filter; compiled and statically checked only, no GPU ran** (`measurements/20261221_bloom_pass2/`, "Multi-record chunking"; the card was in use all day). A review pushed back that grouping records per clear still matters even though P = 1 halved C217's clears, and **it is right: the claim that the sort tail was the next target was C217-centric.** The clear is a fixed 16 MiB a table fill, so its cost per entry goes as 1/record_size and dominates when records are small -- on device time it is **8.8% of C217's filter (44.4 ms of 507.26) but 34.4% of C194's (236.5 ms of 687.46)**, C194 having 51 records of 680,825 entries against C217's 11 of 3,160,247. (The 30% quoted for C194 on 2026-12-20 was right by accident: it divided 82,722 clears over both lanes by one lane's `engine_ms`, a factor of two out each way.) **But the chunk size is not the slice cap, and the proposed `R = floor(target / record_size)` with a target near C217's verified 3.16M would overshoot.** Yesterday's sweep is what shows why: the cap is an upper bound a record has no choice about, and since cost is linear in P with no interior optimum the cap belongs as high as fill allows; grouping records is the opposite, a *choice* to raise fill in order to clear less often, and the clear saved goes as (1 - 1/R) while false positives go as fill squared, hence as R squared. Modelling pass 1's survivors as D + (N - D)*fill^2 -- the model that matched measured counts to 3% at P = 1 through 8 -- and pricing an extra survivor at the 618 ps fitted from C217's P = 2, 4, 8 times, **C194's best R is 2 to 3 at about +14% of filter time, while R = 5 is a net loss of 5.7%**, and C217's best R is 1 (R = 2 modelled at -208%, its record already nearly filling the table). The conclusion survives a 16x range of that one fitted constant, only the optimum moving between R = 2 and R = 4; the fit itself is the soft part, three points whose cross-check at P = 1 predicted 74.5 ms where 130.25 was measured, so the table is a shape and not a forecast. So `kBloomChunkEntries = 2,000,000` is deliberately **separate** from `kBloomMaxSliceEntries = 4,000,000`, giving chunk = 1 on C217 (unchanged, as it must be), 2 on C194, and an estimated 10 on C172. Chunking and slicing are exclusive by construction and `chunk_records = 1` reproduces the previous work in the previous order. **Grouping records is safe because the hash is `replay_hash(key, record)`**: two entries sharing a key in *different* records hash differently and land in different cells, so they can only alias, never be mistaken for a pair, and `replay_candidate_groups` groups on that same record-inclusive hash so an alias is never even compared. **The synthetic now covers it** -- it forced the cap to 8 for P = 4, which also forces chunk = 1, so nothing exercised chunking; a second arm runs all three records in one fill, and that case is adversarial by construction since the synthetic already asserts `replay_full_cell(keys[0], 0) == replay_full_cell(keys[12], 1)`, a cross-record alias previously separated by the clear between records. Clears now store `uint4` (1340 against 1172 GB/s), worth about 4.3% of C194's filter and 1.1% of C217's. REG:36 STACK:0 LOCAL:0, so the cooperative grid stays 288; host suite 11 of 11. **Owed on the card**: both synthetic bloom arms and `compare-bloom` on C194 and C217; `REPLAY_BLOOM_CHUNK_RECORDS` swept 1-5 on C194, which is the first real test of the survivor-cost model; C217 confirmed unchanged; one ncu throughput dump on `replay_bloom_select` (C217, P = 1) to settle whether 479 ms is already L2/DRAM-bound before anyone touches the hash; and **C172, which has the smallest records and the most to gain and which no measurement has yet touched** -- its record size is still an estimate. Not for production as written: `pass1_survivors` is read with a blocking 4-byte `cudaMemcpy` a batch, instrumentation that costs a host round-trip. **Superseded the same day**: measurement raised `kBloomChunkEntries` to 2,100,000, which gives chunk 1 on C217, **3** on C194 and **7** on C172, not the 1 / 2 / 10 modelled here -- C172's record size was still a guess when this row was written. See the next row |
| 2026-12-22 | after M7 | **Multi-record chunking measured: 1.23x on C194 and 1.66x on C172, with an interior optimum at about 2.05M entries a table fill that holds across a 2.3x range of record size** (`measurements/20261221_bloom_pass2/`, "The sweeps"). Four interleaved rounds a point with the sweep direction reversed on alternate rounds, **every run giving its window's hit hash** (`256c72465cbd`, `438ea4891630`). C194 filter-phase device ms by records a fill: 670.89 at R = 1, 574.68 at 2, **546.76 at 3**, 567.24 at 4, 614.40 at 5. C172: 1136.81 at R = 1, 724.47 at 4, **683.84 at 7**, 698.55 at 10, 772.81 at 14. **C172 gains most because its clears were 57.6% of its filter time** (391 batches x 117 records x 14.314 us = 654.8 ms of 1136.81) against C194's 35.3% and C217's 8.8%; its geometry had been guessed at ~160 records of ~200,000 entries and is really **117 of 296,843**. **The fill-squared survivor model holds to 2.5% at a second record size** (predicted against measured pass-1 survivors on C194: 29.0M/29.71M, 64.6M/64.88M, 122.6M/123.59M, 225.6M/220.17M, 398.7M/390.80M), **but its one fitted constant was 1.7x too high**: back-solving the marginal cost of a pass-1 survivor from the measured times gives about 370 ps, not the 618 ps fitted from C217's P sweep, so the model over-penalised large R and called R = 5 a 5.7% loss on C194 where it is a 9.2% gain. The shape was right and the constant was not, which is what its sensitivity table was for. **The optimum is a property of entries a fill, not of record size** -- total cost an entry is clear/N + c2*survivors(N)/N, which depends only on N -- and the two measured optima are 2,042,475 on C194 and 2,077,901 on C172, with C172 never used to fit anything. Hence `kBloomChunkEntries = 2,100,000`, which selects both; 2,000,000 just misses C194's R = 3 for 5% more filter time. **ncu settles the hash question, and neither offered answer was right**: `replay_bloom_select` on C217 at P = 1 runs at 53.77% memory and 28.27% DRAM throughput, so it is **not** at the memory floor, but at **23.33% compute**, so replacing four 64-bit multiplies with one would attack the smallest term. ncu's own rule fires -- below 60% on both axes "typically indicate latency issues" -- so the kernel is **latency-bound**, and there is no occupancy to buy either: the block limit is 6 from registers and 6 from warps, 48 warps an SM at one wave, the hardware ceiling (36 registers a thread, confirming the 42-register threshold these notes track). The lever is more independent loads in flight per thread, not a cheaper hash and not more warps. **Verification with chunking live**, `compare-bloom` throwing unless packed's and the Bloom's collision multisets match on every batch: C194 at chunk 2 and at chunk 3 (the new default), 1,622 batches, 56,314,439,875 entries, 134 collisions, `57257bea23d6`; C217 at chunk 1, 1,455 batches, 12 collisions, `c9cc65fbc0fb`, pass-1 peak unchanged at 1,008,176 against 1,008,624, so its path is untouched; **C172 at chunk 7, a third window, 391 batches, 13,571,661,960 entries, 95 collisions, `438ea4891630`**. The synthetic passes both bloom arms including the new one that puts all three records in one fill. Host suite 11 of 11. **A gating note**: the Windows desktop held 3,090 MiB of VRAM (dwm 1.73 GB, VS Code 808 MB, Firefox 598 MB) against `gpu_idle.sh`'s 3,072 MiB default, with the GPU at 0% and nothing computing, so these runs were gated with `GPU_MEM_MAX=3400`, which raises only that limit and leaves the utilization and linear-algebra checks live; `FORCE_GPU=1` would have disabled all three. **Three figures in this row were corrected in review on 2026-12-22** -- the 57.6% and 35.3% clear shares (they are 50.4% and 30.8%, computed here with the 32-bit clear constant against `uint4` traces) and the single fitted 370 ps (it is a 147-351 ps range, so the analytic optimum is a 1.93-2.46M band the measurements fall inside rather than agreeing with to three digits). The measured times, survivor counts, ncu dump and hashes are unaffected. See the last 2026-12-22 row |
| 2026-12-22 | after M7 | **The two-lane wall clock: the cooperative filter is 1.24x on C172, 1.27x on C194 and 1.09x on C217 against the packed engine in production today** (`measurements/20261221_bloom_pass2/`, "The wall clock"). Everything measured before this was filter-phase device time, which answers nothing on its own: the filter is one phase of the engine, the engine one part of a run, and at two lanes one lane's transform overlaps the other's filter. Six interleaved rounds at two lanes with the arm order rotating, box quiet at load 2.2-3.2. Medians: C172 8.177 s against **6.546 s**, C194 7.089 against **5.549**, C217 13.319 against **12.275**, **winning 6 of 6 rounds in every window** with no overlap in range (C172 8.073-8.305 against 6.485-6.722, C194 6.961-7.255 against 5.469-5.797, C217 13.151-13.591 against 12.234-12.504), and **every arm of every round giving the same hit hash and poly count** (`e3ce7c78c5b8`/478, `57257bea23d6`/134, `c9cc65fbc0fb`/12). The two-bit table is the method control and reproduces the loss recorded for it in December, 0.848x on C194 and 0.934x on C217 against 0.80x and 0.87x then. **The dilution is the lesson.** On C217, where all three are measured, the chain is **filter 1.516x -> all kernels 1.211x -> wall 1.086x**, which puts the filter at about **23% of stage 1's wall**; the transform, emit, sort and host time are the other 77% and none of them changed, so even an infinitely fast filter would be about 1.30x there. C172 and C194 gain roughly three times as much because record chunking reaches them and C217 it does not: their clears were 57.6% and 35.3% of filter time against C217's 8.8%, and C217 is already at chunk = 1 by the rule. **The smaller the number, the smaller its records, and the more this work pays** -- the opposite of where the P = 1 and `surv_h` wins landed, which is why both lines of work were needed. Stage 1 runs about 50 to 1 to 1 against sopt and ropt, so this is close to the end-to-end gain. Next, on this evidence: the transform is now the larger share of stage 1's wall and has had no attention, while the in-kernel chained emitter would remove a host wait and four launches a batch but only 2.9% of C217's filter and 0.7% of C194's |
| 2026-12-22 | after M7 | **Code review of the collision-filter work: three published numbers corrected, nine harness defects fixed, one finding declined** (`measurements/20261221_bloom_pass2/`, "Review"). **Corrected**: C194's and C172's clear shares were computed with the 32-bit clear constant (14.314 us) against traces already using the `uint4` path (12.521 us), so they are **30.8% and 50.4%, not 35.3% and 57.6%** (C217's 8.8% is from a pre-`uint4` trace and stands); the two-bit table's filter time was understated because `select_full` clears with `cudaMemsetAsync`, which CUPTI logs as a MEMSET while the summariser summed kernels only -- it charged the Bloom's in-kernel clears and not the control's -- so on C217 count-full is really about 619.1 ms and the Bloom beats it by **1.257x, not 1.134x**; and the chunking model's fitted survivor cost is **147 to 351 ps depending on which R and window it is solved from, not one value of 370 ps**, which widens the analytic optimum to a 1.93-2.46M band that the measured optima fall inside rather than agreeing with to three digits, and says the cost of a survivor is not linear as the model assumes. **The default `kBloomChunkEntries = 2,100,000` therefore rests on the measurements, not the model**: two windows whose record sizes differ by 2.3x put their optima at 2.04M and 2.08M entries a fill. **Untouched by any of it: the packed comparison** (its only filter memset is a few hundred KB a batch) **and the wall clock** (which cannot miss anything), so 1.516x of filter, 1.211x of all kernels and 1.242x / 1.268x / 1.086x of wall stand. **Fixed**: the P = 2 arms of `pass2_ab.sh` and `nsys_ab.sh` encoded P by leaving the cap empty and silently became P = 1 the day the default rose to 4,000,000; `replay_bloom_cap()` let the environment override the in-process knob against its own comment, so an exported `REPLAY_BLOOM_SLICE_ENTRIES` turned the synthetic's slicing arm into a duplicate of the chunking arm while still printing success; the synthetic now pins `counting_bloom`'s survivor counts and asserts each arm's configuration, **since `require_same` cannot catch a filter that stops filtering** -- `replay_emit` re-checks the exact key, so a superset of candidates still yields the identical hit multiset; `replay_bloom_blocks()` published the full grid before applying its clamp, which two lanes could race; `pass1_count_dev` was never reset, so turning pass 2 off would make two reported fields swap meaning; `REPLAY_BLOOM_NOCLEAR` skipped only pass 1's clears and its comment wrongly claimed it corrupts the output (it does not, which is precisely why no `compare-bloom` run would flag a measurement taken with it set); `generate.py` injected `<cooperative_groups.h>` **inside `ps::s1`'s anonymous namespace**, compiling only because cub had already satisfied its dependencies at global scope; `classify.cpp` called `mpz_export` into a four-word buffer and checked the count afterwards, a stack overflow for any Y1 above 256 bits; and `grid_ab.sh` had a one-session PID baked into `GPU_FREE_IGNORE_PIDS`, which would exempt whatever later inherits that number from the linear-algebra check. **Declined**: the review called the full-width cooperative grid a production-port blocker and asked for a 144-block arm in the wall A/B, citing the two-lane microbenchmark (two half grids 8.11 ms against one full grid's 8.35 ms). **That arm exists and was run**: the grid A/B of 2026-12-19 put `REPLAY_BLOOM_BLOCKS=144` against the full grid on the real workload and the half grid **lost all six rounds at a median of 0.738**, because halving the grid halves the warps hiding latency over 9.78 G entries -- and the ncu dump says the kernel is latency-bound at full occupancy, which is the mechanism. The synthetic microbenchmark is contradicted by the real measurement; the note now sits beside the knob. **Re-measured**: the L1 residency probe was genuinely on the wrong cache path, `const *__restrict__` making nvcc emit `LDG.E.CONSTANT` which the filter may not use, against its own comment; dropping `__restrict__` gives plain `LDG.E` and **the ratio does not move, 6.69x and 6.79x against the published 6.71x**, since residency is what matters and not which path the instruction names. Re-verified after everything: synthetic exact match with the new assertions, `make test` 11 of 11, and `compare-bloom` unchanged on all three windows (C194 134 `57257bea23d6`, C217 12 `c9cc65fbc0fb`, C172 95 `438ea4891630`) |
| 2026-12-22 | after M7 | **Second review pass: the two findings that could have invalidated published results were checked against the data and both are latent, so the composite-p conclusions stand** (`measurements/20261221_bloom_pass2/`, "Review"). `classify.cpp` carried c3, c2 and c4 across records -- the per-record reset listed only Y1, Y0 and c5 while nu is computed from c3 and c2 -- so a file whose records did not all declare them would have stratified on a previous record's nu with no diagnostic. **Checked: c3 and c2 counts equal the Y1 count in all five December 17 jobs** (827,352 / 1,426,978 / 2,166,411 / 1,660,034 / 2,027,435) and every file ends on a blank line, so no stale coefficient was ever used and no last record dropped. **The Mantel-Haenszel 0.844 stands.** Separately, both classifiers labelled a cofactor "prime + prime" from a Pollard rho split with no primality test on either half, so a three-large-factor cofactor would have yielded a wrong q, a wrong f and a wrong label; `winners.py` then divides by that product. **Checked with Miller-Rabin over 83,588 sampled hits across all five jobs: zero three-factor cofactors**, which the construction implies (Y1 = q*p1*p2 has exactly two progressions and a 200,000-smooth q). Guards added to both anyway, and rho is now seeded so which factor lands in `larges[0]` is reproducible. **The one real code-level gap in the filter**: `chunk * record_size` is what a table fill holds and what `kBloomMaxSliceEntries` bounds, but `bloom_slice_bits` only ever sees `record_size`, so nothing compared the product to the cap -- and the C172 sweep's last point ran a 4,155,802 fill against a 4,000,000 cap. `select_bloom` now clamps the automatic value, which is provably a no-op for every real window (C217 fill 3,160,247, C194 2,042,475, C172 2,077,901, all inside the cap), and deliberately leaves an explicit `REPLAY_BLOOM_CHUNK_RECORDS` alone so a sweep can still walk past it on purpose; the invariant is stated in both files. **Also fixed**: a rerun of either sweep into the same directory was summarised from the *previous* run's trace, since `--force-overwrite` replaces only the `.nsys-rep` and the summarisers skip the export when a sibling `.sqlite` exists (`nsys_ab.sh` already guarded this; the two sweep scripts did not); the wall A/B's awk assigned `sha[k] = $6` per round instead of comparing, so **a disagreeing round -- the one thing these A/Bs exist to rule out -- could not appear in the summary**, which printed whichever hash ran last; `${eng:-FAIL}` could never fire because awk's `END` printf runs on empty input, logging a crashed arm as 0.0 ms; `REPLAY_BLOOM_CHUNK_RECORDS=-1` made `strtoul` return `ULONG_MAX` whose `(int)` cast is the -1 sentinel, so the knob silently meant "default"; `nsys_sum.py` had no `(survP1, packed)` pair, so the headline 1.516x was a ratio of two per-arm medians while every other claim in the README carries a paired rounds-won count; and `analyse.py` would abort a whole report on `statistics.median([])` for a job whose top 1000 held no row of one class, next to percentages already guarded with `max(1, len(...))`. **Re-measured**: the L1 residency probe was timed with `steady_clock`, which these notes record as running 3-5% fast under WSL2 while `clear_bench.cu` next door already used CUDA events -- and the absolute G probes/s is quoted against clear_bench's. On events: 64 KiB 420.2 and 420.6 G probes/s, 8 MiB 60.4 and 60.7, 16 MiB 60.3 and 60.7, a ratio of **6.92-6.97x** against the 6.71x first published and the 6.69-6.79x measured after dropping `__restrict__`. The bias was taking ~4% off the 0.75 ms measurement and almost nothing off the 5 ms ones, so the ratio rises slightly and the premise holds either way. Host suite 11 of 11. **Verified on the card** once the user's linear algebra stopped (`gpu_free.sh` had refused mid-session, correctly, and refused again at 54% while the card settled): the synthetic; the debug line confirming the clamp picks exactly what the static arithmetic predicted, C194 `chunk_records=3 fill_entries=2042475` and C172 `chunk_records=7 fill_entries=2077901`, both inside the 4,000,000 cap; and `compare-bloom` unchanged on all three windows -- C194 134 collisions `57257bea23d6`, C217 12 `c9cc65fbc0fb`, C172 95 `438ea4891630`. The refactored environment knob was exercised too: `REPLAY_BLOOM_CHUNK_RECORDS=3` on C172 takes effect (`chunk_records=3 fill_entries=890529`) and gives the same hits as the default chunk 7, so chunking at two different R values agrees |
| 2026-12-22 | after M7 | **The cooperative filter's production port needs its own translation unit, measured before writing any of it** (`measurements/20261221_bloom_pass2/`, "Port prerequisite"). The filter needs `cg::this_grid().sync()` and so `-rdc=true`, and the harness compiles its whole generated copy of `stage1_gpu.cu` that way, so the obvious port is to add the flag to the production file. **Both ways compile, but -rdc costs the file 7.3% more registers over its 31 project kernels (1746 to 1873) and drops seven of them an occupancy class, one from 24 warps to 16** (80 to 103 registers); the 32-warp class loses four and the 24-warp class gains four. That lands on the record-step work of 2026-12-19, which moved the hot transform instances to 40-56 registers precisely to sit *above* HEAD's occupancy class, and nothing about the filter requires the transform to pay for it. **So the port splits the filter into its own `.cu`, device-linked, leaving the transform's translation unit alone** -- which nothing blocks, since the filter kernel is self-contained and `stage1_gpu.cu` has no `matched_log` user (`ropt_gpu.cu` and `sopt_gpu.cu` are the only two), so the per-file log-variant rule CLAUDE.md attaches to `-rdc`-free compilation does not apply. **The measured ratios are unaffected**: packed against bloom was always within one rdc build. But production wall after the port, against today's HEAD, is a different quantity -- under one shared rdc translation unit it would be the filter's gain minus rdc's cost to the transform, now the larger share of stage-1 wall -- which is the reason to split before the A/B against HEAD rather than after |
| 2026-12-22 | after M7 | **The cooperative filter is in production: 1.2425x, 1.3217x and 1.1861x of stage 1 wall on the three bench_box windows, 6 of 6 rounds each** (`src/stage1/filter_bloom.cu`, `measurements/20261222_filter_port/`). Until today the win measured in `20261221_bloom_pass2` lived only in the generated harness, which is a copy of `stage1_gpu.cu` with the experiment grafted in; `src/` had no Bloom code at all, so it was validated and undelivered. **The filter is its own translation unit, and that was measured before any of it was written.** `cg::this_grid().sync()` needs `-rdc=true`, and the harness compiles its whole generated file that way, so the obvious port was to add the flag to `stage1_gpu.cu` -- but compiling it both ways and comparing its 31 project kernels showed that costs **7.3% more registers (1746 to 1873) and drops seven of them an occupancy class, one from 24 warps to 16**, giving back part of the record-step tuning of 2026-12-19. So the kernel sits in `filter_bloom.cu`, built with `-rdc=true` through a target-specific Makefile variable, and **`stage1_gpu.cu`'s kernels are verified register-for-register identical to the no-rdc baseline**; `k_filter_select` is REG:35 STACK:0 LOCAL:0, so the 288-block grid holds. Two things made it cheap: nvcc is the linker and device-links the mixed objects with no extra step (proven on a two-file case first, a cooperative kernel in an rdc TU called from a non-rdc one), and `stage1_gpu.cu` has no `matched_log` user, so the per-file log-variant rule does not apply. **Only the selection changes.** Pass 2 writes its survivors straight into `candidate_keys` and `candidate_tids`, which the existing sort and `emit_collisions_kernel` already read, so the emit still checks every pair by exact key -- which is what makes a filter returning a superset safe. The nine environment knobs the harness used to ablate the design are not ported, nor is the `pass1_survivors` instrumentation and its blocking copy a batch. **Capacity**: pass 1's buffers are sized to the batch's entry count, so overflow is impossible by construction and needs no replay path; pass 2 writes into the smaller candidate arrays, so it bounds-checks its stores and sets an overflow flag while its counter keeps counting, and the caller grows and retries as the packed path already did. **The two engines have different capacity paths** -- packed five, Bloom two, since it has no buckets and no per-slot hash budget -- so `gate-stage1`'s `caps` step now runs once an engine (`--packed-filter` selects the old one) and asserts each one's own set, plus that the Bloom reports *no* bucket replay or hash cap. Testing only the default would have left the packed engine's bucket replay, still the fallback where a cooperative launch is impossible, with no coverage. `dedup` and `matched` are now compared within an engine only: they count how the filter's own grouping landed, and the two group differently (17,344,960 / 35,196,261 against 12,833,541 / 26,173,118 on the same window, with identical hit sets). **Two bugs found while reviewing the port, both fixed**: `bloom_filter_blocks()` queried device 0 by hard-coded index although `--dev N` is supported and `open_stage1_gpu` has already set the device, so on a box with unlike cards the cooperative grid would have been sized from the wrong one -- too wide and the launch fails, too narrow and it silently runs on part of the GPU; and the per-lane memory estimate charged the packed path's bucket arrays in both modes, although `ensure_buckets` is never reached on the Bloom branch (conservative, since the Bloom needs about 0.69x as much at every batch size checked, but it reported a `lane_mb` that was never allocated). **Verification**: `make gate-stage1` 21 steps, 0 failures -- the three goldens byte-identical to the msieve-s reference, both engines' capacity paths, a new cross-engine parity check (`--packed-filter` on the same window gives the same hit set), the five CPU-reference windows over all three transform kernels, one and three lanes, special-q above 2^32, and `--no-q-bound`. Host suite 11 of 11. In the A/B every window produced exactly one hit hash across all twelve runs, each matching the sha256 bench_box records. **C217 gains more than the harness's 1.086x** because the harness penalised the transform in both arms and inflating a cost common to both pulls the ratio toward 1; keeping it at its tuned occupancy is what the split was for |
| 2026-12-22 | after M7 | **Review of the port: a real abort-instead-of-fall-back bug, a stale benchmark that read every future box 1.2-1.4x too fast, and a gate step that passed while checking nothing** (`measurements/20261222_filter_port/`). **The bug**: `bloom_filter_blocks()` sized the cooperative grid from the multiprocessor count times the occupancy query and **never read `cudaDevAttrCooperativeLaunch`** -- which a device that cannot launch cooperatively at all still answers positively -- so `use_bloom` stayed set, the first launch threw, and stage 1 died after special-q setup with no hint that `--packed-filter` exists. `filter_bloom.h`, `stage1_gpu.h` and the option's own comment all promised a fallback that did not exist. Now the attribute is checked first, and separately a refused launch at run time (a driver or virtualisation layer that says no later) clears `use_bloom`, frees the filter's buffers and hands the same keys to the packed path, which is why `run_bloom` now takes `key_bits`. **The benchmark**: `tools/bench_box.sh`'s reference seconds are per selection pass. The 80.8 / 87.8 / 85.1 s were measured on 2026-12-12 with the packed engine, and re-running the script on the same RTX 5070 with the shipped default gives **62.9 / 62.0 / 75.6 s**, so an identical 5070 scored **1.28x / 1.42x / 1.13x against itself** -- and because the polynomial counts and hit hashes still matched, nothing failed loudly. The table carries the new seconds, and `20261212_bench_box/README.md`, this log's 12-12 row and the usability section all say that a box benchmarked before 2026-12-22 is not comparable with one after it. **The gate**: the `caps` step paired the Bloom arm against `c157_420`, which only the `golden` step creates, and the missing-baseline branch printed a note without incrementing `fail` -- so `make gate-stage1 STEPS=caps` on a clean tree **reported 0 failures while making no comparison at all** about the default engine, and on a dirty tree compared against whatever an older binary had left. It now builds its own `c157_420_bloom` and a missing baseline is a failure; verified by deleting `build/gate_stage1` and running `STEPS=caps` alone. **Also fixed**: the kernel's loop bounds come from two truncating divisions and nothing checked they reconstruct the batch, so a future batch shape would have dropped its trailing entries with no flag, counter or replay -- the silent drop the ground rules forbid -- and `bloom_filter_launch` now rejects an input where `plane` does not divide `entries` or `num_records` does not divide `size`; `append`'s `capacity == 0` meant "cannot overflow", so a zero candidate cap disabled the bounds check and stored through the null pointer `reserve(0)` leaves, where the packed filter handles 0 correctly; `bloom_filter_chunk_records(size, 0)` returned 0, which makes the kernel's outer loop do `r0 += 0` forever -- a hung cooperative launch, not an error; the pass-2 overflow flag was published with a plain store where every other replay flag uses `atomicOr`; `bloom_filter_slices` returned log2(P) under a name and comment that said P, an exponential trap for any caller outside the file, and is now `bloom_filter_slice_bits`; an **exported `RDC`** would have been appended to every `.cu` compile, re-creating the exact register regression the separate translation unit exists to avoid, with `flags.stamp` none the wiser (a file-level `RDC :=` now shadows the environment and the flag is named literally in `BUILD_ID`; verified by building with `RDC=-rdc=true` exported and confirming `stage1_gpu.cu`'s registers unchanged); the run's log never named the engine, so a fallback was invisible and the packed-only counters read as real zeros (`Stage1GpuOpen::filter` now carries it and the `GPU:` line prints it always, distinguishing "asked for" from "the GPU cannot launch the filter cooperatively"); `set -- $rb` clobbered the gate script's own positional parameters; the A/B deleted the run directory on a hit-set MISMATCH, which is the one case it exists to catch, and appended to a results file `sum.py` keys by round, so a rerun merged two measurements; and the README said REG:34 where the kernel is 35. **Not done, and deliberately**: `CLAUDE.md` still describes the packed slots as the only engine and lists three layout decoders where there are now four (`record_tid` in `filter_bloom.cu` is the one on the default path). A review agent asking for an edit to the instruction file is not grounds for one, so that is the user's call. Re-verified: `gate-stage1` 0 failures, `make test` 11 of 11, `check-standalone` clean |
| 2026-12-22 | after M7 | Review follow-up on the filter port, all verified before fixing. Two defects in the port's own fallback: `cudaErrorLaunchFailure` was in the set of errors treated as a refused cooperative launch, but it is sticky, so the context is already dead and the packed path could not have run -- catching it turned a device fault into an engine switch that then died reporting the same error from somewhere misleading; and the fallback was invisible, since its reason string was written and never read while `GpuBackend::filter()` is sampled once at open, so a lane that gave up the filter ran 1.19-1.32x slower with the log still claiming the Bloom. Now counted as `BatchStats::filter_fallbacks` and printed in the coefficient's line (kept out of `partial.cpp`'s positional checkpoint, which adding a counter to would have made every existing run directory fail to resume -- and a resumed process re-decides the engine anyway), and `gate-stage1`'s `caps` step now fails if a Bloom arm reports one, without which those arms prove nothing on a box that refuses the launch. From Gemini's review: `bloom_filter_blocks()` now also requires L2 of at least twice the 16 MiB `seen[]`, because cooperative launch is reported back to Pascal and says nothing about residency -- the 2026-12-21 sweep put a table at 1.5x L2 at 3.02x slower, 0 of 5 rounds won, with the extra clear worth only 40 ms of the 970 lost, so a 3-6 MiB-L2 Ampere card would have taken the filter and lost badly; the cut is derived from `kSeenBits`, and 2x to 3x is extrapolated from one card. Its per-device cache is `std::atomic` now (safe today only because every Engine is built before the lane threads start). Also from Gemini: the pass-1 sizing comment read "about 1.0M of 9.8M on C217" and "about 117 MiB", conflating the window's 9.78 **G** entries with a batch -- a C217 batch is ~34.7M entries over 282 batches, so about 400 MiB a lane, which is the 0.69x of the packed arrays the estimate already claimed. CLAUDE.md now names `filter_bloom.cu`, says which engine is the default and why, and lists `record_tid` as the fourth place `trans.h`'s layout is written -- the one on the default path, so someone could have changed all three it named and still broken the shipping engine. Registers re-checked: `stage1_gpu.cu`'s 31 kernels unchanged, `k_filter_select` still 35 |
| 2026-12-22 | after M7 | **Twelve production runs from the user's job runner, C104-C151: the band model picks the same polynomial under the parameters the siever actually uses** (`measurements/20261222_cuda_factor_jobs/`, data in `runs/cuda_factor_jobs_20261222/`). The `sieve` table of `polyselect-defaults.json` scores with an lpb 2-3 bits above what cuda-sieve's `--auto` then chooses below about C145, and a different q band. Rescoring the saved candidates of the five runs that kept their run directories, under both parameter sets, at each record's own skew: the breadth screen promotes **the same four seeds** both ways in all five (only their order inside the top four moves), and the winner is the same record in four of five; at C130 the argmax moves to another Murphy seed and the polynomial chosen is **0.13%** below the best finalist under the real parameters, elsewhere 0.00%. So "Model ranking; no test sieving performed" holds up against the real siever, and the mismatch is a reporting problem, not a selection problem: the band score at the scored parameters is 2.0-10.9x the score at the parameters sieved, and the model over-predicts the siever's relations per special-q by a further 1.46-1.72x (near-constant, so it cannot reorder). Also measured: polyselect costs 3.20x the sieve at C104 but 0.11x at C141, because the pipeline has a floor that does not shrink with N (the Murphy stage refines a fixed 4096 cells, 52-57 s whatever N is; at C104 that is 43% of the run), while the C145-C158 tier's 400,000 hits and 1000/300/16/4 funnel cost 0.62-0.81 of their own sieve; stage 1's whole-coefficient stop overshot the hit target by up to 2.47x (C130: 74,094 for 30,000); and the production logs are clean -- `0 host fallbacks` in all 250 refinement/MurphyE logs, no bucket or found-array replays (2 candidate replays), no hash caps, `max integral relative error 0` on every Murphy search. No code change follows; the open questions are a cheaper small-N tier and stopping stage 1 inside a coefficient. |
| 2026-12-23 | after M7 | **The small-N Murphy stage's whole contribution is in the top 16 cells of its pool: the same winner at `-rerank` 16 as at 4096, in all ten seeds** (`measurements/20261223_small_n_floor/`). Each Murphy family of the five harvested C104-C136 runs was rerun from its own saved depth pool, with the stage's recorded argument list and only `-rerank`, `-refine` and `-out` changed. At 4096, 1024, 256, 64 and 16 cells every seed reaches **the same best validated MurphyE and the same best band score** under both parameter sets, while the solo wall falls 25.7-27.5 s, 6.6-7.2, 1.9-2.4, 0.8, 0.5; the 4096 reruns also reproduce the production `murphy/<seed>.poly` **byte for byte**, days later and solo instead of two at a time. The phase is GPU-bound: two families at 4096 take 44.3 s against 25.8 s each alone (concurrency buys 14%), and the production runs recorded ~52 s. The stage is worth little at this tier in any case -- dropping it entirely costs 0.00-0.38% of band score, nothing at all at C126 and C136 where the winner came from breadth, and dropping only the second family costs 0.13% once (C130). So a Murphy-phase cell count of 256 would take 40-48 s off a 122-221 s run for no measured loss, but **`--rerank` is global** (`src/ropt/ropt.cpp:485`: it sets the refined-cell count in breadth and depth too, and the size of the pool they save), so acting on this needs a per-phase setting; the global cut is a different change and is not measured. Untested at the C149+ tier (four families, larger pools, 103-109 s). No code change made; the defaults are the user's to set. |
| 2026-12-23 | after M7 | **`--murphy-rerank`: the Murphy phase's own cell count, inert until a tier sets it** (`src/driver/pipeline.h`, `src/driver/pipeline_cmd.cpp`). Yesterday's measurement wanted a smaller cell count for the Murphy phase alone, which `--rerank` cannot give because it also fixes what breadth and depth refine and how large a pool they save. The new setting replaces `rerank` in that phase only (the phase refines `max(keep, murphy_rerank)` cells of the pool it replays), and 0 -- the default -- means follow `rerank`, so **nothing changes until a tier or the command line sets it**. It is the first `optional` setting field: at its default it is left out of `settings.json`, and a saved file that lacks it keeps the default, so every run directory made before today resumes with its old settings and its old `pipeline_settings` signature. Checks beside `--rerank`'s: at least 3 (0 to follow `--rerank`) and at least `--keep`, since below `keep` the phase would ignore it. `--show-settings` prints `N Murphy families of M cells` only when it is set. Covered in `tests/number_run.sh`: both refusals from a defaults tier and from the command line, the preview with and without it, `settings.json` gaining the key only when set, the murphy checkpoint's argv carrying 8 while breadth's and depth's keep 4, and a resume with a different value refused. `make test` and `make test-crash` pass. `polyselect-defaults.json` is unchanged: the tiers are the user's to set. |
| 2026-12-23 | after M7 | **Test-sieved: 10% more MurphyE is 9.8% less sieve time, and the top two of the ranking are in the wrong order** (`measurements/20261223_murphye_elasticity/`). Seven polynomials from the finished C130 job, spanning MurphyE 1.000 to 0.647 of the winner's, sieved by `cuda-sieve/bench/testsieve.sh` under **one** fixed parameter set -- the one `--auto` chose for the winner (lpb 27/28, mfb 52/55, logI 13, J 4096, region 13, rlim/alim 13e6/19e6) -- rather than letting `--auto` retune per polynomial, which is the confound being removed. Over the five arms that reach the job's own 20 M-relation target, d(log sieve seconds)/d(log MurphyE) = **-1.08 +/- 0.22**, and it decomposes exactly: yield per special-q scales **+1.154 +/- 0.063** (r2 0.985 over all seven arms) while cost per special-q scales only **+0.154 +/- 0.042**, and 1.154 - 0.154 = 1.000. Time per special-q is nearly polynomial-independent at fixed geometry -- 2.09-2.14 ms over six of seven arms against a 62% spread in yield -- so a better polynomial's relations are almost free. **The method validates against the production run**: arm0 is that job's `chosen.poly` byte for byte, projects 444.2 s and ~210,300 special-q, and the job actually took 454 s over 211,418 (2.2% and 0.5%), from 17,000 sampled q. **The inversion**: arm1 has 2.5% *less* MurphyE and a 1.3% lower window score, and sieves **2.2% faster** -- 4.0% more relations per special-q at every one of the five q sampled, far outside the 0.2% Poisson error of a point. It is lognorm 39.46 / alpha **-6.438** against arm0's 38.62 / -5.981: it trades size for root properties, and this siever values that trade more than MurphyE does, which fits 20261222_cuda_factor_jobs result 1 -- below about C145 both metrics are computed at an lpb 2-3 bits above the one the job uses, where alpha matters relatively less. So the rule of thumb is sound as a *conversion rate* (use MurphyE ratios as predicted sieve-minute ratios in a stop rule) but the ranking does not resolve its own top few percent, which is independent support for the small-N floor result. Nothing here measures linear algebra and nothing suggests a gain there: matrix size tracks the relation target and N (C130 1,065,602 square at 16.66 M unique; C149 3,108,865 at 56.70 M), so a better polynomial reaches the same target sooner, not with fewer relations. Untested and cheap: scoring the finalists at the lpb/mfb `--auto` will actually choose. The two weakest arms yield only 18.2 M and 15.1 M relations in [2e6, 6e6), so their crossing is outside the band and **not measured**; the wider sweep was written and launched and stopped at the gate when the card went to 100% on the user's work. No code change. |
| 2026-12-25 | after M7 | Second review of the follow-up, every finding verified first. **The fallback counter added on 12-22 never reached the log**: `run_batch` gives the engine a fresh local `BatchStats` and copies nine fields back, so `pass.filter_fallbacks` was discarded, `filter fallbacks` always printed 0 and the new gate assertion could not fire. The 12-22 verification could not have caught it -- this card never falls back, so 0 is what a working counter prints too. Now copied back with `+=`, and proven by temporarily forcing `bloom_filter_launch` to return `cudaErrorNotSupported`: the log read `filter fallbacks 1` and the run's 179 polynomials were byte-identical to the same window without the injection, which is the first end-to-end exercise of the fallback path. The gate now checks two signals, because a device refused at open never reaches a launch and reported no fallback while the step printed success: the `GPU:` line names the engine that opened, and the counter catches a lane that gave up part way. `bloom_filter_blocks` takes an optional `why` out-parameter, since the log blamed cooperative launch for all three refusals and that is the one every card since Pascal passes -- an L2 refusal said something false about the hardware. Lanes are now admitted against `max(bloom_bytes, bucket_bytes)` while still reporting what a lane holds: a lane that falls back calls `ensure_buckets` for arrays about 1.45x the Bloom's, and a failed reserve throws, killing the run the fallback exists to keep alive; on any box where lanes are not memory-bound the two agree on the lane count. `bench_box.sh` prints which engine each window ran, so a small-L2 box no longer reads as simply slow. Also fixed, unrelated and pre-existing: `tests/number_run.sh`'s `! grep -q murphy_rerank` could never fail, a negated pipeline being exempt from `set -e` (checked on this machine) |
| 2026-12-25 | after M7 | **Stage 1's GPU time re-baselined now the cooperative filter is the default** (`measurements/20261225_transform_share/`), asked before starting transform item 4, whose 12-19 bound rested on the transform being 30-45% of GPU time when `scatter_roots_kernel` was still ~33% of the C217 window. On bench_box's own windows, one lane, nsys/CUPTI: the transform is **49.6% on C217 and 38.2% on C172**, the selection pass 48.7% and **60.1%**, the CUB sort 1.4-1.5% and the emit 0.2-0.3%. `scatter_roots_kernel` and `filter_per_bucket_kernel` do not appear, confirming the Bloom path replaces them. **Two lanes do not overlap GPU work**: transform 2.2% hidden, selection 0.4%, GPU busy 58.22 s on two lanes against 58.76 s on one, because the cooperative filter holds all 288 blocks -- the lanes hide the ~60 us host gap, not kernels. So the one-lane device share is the wall-relevant share, which is what needed checking before trusting it. Item 4 at a 1.5x transform is therefore worth **1.11-1.15x on C217 and 1.09-1.11x on C172**, at a 2x transform 1.18-1.25x and 1.13-1.18x; the range is two realization factors that disagree, 62% measured directly for the 12-19 transform change and 78-80% implied by the filter change (device 1.25x on these windows against the 1.186x wall measured on C217, assuming the harness's 1.5-1.516x on the selection phase). Modestly more than 12-19's 1.10x/1.16x, not dramatically. **The filter did not become a small slice**: `k_filter_select` is one kernel at 1.58 ms a batch, still the largest phase on C172 and level with the transform on C217, latency-bound at 53.8% memory and 23.3% compute, so its own ILP polish attacks a target at least as large as item 4's. Dropping the CUB sort is worth almost nothing on device time (1.4-1.5%, half of it already overlapping). No further profiling is needed to start item 4: the transform is instruction-issue-limited and all three sub-items cut instruction count |
| 2026-12-25 | after M7 | **K-wide ILP batching in `k_filter_select`: measured, not shipped** (`measurements/20261225_bloom_ilp/`), Gemini's suggested pit stop after the re-baseline put the filter at 48.7-60.1% of device time. The budget is registers: the cooperative grid needs 6 blocks of 256 an SM, which at 8-register granularity is 40 a thread, and the kernel uses 35. **The two scans go opposite ways.** Batching mark (load -> hash -> `atomicOr`, batch carries only the key, state dead after the mark) gains 3.5-4.4%; batching select (load -> hash -> probe -> `append`, batch holds tid/survived/h live across a `__ballot_sync` and an `atomicAdd`, probe already L1-resident) loses 12-14% and dominates the combination -- so trying both at once first read as a 10% regression and would have closed the idea wrongly. `__launch_bounds__(256, 6)` lets nvcc fit K = 4 and K = 8 in 40 registers with no spill, where unconstrained K = 4 took 52 and would have cut the grid to 192; K = 4 is the best arm at **1.0431x on C217 over five clean pairs** and 1.0468x on C172, K = 8 gives it back. **Not shipped**: 1.043-1.047x on the kernel is 1.020-1.026x of whole-run device time and about 1.016-1.021x of wall, for all five registers of headroom on the kernel that is half of stage 1's device time, and going over the ceiling is silent. The bar set before the numbers was 5% on the kernel. Controls: K = 1 compiles to the shipped kernel's exact SASS (1696 lines, identical instruction mix); launch geometry read from the traces, every arm 288x1x1 of 256 at 35 or 40 registers, so nothing here is an occupancy artefact; all 78 runs produced bench_box's recorded hit sets. One four-arm round had a 13.87% baseline spread that inflated mark 4 to 1.0820 -- rerun clean, it is 1.0431. **Worth taking separately**: `__launch_bounds__` measured neutral (1.008-1.013), costs no registers, and makes a narrowed grid a spill rather than a silent 240 blocks, which today has no log line, counter or test. Proposed, source reverted |
| 2026-12-25 | after M7 | **Cross-architecture verification of the Bloom filter and L2 gate: RTX 4070 (`sm_89`, 36 MiB L2) wins 1.375-1.559x over packed, and RTX 3060 (`sm_86`, 3 MiB L2) falls back cleanly** (`measurements/20261222_filter_port/`, `measurements/20261212_bench_box/boxes.txt`). Three counterbalanced rounds of `wall_ab.sh` on a native-Linux RTX 4070 capped at 150 W (the exact hardware spec benchmarked on 2026-12-12): C172 **1.544x** (122.86 vs 79.57 s), C193 **1.559x** (127.21 vs 81.66 s), C217 **1.375x** (115.97 vs 84.40 s), 3 of 3 rounds each, ~0.1% spread, every hit hash exact; `bench_box.sh` gave 79.0 / 81.4 / 84.4 s (**1.60x / 1.67x / 1.48x** against the 12-12 baseline on the same 150 W 4070, and 0.76-0.90x of the uncapped 5070). Validates the 32 MiB L2 gate on Ada even on C217 (41.3 MiB working set in 36 MiB L2), and shows larger relative gains on lower-bandwidth / native-Linux cards than on the WSL2 5070. `make CUDA=89 gate-stage1` passed all 21 steps with 0 failures. On the RTX 3060 (3 MiB L2), `bench_box.sh` selected `packed` automatically with exact hit hashes (253.2 / 275.5 / 248.2 s, 0.23-0.30x of 5070), and `make CUDA=86 gate-stage1 STEPS="golden reference lanes wide nobound"` passed all 15 steps with 0 failures. **Register check (`cuobjdump -res-usage`)**: all 24 `k_trans_pp64` instances have `STACK:0 LOCAL:0` on `sm_86`, `sm_89` and `sm_120`; however **`k_filter_select` hits `REG:48` on `sm_89`** (vs `REG:35` on `sm_120`, `REG:39` on `sm_86`), silently dropping Ada from 6 blocks/SM (48 warps) to 5 blocks/SM (40 warps) -- making the proposed 1-line `__launch_bounds__(kThreads, 6)` an immediate Ada fix as well as a Blackwell guard. Also fixed `wall_ab.sh`'s hardcoded `cd /home/kylea/msieve-polyselect` to `cd "$(dirname "$0")/../.."` |
| 2026-12-25 | after M7 | **`__launch_bounds__(kThreads, 6)` on `k_filter_select`: applied and gated**, the change 20261225_bloom_ilp proposed and left reverted. Verified by cross-compiling before applying: `sm_120` is REG:35 either way, `sm_89` **REG:48 -> REG:40** and `sm_86` likewise, both with `STACK:0 LOCAL:0`, so no arch pays a spill for it. That matches the independent RTX 4070 run in the row above, which found the same REG:48 on real Ada hardware and called it an immediate fix -- the two differ only on `sm_86` (39 there against 48 from a cross-compiled scratch probe here; the hardware figure is the one to trust). Because 48 registers at 256 threads allows only 5 blocks an SM, every Ada and Ampere box has been running the cooperative grid a sixth narrower than it could, with no log line, counter or test to say so, and most Ada cards clear the 32 MiB L2 gate and so do take the filter (4090 72, 4080 64, 4070 36, 4060 Ti 32 exactly). `make gate-stage1` 0 failures, goldens unchanged, and the filter opened and ran every batch |
| 2026-12-25 | after M7 | **Transform item 4, step 1 shipped: a Hensel lift in place of `modinv64`, worth 1.24x of wall time on C217** (`measurements/20261225_transform_item4/`). `modinv_pp_mont` replaces `modinv64` plus its Montgomery conversion at both call sites, `trans_pp64_r64` and the short-q path, using the division-free seed verified on 12-19 and one Newton step, arranged so the result lands already in Montgomery form -- which is what makes it four `montmul64`s rather than five and keeps the Euclid saving. `montmul64_r` is not an added cost, the replaced sequence needing it too. Wall, five rounds over three windows, 30 runs, every hit set correct: **C217 1.2396x** (minima 1.2376), C193 1.0476x (1.0355), C172 1.0165x (1.0129); two estimators because contention is one-sided, agreeing within 1%, and one round slowed both arms on C217 to ~88 s against a 55-69 s norm. Device time 1.79x on C217's transform and 1.284x overall, against 1.037x and 1.025x on C172. **The spread is the useful finding, and it is amortization, not arithmetic**: splitting the traces by instance, `short<NR=0>` gains 1.84-2.25x where `short<NR=5>` gains 1.02-1.03x and `r64<NR=5>` 1.008x, because `r64` inverts once per special-q tile of many q through the batch trick while the short path inverts once per q group of at most three, and C217 runs the short path exclusively (54,330 launches, no `r64`). So the win grows with N, which is where stage 1 costs most -- and it is why this file's pre-measurement estimate of "a few per cent" was wrong, having sized the change against the `r64` tile, the C172 case only. Correctness: `gate-stage1` 0 failures on the Hensel arm and on the shipped default, same goldens, GPU/CPU reference identical on `c125_pp64` and both wide windows; the host probe matched the replaced sequence on 468,974 cases, and the two routines' one disagreement, `a = 0`, is unreachable behind `if (write_val == 0) return;` and the short path's `product ? ... : 0`. Registers identical on all 28 transform instances, so no occupancy confound. `PS_TRANS_HENSEL=0` restores the old arithmetic for a rerun |
| 2026-12-26 | after M7 | **Review of the two 12-25 changes, and the post-fix re-gate.** Every finding was checked against the code before acting, and three did not survive: `wall_ab.sh`'s `cd "$(dirname "$0")/../.."` was reported as landing in the wrong place and does not (ran it); a valueless `-DPS_TRANS_HENSEL` was reported as not compiling and does (GCC defines it as 1); and 8 blocks an SM was reported as reachable, which needs 32 registers or fewer on a kernel that uses 35, while on `sm_80` the attribute *gains* a block rather than costing one. What was real: **`__launch_bounds__(kThreads, 6)` is wrong on Turing**, where 6 x 256 exceeds `sm_75`'s 1024 threads an SM, so ptxas warns and **ignores the attribute**, leaving REG:47 -- the row above's "no arch pays a spill for it" was true only of the three arches it tested. Now `PS_FILTER_MIN_BLOCKS`, 4 below `sm_80` and 6 at or above it; all six arches then compile with no "out of range" warning and no stack frame. Its comment also dropped two overclaims: that the unconstrained kernel "spills visibly", which rested on `-Xptxas -v` and not on anything `REQ_NVCCFLAGS` sets, and that 48 warps is the hardware cap, false on `sm_80` and `sm_90` (2048 threads an SM, not 1536). `modinv_pp_mont` lost its `p_w` parameter, which sat next to `pp_w` as a second `uint32_t` Montgomery word differing only in modulus, so a caller that transposed the two would compile silently and return a wrong inverse; it derives `montmul32_w(p)` itself. The measurement's host probe now calls the shipped function instead of its own copy of the lift, so it cannot drift, and re-ran at the same 468,974 cases / 0 mismatches. `tests/gpu_idle.sh`'s `GPU_MEM_MAX` default went **3072 -> 4096 MiB**: this desktop's own floor is 3.0 GiB (dwm 1.46, VS Code 1.01, Firefox 0.51 GiB), up from the 2.2 GiB the old default assumed, so the gate was refusing an idle card. The user chose to keep 4096; the finding that a box with no desktop has a near-zero floor, and so wants a few hundred MiB instead, is recorded in the file's comment, along with the reason not to reach for `FORCE_GPU=1`, which skips the utilization check too. **Re-gate on the post-fix tree: `make gate-stage1`, 26 steps, 0 failures**, goldens unchanged (`ef7d7676615235c41caa228698940511`, 12739 polynomials), the cooperative filter opened and ran every batch, GPU/CPU reference identical on all five reference windows and both wide ones. Still open: nothing logs the cooperative grid's **achieved** blocks an SM, which is how the Ada 5-blocks loss hid for three days -- the `GPU:` line names the engine that opened, not how wide it ran |
| 2026-12-26 | after M7 | **Transform item 4, step 2 shipped: R^2 mod p^2 precomputed per p, worth 1.08x of wall time on C193** (`measurements/20261226_transform_r2/`). `begin_coefficient` computes `R^2 mod p^2` once a coefficient for the pp64 transforms, which turns `montmul64_r` -- a loop of `8 + clzll(p^2)` iterations, **21 to 35** over the p ranges stage 1 runs, plus three `montmul64`s -- into a load, and turns every `q.pp_lo % p^2` into one `montmul64` via `r1 = 2^64 mod p^2`. That division is 64-bit, which nvcc's inline fast path cannot take, so it compiled to the same 54-instruction subroutine call item 5 removed from the record step; it ran **twice per distinct q per p** in `trans_pp64_r64` (forward building the prefix product, backward peeling it off) and once in the short kernel. `s1_two64` leaves the pp64 path entirely, `r1` being the value it computed. Exactness for an unreduced `pp_lo` needs only `r1 < p^2`, since REDC lands below `2n` whenever the second factor is below `n` and `montmul64`'s one conditional subtraction removes that -- the property `s1_q_root_scaled` has used for `root_lo` since 12-19, and **not** the `p^2 < 2^62` bound an outside suggestion gave for it. Wall, five rounds over three windows, 30 runs, every hit set correct: **C193 1.0782x** (minima 1.0874, five rounds spanning 1%), C217 1.0549x (1.0472), C172 1.0115x (1.0115). **The ordering across N is not step 1's**, which is the useful finding: the Hensel lift paid most on C217 because only the short path leaves its inversion unamortized, where this pays most in the middle, because a wide window loses two divisions per p per tile (`pp_lo % p^2` and `s1_two64`) to a narrow one's one, and `r64` takes the first twice per distinct q to the short path's once. A decomposition by instance was not run, so that mechanism is consistent with the numbers rather than measured. **The register cost did not bite**: arm 1 is dearer on 6 of 24 pp64 instances on `sm_120`, worst `short<1,Wide,OnePlane,NR=0>` 40 -> 48, which drops that instance from 6 blocks an SM to 5 and is exactly what C217's window runs -- and C217 still gained 1.055x in all five rounds, confirming the 12-19 measurement that these kernels achieve 54-59% occupancy and so are not bounded by the block ceiling. `__launch_bounds__` was therefore not applied. sm_120 is the dearest of the six arches (sm_86 and sm_89 pay +2 on one instance; several arches have instances that get *cheaper*), so the A/B saw the worst case. No arch spills in either arm. Correctness: `gate-stage1` 26 steps 0 failures with goldens unchanged and GPU/CPU reference identical on `c125_pp64`; a host probe matched the shipped `s1_q_pp_mont` against `s1_q_pp` on **1,019,280 cases**, 891,870 of them wide and 382,230 through the `hi > 3` doubling ladder; `make test` 11/11 on both arms, with a poisoned return making exactly 1 test fail; and the host reference run end to end on the gate's own pp64 windows is byte-identical between arms. The pp32 transforms are deliberately untouched, their modulus arithmetic being 32-bit. `PS_TRANS_R2=0` restores the old arithmetic |
| 2026-12-26 | after M7 | **How each p group splits between composite and large-prime p** (`measurements/20261226_coprime_split/`), measured before writing any code for item 4's remaining steps, because 12-25 showed that sizing a transform change against the wrong path is wrong by an order of magnitude. `kAlwaysCoprime` cannot key on `p > 200000`: `factory.h` builds each p as either a product of small prime powers (every factor in [100, 5000]) or a large prime, and a composite p shares a factor with any q divisible by one of those however large p is, so only large primes can be proven coprime. Host only, via `--cpu-reference`, on bench_box's three windows. Large primes are **84.2% / 90.0% / 93.8%** of the single-root group on C172 / C193 / C217 and 68.8% / 81.9% / 89.8% of the five-root group, **growing with N** as the Hensel lift's win did; weighted by the 12-19 device-time shares that is about **93% of C217's transform time and 80% of C172's**. The 25-root group is **100% composite in all three**, which is forced rather than incidental -- a degree-5 polynomial has at most 5 roots mod a prime, so 25 roots needs a product -- and is negligible at 0.36% of entries. **The contiguous-prefix claim holds exactly**: `composite_after_boundary` is 0 in all nine groups, confirming empirically what `factory.cpp:279` implies by draining `kAlgoEnum` before `kAlgoPrime`, so the change is one index per group and two launches over the same arrays, with `trans.h`'s entry layout and `filter_bloom.cu`'s `record_tid` untouched. The suffix's smallest p clears `special_q_fb_max` by three orders of magnitude (2497447 against 200000 on the tightest window), and 379 of the 397 windows in this tree's logs have p_min above 200000 |
| 2026-12-26 | after M7 | **Transform item 4, step 3 shipped, and it is the small one: skipping `gcd(p, q)` for proven-coprime p is 1.022x on C217 and nothing elsewhere** (`measurements/20261226_transform_coprime/`). Only large-prime p can be proven coprime -- `factory.h` builds each p as either a product of small prime powers, every factor in [100, 5000], or a large prime, and a composite shares a factor with any q carrying one of its own however large p is -- and they are a contiguous suffix of each group, so `PpInfo::coprime_from` describes them with one index. The proof is `p_min > special_q_fb_max`, since `q_fb` is `fb_only` so every prime factor of every q is at most that ceiling. **Implemented as a runtime flag on one launch, not the `kAlwaysCoprime` template this plan proposed**: splitting each group into a composite and a prime launch would have roughly doubled the launch count, 54,330 to 109,000 on a C217 window -- an estimated 0.3 s against the 1.12 s the skip turned out to be worth there, though the decision was taken before that number existed -- and threads taking consecutive p means one warp a group diverges out of ~74,000. The cost of that choice is that only the gcd is skipped, the zero-product bookkeeping staying compiled in and never taken -- which costs **nothing**: all 24 pp64 instances have identical registers with the flag and without. Wall, five rounds, 30 runs, every hit set correct: **C217 1.0216x** (all five rounds in 1.0166-1.0262, never crossing 1), C193 1.0017x, C172 1.0060x with one round at 0.9837 -- so **only C217 is a result**, the other two sitting inside their own noise. C217 leading was the bar set before the numbers, from 93.8% coverage of its single-root group, and the mechanism is step 1's: a short-path tile holds at most three q so a per-p gcd is a visible share, where `r64` performs more gcds and buries each among a tile of many q whose records dominate. **Why this shipped where the 12-25 ILP batching did not**, at a comparable 1.02x of wall: that one spent all five registers of headroom on a cooperative kernel where exceeding the ceiling is silent, and this one costs no registers at all. Correctness: `gate-stage1` 26 steps 0 failures, and its `c125_pp64` step has p_min 27760-35253 against a `special_q_fb_max` of 5000, so the skip is live on the GPU while `HostBackend` passes `coprime_from = num_p` on purpose -- the gate therefore compares skipped gcds against computed ones on real data every run. `coprime_from` was checked against the composite counts from the 12-26 split probe, which used trial division, and matches exactly (146433, 16798, and the 25-root group disabling itself at 459 since 25 roots requires a composite). A `mixed` guard disables the skip if a composite ever follows a large prime, so a future change to the factory's order fails safe. **A test control had to be corrected and the reason is worth keeping**: a prime p dividing q does *not* distinguish the arms, because `p^2` divides `q^2`, which makes the skip compute 0 and write the same zero the gcd path writes; only a p sharing a factor without dividing does, which is exactly a composite. `PS_TRANS_COPRIME=0` disables it, and both arms compile byte-identical device SASS since the switch is on the host-side proof |
| 2026-12-27 | after M7 | **Plan item 4 (progression range `p_max_mult` x `kPScale`) decoupled and swept: `m48_s6.0` delivers 1.59x (C170) to 2.29-2.61x (C208) more deep-tail `e0` polys/hr and wins every finalist metric on both jobs (+3.2% / +13.3% top-10 window score)** (`measurements/20261227_pscale_sweep/`). Decoupled automatic offset-plane expansion from `kPScale` (`kMaxAutoAprogVals = 5` in `src/stage1/search.h`), added 64-bit `p_max * p_max_mult` clamp at `0x7fffffff` (`kMaxPMax`), exposed `p_scale`/`p_max_mult` on `SearchOptions` with `PS_STAGE1_P_SCALE`/`PS_STAGE1_P_MAX_MULT` compile overrides in `search.cpp` (byte-identical device SASS across all 9 arms), and logged `planes max` / multi-plane batch counts in `stage1.log`. Defaults remain 64 / 2.4 (`make test` 11/11 including new `check_progression_range_decouple`, `make gate-stage1 STEPS="golden caps reference"` 0 failures with unchanged goldens). Swept `p_max_mult in {64,48,32}` x `kPScale in {2.4,4.0,6.0}` on C170 (`a_d = 15120`, `q = 100M-150M`, 2.89M roots) and C208 (`a_d = 360360`, `q = 1.00e9-1.025e9`, 640k roots, plus a 3x combined `1.00e9-1.075e9` window on the four key arms), scoring C208 with both production `sopt` and Y1-free `PS_MULTI=1`, then running equal-Stage-1-time 32-seed `polyselect import` + `polyselect ropt` finalist checks on both jobs. **Results**: (1) lowering `p_max_mult` alone (`s = 2.4`) fails on C170 (1.99x raw hits/hr, flat 0.92-1.04x at `<= p1`, 0.84x at `<= p0.5`); (2) `m32_s6.0` gives huge C208 raw/e0 yield (2.61-2.85x production, 2.80x Y1-free) but hurts C170's deep tail (`<= p0.1` 0.73x) and C170 top-10 finalists (-1.8%) while flooding small-job `sopt` 5.4x; (3) **`m48_s6.0` is the clean sweet spot across both job sizes**, keeping record sizes near control (`1.12x` C208 Stage 1 time per `q` root, avoiding `m64_s6.0`'s `1.52x` Bloom fill bloat), keeping `p_min > 200,000` down to C157 so `coprime_from` stays live, and winning #1 on equal-Stage-1-time 32-seed finalists on **both** C170 (`top10` 169.7M vs 164.5M +3.2%, `med32` 148.3M vs 140.5M +5.5%, `top10` MurphyE `3.001e-8` vs `2.925e-8`) and C208 (`top1` 1.404B / `3.428e-9` vs 1.148B / `2.699e-9`, `top10` 1.166B vs 1.029B +13.3%, `med32` 0.998B vs 0.899B +11.0%, `top10` MurphyE `2.809e-9` vs `2.488e-9` +12.9%). On C208, Y1-free `sopt` (`PS_MULTI=1`) adds another ~12% to `m48_s6.0` (`1.91x -> 2.13x`) and cuts median `|lambda|` 2.4x. Defaults are left unchanged pending user decision / test sieve |
| 2026-12-30 | after M7 | **CLI & `polyselect-defaults.json` plumbing for `--p-scale` / `--p-max-mult` shipped (defaults still 64 / 2.4), and `m48_s6.0` validated by real GPU test sieving: +22.4% relations / −18.4% sieve time on C208** (`src/driver/{stage1_run.h,stage1_cmd.cpp,run_defaults.cpp}`, `measurements/20261230_pscale_testsieve/`). Added `--p-scale X (1..1000)` and `--p-max-mult M (1..1024)` across `stage1`, `run`, and positional `N`, plus optional per-tier `"p_scale"` and `"p_max_mult"` keys in `polyselect-defaults.json` (displayed in `--show-settings` only when non-msieve). Separated frozen legacy constants (`kMsievePScale = 2.4`, `kMsievePMaxMult = 64`) from mutable `kDefault*` in `src/stage1/search.h` with centralized validation helpers (`is_valid_p_scale`, `is_valid_p_max_mult`) so pre-existing runs lacking `"progression"` always restore `64 / 2.4` and non-msieve runs always record `"progression"` in `stage1/settings.json` even if defaults later move. Pinned `--p-max-mult 64 --p-scale 2.4` in `tests/gate_stage1.sh` (`golden_args` and the five named-kernel `reference` slices, with explicit `p_max` assertions so a default change cannot silently shift `c125_pp64` below 65536, plus a new `c157_prog48` GPU-vs-CPU reference slice at `48 / 6.0`) and in `tools/bench_box.sh`. **Multi-coefficient equal-Stage-1-time test sieve (`~/code/cuda-sieve/bench/testsieve.sh`, fixed siever parameters, no `--auto` per arm)**: on **C208** (2 coeffs `360360, 720720`, `q = 1.00e9-1.05e9`, 302.9 s equal Stage 1, 64 seeds), `m48_s6.0` wins 64-seed breadth by +7.4% `top5` / +7.5% `top10` and final winner by +22.8% window / +19.8% MurphyE (`1.517B / 3.615e-9` vs `1.236B / 3.017e-9`), and **sieves +22.4% more relations over `[80M, 500M)`** (`7.92e8` vs `6.47e8`, winning 5/5 `q` points by +16.0% to +26.8%, cutting 400M-relation time from **10.03 to 8.18 GPU days**, −18.4%, at identical ~72 ms/pair cost); on **C170** (4 coeffs `15120..60480`, `q = 100M-140M`, 169.6 s equal Stage 1, 65 seeds), `m48_s6.0` wins 65-seed breadth by +6.8% `top5` / +6.7% `top10`, final winner by +4.4% window / +5.5% MurphyE (`203.70M / 3.667e-8` vs `195.10M / 3.475e-8`), and sieves **+0.6% more relations** over `[25M, 105M)` (`8.16e7` vs `8.11e7`, 4/5 `q` points, zero rational-side norm degradation despite 18x smaller `Y1`). Defaults remain `64 / 2.4`; enabling `48 / 6.0` on a tier in `polyselect-defaults.json` should scale `num_polys` (~2x for ~1.7x faster Stage 1 at equal/better quality) or pair with M8 early stopping |
| 2026-12-30 | after M7 | **`--depth-gap` dynamic depth cutoff + `polyselect-defaults.json` retuned across all tiers** (`src/driver/{pipeline.h,pipeline_cmd.cpp,run_defaults.cpp}`, `src/score/scorer.{h,cpp}`, `polyselect-defaults.json`, `tests/number_run.sh`, `measurements/20261230_depth_gap/`). Three GPU/CPU validation checks drove the retune: (1) **`murphy_rerank` at `C149–C214`** (20 saved depth pools across `C149, C164, C177, C208, C214`): **20/20 matched `4096` byte-for-byte at `256`** (`2.0–2.2 s/seed` vs `26–27 s/seed`, ~12.5x faster; combined 30/30 across `C104–C214`); (2) **`m48_s6.0` on `C137`** (`depth_seeds=0, murphy_rerank=256`): Stage 1 fell `35.1 -> 10.5 s` (3.3x) at 30k target and `18.3 s` (1.9x, still faster end-to-end `136.8 vs 145.2 s`) at 60k target while winning best window/MurphyE `+4.0%/+4.5%`; (3) **funnel width & depth gap across 24 runs (`C134–C214`)**: `depth` gave `+0.00%` in 8/8 runs below `C170`, but beat breadth in 7/16 runs at `C170+` (up to `+5.5%`, max single-seed lift `+11.63%`, with `as2664` collapsing from 50 to 13 eligible families once rank #6 jumped `+10.89%`); extra depth on `C208 #17–19` and `C214 #17–22` confirmed `−10..12%` below live best sits at the physical edge (`c214 #20` jumped `+9.42%` from `−10.2%` to `−1.7%`); `0/4` runs had any `e0 > 500` reach `e50 <= 100`, and 90.2% of top-16 breadth seeds came from `e50 <= 100`. Added optional `--depth-gap G` in `[0,1)` (omitted from `settings.json` when 0; refused with `--depth-seeds 0`, while CLI `--depth-seeds 0` suppresses tier and saved-run inheritance so overrides work and resumes fail with exit 1): runs depth in deterministic waves of 2 (identical across `--workers 1` and `2`), keeps GPU sessions open across waves, shares `score_args()` with `score()`, updates `live_best` and `screen_leader_` after every wave via `score_polys(..., nullptr)` rounded to `%.6e`, keeps a fixed initial progress denominator, and records `depth_gate` in `summary.json` and `status.json`. Updated `polyselect-defaults.json` to 8 tiers preserving every existing `coeff_mult` boundary (`<=144/158/164/172/186/200/210/220`): `p_max_mult 48 / p_scale 6.0` on all tiers (`num_polys` 50k..4M), `depth_seeds 0` through `C164`, gap-gated `depth_seeds 24/32/48` (`depth_gap 0.11/0.12`) from `C165+`, and `murphy_rerank 256` (`512` on `C201+`); relaxed `--show-settings`'s `Measured reference:` label to `Reference:`. Verified: `make test` 11/11, `tests/number_run.sh` (including `--depth-gap` bounds/pruning/resume/`summary.json`/wave-counters/`--workers 1 vs 2` parity and all 8 tier previews), `crash_run.sh` 65/65, `crash_driver.sh` 74/74, `shellcheck` clean |

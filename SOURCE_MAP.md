# Source map: what to port from msieve-s

Paths are relative to `/home/kylea/msieve-s` unless absolute. Line counts are as of
2026-11-09. Check them against the code before relying on them, because msieve-s is still
changing.

## 1. The production pipeline today

The user runs stage 1 as `./msieve -np1 -nps "min_coeff=… max_coeff=… collengine=gerbicz …"`,
which writes `msieve.dat.ms`. In this fork `-nps` skips msieve's own size optimization:
`gnfs/poly/stage2/stage2.c:234-248` runs `pol_expand` and then writes the raw polynomial
and returns. `optimize_initial` and everything after it is dead code. The only filter
into `.ms` is `pol_expand`'s `|c_{d-2}|` bound (stage1_norm).

Stage 2/3 is `nfs_optimize.sh --gpu …`, which calls `scripts/gpu_pipeline.py`. The
settings below are production, from `stage23_gpu/runs/20261103_new_jobs/c194/settings.json`.
`--params`, `-lattice` and `-qband` are not constants: each job takes them from its
sieve profile (see after the table).

Every row is passed through `normalize_row` (`stage23_bench/tools/final_scoring.py:18`)
before scoring (`gpu_pipeline.py:727`, and again at `:797` in final validation). It
divides the content out of the algebraic coefficients and records it as
`source_content`. Dedupe therefore works on the content-free polynomial plus skew, and
`finalists.poly` prints `source_content`.

| # | step | what it does | tool |
|---|---|---|---|
| 1 | raw | Dedupe by CADO-format text, keeping the first occurrence in input order. One n only. | python + sqlite |
| 2 | sopt_e0 | `s23_sopt -sopteffort 0 -t 8 -dev 0 -slice 10` on every unique poly. Prints each pair with CADO's expected stats. | s23_sopt (+CADO) |
| 3 | index_e0 | sqlite index `ORDER BY expe, id`, where expe is exp_E **parsed from text, 2 decimals** and id is input order. | python |
| 4 | select_inputs | The top `extract`=1000 by (exp_E, input order). | python |
| 5 | resopt | `s23_sopt -sopteffort 50` on those 1000. Its input is each poly's **raw** stage 1 text (the `raw` column, `gpu_pipeline.py:479`), not its e0 output. | s23_sopt |
| 6 | seeds | Sort the resopt output by (exp_E 2-dec, `polyfmt.msieve_ms_line()` text) (`gpu_pipeline.py:492`) and take the top `seeds`=300. The line is rebuilt from the resopt output as `c5 … c0 Y1 Y0 proj exp_E 0`, with proj and exp_E `%.2f`. It is compared as a Python string in byte order, so signed numbers compare as text, not numerically. For each seed, add content-derived seeds `_dN` (`stage23_bench/tools/content_seeds.py`): f' = (f + (u0 x + v0) g)/d. | python |
| 7 | breadth | Per seed: `s23_ropt -poly S -search -budget 3 -maxcells 2e11 -aw 1.3 -rerank 4096 -top 3 -refine 200 -maxlines 1000 -umax 20000 -launch 30 -t 2 -refine-gpu -pool-out …`, 2 workers, batch size 16. `-refine 200` is `keep`: each search exports 200 polys, but only the first `score_top`=32 per search are scored (`gpu_pipeline.py:720`). C188 ran 317 breadth searches (300 seeds plus 17 `_dN`). | s23_ropt (+CADO alpha) |
| 8 | score breadth | `cado_murphy -t 8 -K 4000 -Keval 16000 -Bf -Bg -area (from job params) -lattice … -qband … -nlat 32 -npts 2048 -latseed 0`. Lattice and qband are per job: C194 used `-lattice 17,32768 -qband 80e6,450e6,7`; C188 used `--params job:32,33,15,50000000 -lattice 15,16384 -qband 50000000,230000000,7`. | cado_murphy (CADO) |
| 9 | depth | The best search of each of the top `depth_seeds`=16 distinct parent families, rerun with `-maxcells 6e12`, then scored as in 8. | s23_ropt, cado_murphy |
| 10 | murphy | For the top `murphy_seeds`=4 families: replay the saved proxy pool (`-pool-in`) with `-murphy -Bf -Bg -area -murphy-points 16000 -murphy-eval-points 64000 -maxeval 384 -murphy-gpu`. Exit code 3 means some MurphyE cells failed and the rest were exported (`s23_ropt.cu:1680`, `ropt_batch.h:162`). Production runs batched and accepts 0 and 3 (`gpu_pipeline.py:584`, `:595`). The unbatched path also accepts 1 (`:694`), which only older frozen builds return for a partial result. The port has no exit 3 (see the plan's M3, "Partial MurphyE"). | s23_ropt |
| 11 | final | Finalists are the top `finalists`=32 unique rows of breadth plus depth, plus **every** murphy row. Murphy rows skip intermediate scoring (`gpu_pipeline.py:844-855`). Skew proposals with standard and job Murphy (`final_*_proposals`) are scored with lattice and qband switched off (`:805`). The final score then runs over the union of declared rows and proposals (348 rows on C188): `-K 16000 -Keval 256000 -nlat 256 -npts 4096 -latseed 2 -useskew`. | cado_murphy |
| 12 | export | Exact resultant check, then `best.poly`, `finalists.poly`, `summary.json`, `report.txt`. | python |

`--params job:lpbr,lpba,I,qmin` sets Bf, Bg and the area
(`stage23_bench/tools/score_polys.py:76`, `derived`). The run directories record the
`lattice` and `qband` values in `stage23_bench/data/gpu_pipeline/*.json` and `sieve_profiles.json`.

**Quantization and tie order (the `legacy-v1` policy must reproduce all of it).** Every
ranking uses values parsed back from text:

| value | printed by | format | ranked at |
|---|---|---|---|
| exp_E (e0 and resopt) | CADO `cado_poly_fprintf_stats` | `%.2f` | `gpu_pipeline.py` `index_sopt` (sqlite `expe REAL`), `:492` |
| lattice band score | `cado_murphy.cpp:479` | `%.6e` | `gpu_pipeline.py:755` (`score()`), then `leading_searches`, finalists |
| MurphyE | `cado_murphy.cpp:479` | `%.6e` | the same, when not in lattice mode |
| skew (score output) | `cado_murphy.cpp:479` | `%.17g` | read back as the configuration's skew |
| skew (polynomial text) | Python `str(float)` in `cado_poly_text` (`polyfmt.py:204`) | shortest round-trip string; integers print as `1234.0`, exponent notation from 1e16 | dedupe key, pool files fed to `cado_murphy`, `best.poly`, `finalists.poly` |
| finalist score | `gpu_pipeline.py:873` (`finalists.poly` header) | `%.12g` | reported only |
| rel(q) per q point | `cado_murphy.cpp:479` | `%.4f` | reported only |

A byte-identical `best.poly` needs a formatter that reproduces Python's float `repr`
exactly. Neither `%.17g` nor bare `std::to_chars` does.

- Step 4 breaks exp_E ties by input order (sqlite `ORDER BY expe, id`). Streaming
  changes input order, which is why `canonical-v1` exists.
- Step 6 breaks ties by `msieve_ms_line()` text rebuilt from the resopt output (not the
  stage 1 `.ms` text), compared in byte order.
- `score()` sorts with Python's stable sort on `-score`, so equal scores keep insertion
  order.
- `unique_rows` deduplicates by `cado_poly_text` of the normalized (content-free) row,
  which includes skew when present. Final validation deliberately keeps the same
  polynomial at different skews as separate configurations.
- **Import is one parser.** `-nps` writes multiline `n:`/`c5:`…/`Y1:`/`Y0:` blocks, the same
  key-value format as CADO raw polynomials, and one parser reads both. The step 1 dedupe
  key orders the fields as n, Y0, Y1, c0…c5.

Ported in M4 (2026-11-12) to `src/driver/`:
- Steps 1–3 are `polyselect import`. It keeps the e0 ranking as a list, with no sqlite
  index and no sorted copies.
- Steps 4–12 are `polyselect ropt`.
- `gpu_pipeline.py`'s readers and row rules, and `polyfmt.py`, `final_scoring.py`'s
  `normalize_row` and `score_polys.py`'s `score_bounds`/`scored_skew`, are
  `pyformats.h`. `content_seeds.py` is `content_seeds.h`.
- Every compared output keeps the reference's file name in the run directory. See the
  plan's M4 work plan.

Joined in M6 (2026-11-14): `polyselect run` (`src/driver/run_cmd.cpp`) runs msieve's
stage 1 (M5), then steps 1–3 unit by unit (`stream_e0.h`: the import's parsing, dedupe
and sopt e0; after stage 1 by default, or with `--stream` beside it), and steps 4–12
unchanged, under `canonical-v1`. That is the reference's whole sequence without its
hand-off through `msieve.dat.ms`.

## 2. CADO calls on the production path (all must go)

| where | call | role | replacement |
|---|---|---|---|
| `stage23_gpu/tools/cado_io.c` (228 lines) | `cado_poly_*`, `mpz_poly_*` | read and print polynomials | own I/O |
| `cio_print_pair` (`cado_io.c:203-224`) | `cado_poly_compute_expected_stats`, `cado_poly_fprintf_stats` | **exp_E, lognorm, alpha, proj, real roots for every e0 poly. exp_E is the seed key.** | own expected stats, matching exactly |
| `s23_sopt.cu:530` | `cio_cado_sopt` (CADO `size_optimization`) | fallback for `SOPT_FAIL` (4 polys in 2.7M across C188/C180), and for everything if `host_log` doesn't match | own exact host sopt |
| `s23_ropt.cu:1428` → `rs_exact_cell` → `include/rhost.h:93` | `cio_alpha_rot` (CADO `get_alpha`, content divided out) | rerank of 4096 candidates. The direct call at `:1425` runs only under the experimental `-alpha-screen`. | own alpha (affine+proj, B = 2000) |
| ropt GPU refine/MurphyE host fallbacks | via `cio_alpha_rot`, `murphy_rank.cpp` | exact recheck when GPU arithmetic bails | own host alpha and MurphyE |
| `stage23_gpu/tools/murphy_rank.cpp` (161 lines) | `get_alpha`, `polyselect_norms`, `MurphyE` | host MurphyE for ropt's murphy phase | own |
| `stage23_bench/tools/cado_murphy.cpp` (540) + `murphy_search.h` (336) + `murphy_quadrature.h` | `MurphyE`, `get_alpha`, `dickman_rho` | every score step (8, 9, 11), including the `-lattice` band model | own; `murphy_rho.h` exists |
| `stage23_gpu/tools/cado_io.h` | `cio_alpha_bound` | `get_alpha_bound()` = 2000 | constant |

`cio_sopt_skew` is only a wrapper around our own `include/sopt_skew.h` (CADO's
`sopt_get_skewness` reproduced in doubles), so it is not a CADO dependency.
Reference-only uses (`-compare`, `test_*` against CADO) stay in msieve-s.

## 3. Stage 2/3 code to port: `stage23_gpu/`

The device code is `__host__ __device__` templates in `include/*.h`, so host tests run
the same source the GPU runs. Keep that property.

**sopt (`tools/s23_sopt.cu`, 617 lines: batching, slicing, OpenMP, output):**
`sopt.h` 718, `sopt_lll.h` 113, `sopt_math.h` 18, `sopt_skew.h` 13 (here the skew is at
least 1: below |f_d| CADO's sopt aborts), `lll_exact.h` 200
(GPL-derived from CADO's `lll.c`, so not ported: replaced by `src/sopt/lll_integral.h`),
`mpint.h` 447 (fixed-width `Int<LL>`; the LLL uses this project's `src/sopt/szint.h`
instead), `host_log.h` 426 + `tools/host_log_check.h` 119,
`dpoly.h` 194, `norms.h` 135, `alpha_proj.h` 270 (CADO projective alpha, Hanrot
`special_val0`, Bareiss discriminant), `hd.h` 30, `gmp_bridge.h` 29.
Diagnostics only: `tools/sopt_trace.h`.

**ropt (`tools/s23_ropt.cu`, 1719 long lines, 87 KB):**
- Production path: `rseed.h` 32, `rsize.h` 541, `rblock.h` 96, `rsegment.h` 81,
  `rpool.h` 83, `rhost.h` 97, `rprimes.h` 21, `rsieve.h` 342, `murphy_rho.h` 219,
  `tools/rsieve_cuda.h` 210, `tools/murphy_cuda.h` 189, `tools/murphy_cell.h` 42,
  `tools/ropt_batch.h` 163 (batched jobs and the event protocol), `tools/ropt_profile.h` 18,
  `tools/murphy_rank.h` 52 (the interface to `murphy_rank.cpp`, which §2 replaces).
- **Keep the `rscreen` code that full refinement uses.** `-refine-gpu` (production) runs
  through `rs_screen_gpu(..., final_refine=true)` in `tools/rscreen_cuda.h` (243) and
  `include/rscreen.h` (78). Only the `-alpha-screen` option is experimental.
- Leave behind (experimental): `rclass.h` 125, `rclass_rank.h` 260, `rscan.h` 250,
  `rtrace.h` 40, and the residue, classes, u-scan, trace-cell, alpha-screen and plan
  branches of `s23_ropt.cu`. Its includes are at `s23_ropt.cu:153-188`.
- Ported in M3 (2026-11-10) to `src/ropt/`: `rsieve.h` (with `rprimes.h` and
  `rseed.h`), `rblock.h` (with `rsegment.h`, without the strided variant), `rsize.h`
  (its default searches only: no `-exactskew`/`-oldsearch` switches), `rscreen.h`,
  `rhost.{h,cpp}` (with `rpool.h`), `murphy_refine.{h,cpp}` (`murphy_rank.cpp` and
  `murphy_search.h`'s search, on M1's alpha and integral), `murphy_cell.h`, `ropt.{h,cpp}`
  (`ropt_job`'s search mode) and `ropt_gpu.cu` (the sieve kernels, `rscreen_cuda.h`,
  `murphy_cuda.h`); `ropt_batch.h` became `polyselect ropt-search -batch`, without the
  event protocol (the M4 driver calls the job directly). `murphy_rho.h` is M1's
  `score/rho.h` (the same code). Tests: `test_rsieve`, `test_rselect`, `test_rscreen` and
  `test_murphy_cell` are `tests/test_ropt.cpp`.

**Tests worth porting with the code:**
`tests/test_mpint.cpp`, `test_lll.cpp` (cases from `tests/gen_cases.py`), `test_rsieve.cpp`,
`test_rselect.cpp`, `test_host_log*.cpp/.cu`, `test_murphy_rho.cpp`,
`test_murphy_integral.cpp`, `test_murphy_cell.cpp`, `test_murphy_cuda.cu`,
`test_device.cu`, and `make test-rsieve-gpu`. The CADO references in them become golden
files.

## 4. Stage 1 code to port: msieve

On the production path:
- `gnfs/poly/stage1/stage1.c` 670, `stage1.h` 300 (`poly_search_t`, with a
  `stage1_callback_t` interface that is the natural seam), `stage1_roots.c` 687,
  `stage1_sieve_gpu.c` 2255, `stage1_core_gpu/stage1_core.cu` 716, `cuda_intrinsics.h`
  359, `cpu_intrinsics.h` 163.
  - `stage1_sieve_gpu.c` makes about 58 driver-API calls to 23 distinct functions,
    including the deprecated `cuFuncSetBlockShape` and `cuLaunchGridAsync`.
  - It only builds the engine library names: `cub/sort_engine.so` at :1668 and
    `cub/collision_engine.so` at :1767, overridable with `colllib=`. The `dlopen`/`dlsym`
    itself is in `common/util.c:541-576`.
  - It loads `stage1_core.ptx` at :1825-1892, relative to the working directory.
- `cub/collision_engine.cu` 1164 + `collision_engine.h` 73 + `collision_bucket.h` 40 (the
  Gerbicz engine; `collengine=gerbicz`).
- **A capacity drop to fix in the port:** `stage1_sieve_gpu.c:699-704` counts
  found-array saturation (`found_saturated_batches`, printed by `collstats=1`). It then
  clamps to `FOUND_ARRAY_SIZE - 1` and drops the rest. In May the measured headroom on
  the engine's caps was 380–850×, so it probably never fires. It still needs detection
  and replay, tested with tiny capacities.
- `pol_expand` in `gnfs/poly/stage2/stage2.c`, and the parameter tables in
  `gnfs/poly/poly_param.c` 210. Pieces of `poly.c` 225, `polyutil.c` 224 and
  `poly_skew.c` 519 as needed.
- msieve infrastructure, to replace rather than port: `msieve_obj` flags and logging,
  `common/cuda_xface.c` 216, `common/thread.c` 625, `common/util.c:541-576` (engine
  `dlopen`), savefile. Stage 1 is mostly GMP. Its msieve arithmetic is four single-word
  modular helpers used in `stage1_roots.c` (`mp_modmul_1`, `mp_modinv_1`, `mp_expo_1`,
  `mp_modsub_1`) plus one `mp_t` in `cpu_intrinsics.h:133`.
- Audit controls for fixed-work parity: `stage1_audit.h` (`stage1_provenance=`,
  `stage1_qmin=`, `stage1_qmax=`, `stage1_aprog=`), `stage1_audit_sha256.h`,
  `stage23_bench/tools/stage1_provenance.py`.

Leave behind: `stage1_sieve_cpu.c`, `cub/sort_engine.cu` (the parity reference),
msieve stage 2 (`optimize*.c`, `root_sieve*.c`), and everything outside `gnfs/poly`.

Ported in M5 (2026-11-13) to `src/stage1/`:
- `common/prime_sieve.c` is `prime_sieve.h`; `gnfs/ffpoly.c`'s `poly_get_zeros` (and the
  four `mp_*_1` helpers, `mp_modsqrt_1`, `mp_legendre_1`) are `ffroots.h` and `arith.h`.
- `stage1_roots.c` is `factory.h`; `stage1.c`, `poly_param.c`'s degree 5 norm and
  `stage2.c`'s `pol_expand` are `coeff.h`; `stage1_sieve_gpu.c`'s
  `sieve_lattice_gpu_core`, `sieve_specialq`, `handle_special_q_batch` and
  `check_found_array` are `search.h` and `stage1_gpu.cu`.
- `stage1_core.cu`'s three transform kernels and `cuda_intrinsics.h` are `trans.h`;
  `cub/collision_engine.cu` is in `stage1_gpu.cu`, with the capacity handling of the
  plan's M5. The final kernels of the sort path are not ported.
- `poly_skew.c`'s argument handling is `polyselect stage1`'s options
  (`src/driver/stage1_cmd.cpp`); the audit controls `stage1_qmin=`, `stage1_qmax=` and
  `stage1_aprog=` are `--qmin`, `--qmax` and `--aprog`.
- Changed in M7 (2026-11-14), the hits unchanged: msieve runs one batch at a time and
  reads the engine's counts back one wait at a time. Here a coefficient's batches run on
  lanes (two by default; batch i on lane i mod lanes), each with its own stream,
  buffers and thread, while the coefficient's thread makes the next batches and checks
  the hits in batch order (`search_coefficient`). The engine's last three waits (the
  found count, the end event, the hits) are one, which also carries the arena path's
  match count: the arena hits are emitted before the host has seen it, the emit kernel
  stopping on the device if the arena overflowed, and the scan path then emits them.
- Changed in M9 (2026-11-15), the hits unchanged: the engine after the filter is this
  project's, the packed slots (`measurements/20261115_option_b/`; 14.8% off a C194
  slice's bound). msieve-s's bucket slot held the key, and after the filter it sorted
  and deduplicated the surviving keys, hashed them again, rescanned all n entries
  (`count_and_store_matched_values_kernel`, or the count and scatter kernels of the scan
  path) to collect their values into a match arena, and emitted from it. Here the bucket
  is the top 14 bits of a bijection h of the key, and the slot holds h's low bits with
  the entry's index above them. The survivors are sorted by (bucket, those bits) and
  emitted directly: q and p from the entry's position (a per-coefficient table of each
  entry's p), the key from the root array. The transform no longer writes the values
  (`trans.h`'s `kValues`, which the host reference keeps; without them pp32_r64's
  scratch moves from the value array to the root array). Gone: the dedup, the
  secondary hash, the rescan, the match arena, the value buffer and its replays, and a
  wait per batch (three remain). msieve's dedup and matched counters are counted by the
  emit, with the same meaning.

Kernel history worth reading before touching stage 1:
- `POLYSELECT_OPTIMIZATION_NOTES.md`: the kernel table at coeff 420 (trans 37%,
  scatter_roots and filter next).
- The memory entry `project_gerbicz_bench_status.md`: every retired optimization line,
  and why.

## 5. Golden fixtures

Frozen 2026-11-09 (`tools/freeze_fixtures.py`; layout and provenance in
`fixtures/README.md`, `fixtures/large/README.md` and `fixtures/reference_env.json`).
Small ones are committed under `fixtures/`. The run directories are mirrored into
`fixtures/large/` (gitignored; `MANIFEST` and `SOURCES.tsv` committed; files of 64 MiB
or more are hard links to the msieve-s files). `make check-fixtures` verifies them.
All three runs used the same frozen s23_sopt, s23_ropt and cado_murphy, and those are
byte-identical to the current msieve-s build outputs.

| fixture | here | source | use |
|---|---|---|---|
| c146 sopt acceptance: 13,000 e0 references, 3,000 e50 (`top` set) | `fixtures/c146/` | `stage23_bench/data/c146/sopt_sample.tsv.gz` (2.3 MB); `stage23_gpu/Makefile:230-246`, `stage23_bench/tools/sopt_compare.py` | M2 |
| root-sieve polys | `fixtures/rsieve/` | `RSIEVE_POLYS` in `stage23_gpu/Makefile:61`: c146/c161/c204/c168 winners and the c168 content seeds s0051/s0068 | M1, M3 |
| C188 full run | `fixtures/large/c188/` | `stage23_gpu/runs/20261106_new_jobs/c188/`: `inputs/source.raw` 718 MB, `preprocess/msieve.dat.deduped.ms` 686 MB, `preprocess/cado_sopt_unsorted.txt` 1.7 GB, `pipeline/`, `seeds/`, `breadth/`, `depth/`, `murphy/`, `scores/`, `results/` | M1–M4 |
| C194 full run | `fixtures/large/c194/` | `stage23_gpu/runs/20261103_new_jobs/c194/` (same layout) | M3, M4 |
| C180 run | `fixtures/large/c180/` | `stage23_gpu/runs/20261106_new_jobs/c180/` (fallback poly 1040095) | M2 |
| sopt fallback polys | `fixtures/sopt_fallback/` | C188 deduped input indices 423956, 816790 and 829261; C180 index 1040095, 0-based in s23_sopt's input order (`total` starts at 0). Each has its raw record and its e0 output pair; the freeze checks the echoed input against the record. | M2 |
| stage 1 coeff 420 (C157 test number, deg 5) | `fixtures/stage1/`, raw run in `fixtures/large/stage1_c157_420/` | Regenerated 2026-11-09 with current msieve-s: 12,739 records (11,805 distinct), md5 `ef7d7676615235c41caa228698940511`, **identical to the May fingerprint**. Canonical form: blank-line-separated records sorted bytewise, each followed by one newline. N from `git show 3e8ee4e:worktodo.ini` (2026-05-26, the Gerbicz engine commit) = `1644061684274690124286767583350561442368249170888538754522083737301227220933982770673388315052923055029604368272393930492824942994791875344456870684687976039`. To rerun: put N in `worktodo.ini` in the work directory, because `-nps` takes a following command-line N as its own argument string. | M5 |
| stage 1 C194 slices, a_d = 60060 | `fixtures/stage1/c194_60060_q1e8.*` and `c194_60060_q1e6_aprog2.*`, raw runs in `fixtures/large/stage1_c194_*` | Made 2026-11-13 by `tools/stage1_golden.sh` with the same msieve-s build as the coeff 420 golden, bounded by its audit controls: special-q 1e8–1.1e8 (631 records, md5 `1b844cba5d106fcd868cdfeceab47690`), and 1e6–3e6 with `stage1_aprog=2` (314 records, md5 `feffb0c33d251a85fe3ab7f517a4689e`). N is the C194 run's | M5 |
| exact alpha/exp_E/MurphyE dump | `fixtures/numeric/`, made by `tools/reference/` | `ref_dump`, CADO-linked and outside the build and test path, prints `%a` hex doubles: per polynomial, skews, lognorms, alpha (f, g, projective at B = 2000 and 100, affine), `expected_growth`, `expected_alpha`, rotation gain, exp_E and CADO `MurphyE` at K = 1000/4000/16000/256000; plus `dickman_rho` and `expected_alpha` grids. Samples: 1,001 C188 e0 pairs (every 1563rd, with their printed stats lines), the four fallback polys, and the C188 and C194 final-validation rows at their declared skews. `verify_dumps.py` ties the dumps to the goldens: all 1,001 stats lines (`%.3f` skew, `%.2f` lognorm/exp_E/alpha/proj, real roots) and all 691 final rows' `MurphyE` (`%.6e`, K = 256000, against `scores/final.tsv`) reproduce exactly | M1 |
| test sieve results | (not copied) | `stage23_bench/data/*/testsieve_*`, `stage23_bench/tools/pair_testsieve.py` | M7 quality checks |

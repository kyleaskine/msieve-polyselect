# Fixtures

Golden files from msieve-s, the parity reference. `fixtures/reference_env.json`
records the environment they came from: msieve-s revision and diff, executable hashes
and build records, the CADO build, compilers, glibc, GMP, the CUDA driver, and the
golden runs' commands. Bit-exactness is defined against that environment.

Regenerate the record with `python3 -I tools/reference_env.py > fixtures/reference_env.json`.
Refreeze with `python3 -I tools/freeze_fixtures.py`; reruns leave identical files alone.

## Three audit files lost with msieve-s's run directories (2027-01-01)

`msieve-s/stage23_gpu/runs/` was deleted to free 80 GB. Eighteen of `SOURCES.tsv`'s 6,579
entries are `method: link` rather than `copy`, because each is 0.5-2.4 GB -- but **`link`
means a hard link, so fifteen of them survived the deletion**: the data lives on as long as
one name does, and `fixtures/large/` holds the other name. Only the three
`*/sopt_audit/sopt/e0_unsorted.txt` were *symbolic* links, and those three are gone.

**Nothing reads them.** No test, gate, tool or Makefile target refers to `e0_unsorted.txt`;
they were in `MANIFEST` and nowhere else, which is why `check-fixtures` was the only thing
that noticed. The three `MANIFEST` lines and the three dangling links have been removed, so
`check-fixtures` passes again (6,576 files) and `SOURCES.tsv` keeps the record of what they
were. The three reference jobs' actual inputs -- `inputs/source.raw`,
`preprocess/{msieve.dat.deduped.ms,cado_sopt_unsorted.txt,cado_sopt_output.txt,cado_results_sorted.ms}`
for c180, c188 and c194, about 14 GB of hard links -- are all present, so **`gate-sopt`'s
`e0` step and `gate-driver` still run**, as do every other gate and the host suite.

A caution for anyone freeing space here again: `du -sh` counts a hard-linked file once per
tree it appears in, so the 80 GB that `stage23_gpu/runs/` reported included roughly 14 GB
that `fixtures/large/` also held and that was never going to be freed. The real gain was
about 68 GB, which is what `df` showed. Check `SOURCES.tsv`'s method column, and
`find fixtures/large -type l`, before deleting a tree the fixtures were frozen from.

## Committed

| path | what | source | gate |
|---|---|---|---|
| `c146/sopt_sample.tsv.gz`, `c146/n.txt` | sopt acceptance: 13,000 raw polys (10,000 `random`, 3,000 `top`) with effort-0 references, plus effort-50 references for the `top` set | `stage23_bench/data/c146/` | M2 |
| `rsieve/` | the root-sieve test polys (`RSIEVE_POLYS` in `stage23_gpu/Makefile`), same relative paths as under `stage23_bench/data/` | `stage23_bench/data/` | M1, M3 |
| `sopt_fallback/<run>_<index>.raw.poly` | the four polys s23_sopt sent to CADO ("port flagged it"); the record at that 0-based index of the run's `msieve.dat.deduped.ms` | C188 and C180 runs | M2 |
| `sopt_fallback/<run>_<index>.sopt_e0.txt` | their effort-0 output pairs as printed in `cado_sopt_unsorted.txt` (the raw input echoed, then CADO's result and stats) | C188 and C180 runs | M2 |
| `stage1/c157_420.canonical.ms.gz`, `stage1/c157_420.json` | GPU stage 1 hit set for a_d = 420 of the C157 test number, canonically sorted (a multiset: 12,739 records, 11,805 distinct), and its provenance. `tools/stage1_canonical.py` is the reference canonicalization | regenerated 2026-11-09 with current msieve-s; equals the May 2026 fingerprint | M5 |
| `stage1/c194_60060_q1e8.*`, `stage1/c194_60060_q1e6_aprog2.*` | bounded C194 slices for a_d = 60060, made by `tools/stage1_golden.sh` with msieve-s's audit controls: special-q 1e8–1.1e8 (631 records, 623 distinct; the pp64_r64 kernel), and special-q 1e6–3e6 with two offsets per progression (`stage1_aprog=2`; 314 records, 309 distinct). The JSON records the command, the msieve-s hashes and the run's collision stats | generated 2026-11-13 with current msieve-s | M5 |
| `numeric/*.dump.tsv` and their inputs | CADO reference values as `%a` hex doubles: per-polynomial skews, lognorms, alphas, rotation-gain terms, exp_E and MurphyE; `dickman_rho` and `expected_alpha` grids. Column meanings are in `tools/reference/ref_dump.cpp` | `tools/reference/` (`make -C tools/reference dumps`) | M1 |
| `numeric/missed-quarter-rotation.poly` | Synthetic quintic with roots on opposite sides of 1/4. The upper root adds rotation 1/2 and gives effort-0 exp_E 39.606. | Constructed in Astra's review of C214 root recovery. The input coefficients are preserved verbatim. | `check_quarter_rotation` in `test_sopt` |
| `numeric/skewopt.tsv`, `numeric/skewopt_extra.poly` | the aliquot tracker's skewopt (msieve SVN 839's Murphy E at its best skew, the tracker's grading scale) on the 691 polynomials of `numeric/c188_final.poly` and `numeric/c194_final.poly`, and on `skewopt_extra.poly`: the tracker build's self-test (degree 6) and AS3366's two C208 winners. Its printed text ("Best Skew: %.5f", "MurphyE: %.8e"), which `tests/test_numeric.cpp` matches with `src/score/msieve_poly.cpp`. The tsv's first line has the binary's sha256 | `tools/skewopt_golden.py`, with the tracker's own build (`~/code/aliquot-tracker/vendor/skewopt/bin/skewopt`, g++ -O2, static), 2026-11-20 | best.poly's comment |
| `policy/float_repr.tsv` | doubles and Python's `repr` of each (edge values, notation switch points, 20,000 random bit patterns, the golden final skews) | `tools/policy_goldens.py` | M1 (legacy-v1) |
| `gates/scores.tsv` | the cado_murphy arguments of every C188 and C194 score step, from the runs' checkpoints; `make gate-scores` replays them | `tools/score_gate_list.py` | M1 |
| `reference_env.json` | the reference environment record | `tools/reference_env.py` | all |

## Large (`fixtures/large/`, gitignored)

`fixtures/large/README.md` describes the layout. `MANIFEST` and `SOURCES.tsv` are
committed; `make check-fixtures` verifies every file against `MANIFEST`.

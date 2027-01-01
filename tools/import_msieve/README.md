# Seeding a run from an msieve stage 1

`inject_hits` writes an msieve `.ms` stage-1 output into a run's `stage1/hits.log`, so
coefficients already searched by msieve are not searched again. It is a one-off: nothing on
the build or test path uses it.

It commits each coefficient through `ps::s1::HitLog::commit_unit`, the same writer stage 1
uses, so the frames, their order, the record sort and the digests are the real ones. It
reads the `.ms` blocks, drops each block's `n:` line (the logged record is
`src/stage1/coeff.cpp`'s `record_text`: `c5:`..`c0:`, `Y1:`, `Y0:`), and refuses a log that
already holds units.

## When this is valid

Only when the two searches cover the same work, which means checking, not assuming:

- **The a_d sequence must agree.** Both use msieve's a_d sieve, but confirm it for the job:
  run `polyselect stage1 --cpu-reference --qmin 1 --qmax 5` over the same `--min-coeff`,
  `--max-coeff` and `--coeff-mult` and compare the `coeff <a_d>` log lines with the `c5:`
  values in the `.ms`. Pass `--coeff-mult` explicitly -- without it the multiplier is the
  digit default (60 from 121 to 200 digits), not the one the job used.
- **The stage 1 norm must agree**, msieve's `max stage 1 norm:` against
  `stage1/settings.json`'s `stage1_norm`.
- **Name only coefficients whose search finished.** msieve works in sequence order, so
  every coefficient before the last one it logged is complete and the last one is not,
  unless its log says the search ended on its own. Leaving a partial coefficient out of
  `--units` drops its hits and has this project's stage 1 search it in full, which is the
  point: a partial unit committed as a whole one is a silent drop, and nothing downstream
  could tell.

Units are named in the run's sequence order and indexed from 0, so the list must start at
the sequence's first coefficient and skip none.

## Build

Needs the project built (`make`) for its objects:

    g++ -std=c++17 -O2 -Isrc -o build/inject_hits tools/import_msieve/inject_hits.cpp \
        build/src/stage1/hitlog.o build/src/driver/framelog.o build/src/driver/rundir.o \
        build/src/driver/json.o build/src/driver/progress.o build/src/driver/pyformats.o \
        build/src/policy/legacy_v1.o build/src/core/sha256.o build/src/core/mpz.o \
        build/src/core/poly.o -lgmp -lm

## Use

Create the run directory by starting the real command, so `stage1/settings.json` is exactly
what the resume will use, and stop it once that file appears (the lock is `flock`, released
when the process dies):

    build/polyselect "$N" &            # stop it once stage1/settings.json exists
    build/inject_hits runs/<dir> /path/msieve.dat.ms --units 2520,5040,...

Then resume normally. `stage1.log` should name the first *un*searched coefficient:

    sh tests/gpu_free.sh && build/polyselect "$N" > chosen.poly

## Done with it

`runs/c168-83d2bbe2b9aaec73` on 2027-01-01: a C168 whose msieve stage 1 (1 h 25 m, Gerbicz
engine, norm 2.32e+25, a_d multiplier 2520) was interrupted during its 13th coefficient.
Twelve complete coefficients, 2520 to 32760, 375,105 of the 378,155 records; a_d 35280's
3,050 partial records were dropped and that coefficient re-searched. The sequences were
checked and agree, 20160 and 40320 skipped by both.

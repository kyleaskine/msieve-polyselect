# msieve-polyselect

A standalone GPU polynomial selector for the General Number Field Sieve, degree 5, in one
executable.

It runs the whole funnel — stage 1 (Kleinjung collision search), size optimization, seed
selection, root optimization and scoring — and writes `best.poly`. Building and running it
needs no Python, no CADO-NFS and no msieve.

## Requirements

- A C++17 compiler with OpenMP (built with g++ 13).
- GMP (built against 6.3.0).
- CUDA for the GPU paths (built with 13.5; 12.8 also works). The final link is a device
  link, so `nvcc` is needed even though several stages have host fallbacks.

## Build

```sh
make                 # compute capability 12.0 by default
make CUDA=89         # anything else: run `make clean` first when switching
```

Other targets: `make test` (host only), `make test-gpu`, `make test-crash`,
`make check-standalone`, `make check-fixtures`, `make check-clean-env`.

## Use

```sh
build/polyselect "$N" --show-settings            # preview the digit-based defaults
build/polyselect "$N" > chosen.poly              # select a polynomial; repeat to resume
```

Defaults come from `polyselect-defaults.json`, which is keyed by digit count; edit it for
future jobs or pass `--defaults FILE`. When the sieve parameters are known, pass them:
`--params job:lpbr,lpba,I,qmin --lattice logI,J --qband qmin,qmax,points`.

Subcommands, each usable on its own:

| | |
|---|---|
| `run` | N to `best.poly`: stage 1, the effort-0 stream beside it, then root optimization |
| `stage1` | GPU stage 1 into a run directory |
| `import` | take an existing `.ms` or CADO raw file into a run directory and rank it |
| `ropt` | an imported run through to `best.poly` |
| `ropt-search` | root optimization of one seed or a batch |
| `sopt` | CADO-compatible size optimization of a polynomial file |
| `score` | MurphyE or lattice band score of a polynomial file |
| `annotate` | write `best.poly`'s msieve-style comment into a run exported before it had one |
| `version` | source hash, build flags and devices |

A run directory is resumable: rerun the same command to continue it.

## Layout

| | |
|---|---|
| `src/core` | mpz wrapper, integer and double polynomials, CADO-format I/O |
| `src/score` | alpha, norms, stats, rho, MurphyE, the lattice band scorer |
| `src/sopt` | size optimization: exact GMP path, fixed-width host/device port, batch drivers |
| `src/ropt` | root optimization: sieve tables and blocks, size model, refinement, GPU kernels |
| `src/stage1` | GPU stage 1: prime sieve, root finder, transform kernels, collision engine |
| `src/driver` | subcommands, the run directory and its checkpoints, ordering policies |
| `src/policy` | ranking and tie-break rules |

`STANDALONE_PLAN.md` has the design, the parity gates and a status log; `SOURCE_MAP.md`
records what each part was ported from; `measurements/` holds the experiments behind the
defaults, each with a README.

## A note on results

Rankings are produced by a model (MurphyE, or a special-q lattice band model when sieve
parameters are supplied). The model is not a substitute for test sieving, and
`results/report.txt` and `results/summary.json` say so in as many words. Where two finalists
differ a lot in skew and little in score, the model cannot separate them and a test sieve
decides; `report.txt` prints the winner's lead over the best finalist within the lattice's
realizable skew so that a run says when it is in that position. Note that `best.poly`'s own
comment carries the scores but not the caveat, so it does not travel with the file.

## Licence

**GNU Lesser General Public License, version 2.1 or later.** The full text is in
[`LICENSE`](LICENSE).

> Copyright 2026 the msieve-polyselect authors.
>
> This library is free software; you can redistribute it and/or modify it under the terms of
> the GNU Lesser General Public License as published by the Free Software Foundation; either
> version 2.1 of the License, or (at your option) any later version.
>
> This library is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
> without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
> See the GNU Lesser General Public License for more details.

That grant covers this project's own code. Ported code keeps the notices below.

This is required, not chosen. Substantial parts are ports of
[CADO-NFS](https://cado-nfs.gitlabpages.inria.fr/) (LGPL-2.1), and they are ports rather
than reimplementations — several were developed specifically to reproduce CADO's results
bit for bit, and are checked against dumps from a CADO build in `make test`. Each file
names its origin in its header. The main ones:

| here | from CADO-NFS |
|---|---|
| `src/score/alpha.{h,cpp}` | `polyselect/polyselect_alpha.c` |
| `src/score/murphy.{h,cpp}` | `polyselect/murphyE.cpp`, `utils/polynomial.hpp` |
| `src/score/stats.{h,cpp}` | `polyselect/auxiliary.c` |
| `src/score/norms.h` | `polyselect/polyselect_norms.c` |
| `src/score/rho.h` | Paul Zimmermann's `dickman_rho` |
| `src/sopt/sopt_exact.{h,cpp}`, `src/sopt/sopt.h` | `polyselect/size_optimization.c` |
| `src/core/dpoly.h` | `utils/double_poly.cpp` |

Other provenance:

- **msieve** (Jason Papadopoulos), placed in the public domain by its author: stage 1 in
  `src/stage1` and the polynomial analysis in `src/score/msieve_poly.cpp` (SVN 839). The
  public domain is compatible with redistribution under the LGPL.
- **glibc** (LGPL-2.1+): `src/core/host_log.h` reproduces glibc's `log` so that device
  code matches the host bit for bit.
- Everything else is original to this project and is offered under the same LGPL-2.1+.

No GPL code is included, and none may be added. CADO's `utils/lll.c` is GPL by its own
header, so this project does not port it: `src/sopt/lll_integral.h` is an independent
implementation of de Weger's exact-integer LLL, written from Algorithm 2.6.7 of Cohen's
*A Course in Computational Algebraic Number Theory*. Check the licence header of anything
ported in.

# What the small-N floor buys: the Murphy stage at C104-C136

`measurements/20261222_cuda_factor_jobs/` found that polyselect costs 3.20x its own
sieve at C104 and that the Murphy stage is a fixed 52-57 s of that whatever N is.
This asks what those seconds buy, on the five harvested runs that kept their run
directories, by judging the candidates each cheaper arm would have left in the
final ranking.

## Conditions

- Inputs are the five complete runs in `runs/cuda_factor_jobs_20261222/` (C104,
  C125, C126, C130, C136, all from the 30,000-hit tier: funnel 200/40/4/2, two
  Murphy families, `rerank` 4096). Their depth pools were copied on 2026-12-23 and
  each one's sha256 checked against the `pool` field of its own
  `checkpoints/murphy/<seed>.json`, so the replay input is exactly the stage's.
- 2026-12-23, the same RTX 5070 under CUDA 13.5, GPU gate before every job. The
  user's `msieve -nc1 -nc2 only_matbuild=1 -t 14` held 14 CPU threads throughout
  (a matrix build is CPU work; `gpu_free.sh` passes it), so the box was CPU-loaded
  but the GPU was ours alone.
- The recorded stage ran its two families **concurrently on two workers**, each
  taking 50.8-52.8 s, which is why the phase wall is ~52 s rather than ~104 s. The
  reruns here are one at a time, so their wall times are the solo cost of one
  family.

## Method

Arms, all judged by the band score of the best candidate the arm leaves for the
final ranking, scored at each record's own skew under both the parameters the run
ranked with and the ones cuda-sieve actually used (yesterday's result: the two
orderings agree to 0.13%):

- **A** as run: `rerank` 4096, two Murphy families.
- **B'** `murphy_seeds` 1: the finalists of the second family dropped.
- **B** no Murphy stage: every Murphy finalist dropped.
- **C(R)** `rerank` R for R in 4096, 1024, 256: the stage rerun from the saved
  depth pool, with its own recorded argument list and only `-rerank`, `-refine`
  and `-out` changed. R = 4096 is a reproduction of the stage as it ran.

A and B and B' need no GPU: they are subsets of `results/finalists.poly`.

    python3 -I tools/floor_arms.py   ../../runs/cuda_factor_jobs_20261222
    python3 -I tools/rerank_arms.py  ../../runs/cuda_factor_jobs_20261222 ../../build/floor_arms 4096,1024,256
    python3 -I tools/compare_arms.py ../../runs/cuda_factor_jobs_20261222 pass1.tsv

## Results

### The stage's whole contribution sits in the top 16 of the pool

`compare_arms.tsv`, ten seeds (two Murphy families in each of the five runs),
each rerun at five cell counts:

| `-rerank` | solo wall per family | refine (mean) | same best MurphyE and band score as 4096 |
|---|---|---|---|
| 4096 (as run) | 25.7-27.5 s | 25.95 s | 10/10, and byte-identical to the run's own output |
| 1024 | 6.6-7.2 s | 6.45 s | 10/10 |
| 256 | 1.9-2.4 s | 1.63 s | 10/10 |
| 64 | 0.8 s | 0.43 s | 10/10 |
| 16 | 0.5 s | 0.12 s | 10/10 |

Every one of the ten seeds reaches **the same best validated MurphyE, and the same
best band score under both parameter sets, with 16 cells as with 4096**. The depth
pool is ordered by the proxy E of the root sieve, and in all ten cases the
candidate that wins on MurphyE is in its first 16 entries; refining the other 4080
changes nothing. The `-rerank 4096` reruns also reproduce the production stage's
`murphy/<seed>.poly` byte for byte, days later and run one at a time instead of
two at once, which is the determinism the ordering policy promises.

The stage is GPU-bound, so its families do not overlap for free: two at 4096 took
44.3 s of wall today against 25.8 s each alone (concurrency buys 14%). The
production runs recorded 50.8-52.8 s per family with both in flight, so their
Murphy phase was ~52 s; today's box would have made it ~44 s.

### What the stage is worth at all

`floor_arms.tsv`, the arms that need no GPU, judged by the best band score left in
the final ranking (shortfall against arm A under the same parameters):

| job | A, as run | B', `murphy_seeds` 1 | B, no Murphy stage |
|---|---|---|---|
| C104 | murphy s0001 | 0.00% | 0.05% ranked-with, 0.03% sieved-with |
| C125 | murphy s0016 | 0.00% | 0.19%, 0.19% |
| C126 | **breadth** s0001 | 0.00% | 0.00%, 0.00% |
| C130 | murphy s0001 | 0.00%, 0.13% | 0.38%, 0.25% |
| C136 | **breadth** s0013 | 0.00% | 0.00%, 0.00% |

Dropping the Murphy stage entirely costs at most 0.38% of band score on these five
runs, and nothing at all at C126 and C136, where the winner came from the breadth
pool. Dropping only the second family costs nothing except at C130, where it is
0.13% under the parameters that were sieved -- the one case from yesterday where
the second family held the best candidate.

### Scope: `-rerank` is not a Murphy-only knob

`src/ropt/ropt.cpp:485` sets `nref` from `-rerank` in every phase, and
`rs_pool_write` saves that many cells, so the pipeline's one `--rerank` setting
also fixes how many cells breadth and depth refine and how large the pool they
hand on is. This measurement isolates the Murphy phase: it replays each run's full
4096-entry depth pool and refines only its top R, with breadth and depth left
exactly as they ran. Cutting the global `--rerank` would be a different change --
it would shrink the saved pools as well -- and nothing here measures it.

## What it means

- **A Murphy-phase cell count of 256 would cost nothing measurable here and save
  40-48 s.** The phase would fall from 44-52 s to about 4 s for two families, with
  16x the margin over the 16 cells that sufficed. That needs a per-phase setting;
  the global `--rerank` is shared with breadth and depth. Such a setting now exists
  (`--murphy-rerank`, added 2026-12-23), but it is inert until a tier of
  `polyselect-defaults.json` or the command line sets it, and no tier does: on this
  evidence the first tier (`through_digits` 144) would take
  `"murphy_rerank": 256`.
- **The stage itself is nearly free to drop at this tier**, at 0.00-0.38% of band
  score, and twice out of five the winner did not come from it. A tier that keeps
  one cheap Murphy family is the conservative version of the same saving.
- Together with the e0 tail (18-40 s) and the scoring passes (6-10 s), the
  C104-C130 floor is about 100 s; this takes roughly 45 s off it, on a run whose
  whole sieve is 38-460 s.
- **Untested**: the C149+ tier, where four families replay larger pools and the
  Murphy phase is 103-109 s, and any change to the global `--rerank`. The identity
  found here is a property of how well the root sieve's proxy E orders that tier's
  pools; it should not be assumed at another tier without the same check, which is
  one `rerank_arms.py` run per saved pool.

## Files

- `floor_arms.tsv` arms A, B' and B from the finalists (no GPU).
- `pass1.tsv`, `pass2.tsv`, `passes.tsv` the rerank reruns as they were measured.
- `compare_arms.tsv` each rerun's wall time, best MurphyE, band score under both
  parameter sets, and whether 4096 reproduced the run's own output.
- `tools/` the three scripts. `compare_arms.py` reads the `.poly` files that
  `rerank_arms.py` wrote; `build/floor_arms/` was deleted after this write-up, so
  rerun `rerank_arms.py` first to repeat the scoring.

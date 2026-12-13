# Checking the rotation score on 47 additional inputs

December 12, 2026. We kept the [original score](README.md), denominator cap of 1,000, no-real-root fallback and both cutoffs unchanged. The new inputs include 27 old msieve-s runs, 14 additional standalone exports, the newly supplied C206, and five small standalone jobs with a narrower search. We count a composite once by exact N, giving the first study precedence. The three large fixtures are copies of reference runs. Same-number reruns, reduced pilot windows and single-seed review jobs add no independent evidence.

## Coverage of the saved model winners

| Inputs | Search widths (e0 / seeds / depth) | Q ≤ 0.001 | Q ≤ 0.005 |
| --- | --- | ---: | ---: |
| Original 22 | 1,000 / 300 / 16 | 20 / 22 | 22 / 22 |
| Additional reference runs | 1,000 / 300 / 16 | 24 / 27 | 25 / 27 |
| Additional local exports | 1,000 / 300 / 16 | 14 / 14 | 14 / 14 |
| C206 | 1,000 / 300 / 16 | 1 / 1 | 1 / 1 |
| **Additional standard runs** | **1,000 / 300 / 16** | **39 / 42** | **40 / 42** |
| Small jobs (C116 to C144) | 200 / 40 / 4 | 0 / 5 | 3 / 5 |

On the 28 additional standard runs with depth membership available, the two cuts cover 389 and 429 of 448 depth families. The other 14 exports only establish the winner. The frozen 0.005 cutoff misses **C147 (0.008414) and C152 (0.005163)** in the standard group and C134 and C137 in the small group. The 0.001 cutoff also misses C184 (0.002622). The standard runs span C147 through C217. Across the 21 inputs of at least 190 digits, all winners passed 0.001 and 223 of 224 known depth families passed. That size split is descriptive and the sample is small.

To measure selectivity, we sampled 50,000 unique raw hits without replacement from each of 18 additional reference runs with deduplicated input files. Of 900,000 hits, 11,386 (1.27%) passed 0.001 and 54,200 (6.02%) passed 0.005. Each job gets the same weight. The sample estimates how often these flags fire. It does not establish the probability of winning on unscreened hits.

**Recommendation.** Use the score for an early preview on large jobs and compare against a full pass. Keep unflagged hits. The results measure survival through an existing selection process and use model rankings. They cannot identify the best polynomial among the families the pipeline never explored, or verify actual relation rates. The older msieve-s jobs used earlier implementations and job-specific sieve settings.

## C206

The [first export](c206.tsv) contained 351 configurations from nine distinct parents. All nine passed 0.001. The winner, s0024, had Q = 2.27536 × 10⁻⁶. Its best denominator of 8 matched the growth in absolute c5 from 2,162,160 to 17,297,280. The winning lattice score was 2.285006 × 10⁹. The runner-up's family had a smaller Q, so choosing the minimum Q directly would have given a different result.

The later download confirmed the reconstructed raw hit at e0 rank 22. We verified the hashes recorded by the rank, resopt, seeds, breadth score, depth score and export checkpoints. The depth scores and 16 depth checkpoints agree on family membership. The 0.001 cutoff retained 616 of the e0 top 1,000, 214 of the 300 parents and all 16 depth families. At 0.005 the counts were 734, 252 and 16. The denominator matched the absolute multiplier for 272 parents and all 16 depth families.

The winner went from seed 24 to breadth rank 1. Adjusting for λ moved it to seed rank 21. Rank correlation improved from 0.406 to 0.684, but the first 50 seeds contained 12 depth families under the adjustment versus 13 originally.

The [complete raw hit count](c206_pool.tsv) used all 2,351,854 records. The SHA-256 matched stage1/summary.json, all seven unique counts matched logs/stream.log and all 300 reconstructed parents were present. Among **2,283,006 unique hits**, 27,076 (1.186%) passed 0.001 and 129,513 (5.673%) passed 0.005. Across coefficients the tighter pass rate ranged from 1.16% to 1.22%. The winning coefficient was at 1.17%. This small spread gives little reason to prioritize coefficients by flag rate alone.

The RTX 5080 spent 50.74 hours in stage 1. The seven e0 sessions totaled 21.41 minutes, only 0.70% as long. The sixth coefficient produced the winning hit, and the seventh took 10.06 hours. Removing the seventh coefficient's records from the saved e0 list puts the winner at rank 15, or 13 among hits passing 0.001. These ranks are exact for the existing scores and order. An earlier stop would change the competitors at effort 50 and in root optimization. A replay of that prefix is needed to estimate how much time an earlier stop could save.

## What the denominator predicts

The denominator minimizing Q equals the absolute leading-coefficient multiplier of 61 of 64 standard winners, including 40 of 42 additional winners. This agreement is measured on selected winners. It does not tell us that a fixed multiplier works on arbitrary hits. The sopt algorithm already searches rational approximations of these rotations.

For the 27 additional reference runs, the median within-job Spearman correlation with the family's best breadth quality moved from 0.383 to 0.680 using the previously fixed effort-50 score plus 0.1 times log₂ of the absolute multiplier. Correlation improved in all 27 runs. Among the existing 300 parents the adjusted top 50 contained 26 winners versus 25 originally. C147 still ranked 140th. Reordering existing seeds cannot measure how a different 300-parent selection would perform.

## Recovering a raw hit from an export

[recover.py](recover.py) applies to this degree-five stage 1 construction. Let g = P x − m and evaluate the final algebraic polynomial at m/P, multiplying by P⁵. The signed quotient by N gives λ. The original leading coefficient is a = c5 / λ. Translation preserves m modulo P. For T = 5⁵ a⁴ N, lift 5 a m modulo P to a fifth root of T modulo P². Take its representative nearest the integer fifth root of T, as expected for these collision windows. Undo the centered correction in [coeff.cpp](../../src/stage1/coeff.cpp) and use the balanced expansion of N to recover all six raw coefficients.

The method assumes the stage 1 correction stays inside half of P² and the required modular inverses exist. It is specific to this polynomial generation and optimization path. Across 55 runs with saved raw inputs we matched all coefficients of 16,060 seed records and 14,868 finalist configurations to their original inputs. These include repeated family members. The 14 exports without raw records remain inferred. The script separately checks each winner by enumerating denominators and using higher precision.

## Files for future analyses

* A single `results/best.poly` supports a winner check. `results/summary.json` adds the settings and exported finalist families, which can omit depth families.
* The small set `pipeline/top_input.ms`, `pipeline/resopt_output.txt`, `seeds.json`, `scores/depth.json`, and `results/summary.json` gives direct checks against raw records and depth membership. Include `scores/breadth.json` for the post-sopt ranking test.
* To count every hit by coefficient also retain `stage1/hits.ms`, `stage1/summary.json`, `logs/stage1.log`, `logs/stream.log`, `selection.json`, `checkpoints/seeds.json` and the small `checkpoints/depth/` files. A full stream log, GPU pools and restart logs are unnecessary for these counts.

## Reproduce

[Per-job counts](holdout.tsv) use group names original, archive, export, new206 and small. Blank columns indicate missing measurements. The archive root is the sibling msieve-s/stage23_gpu/runs directory. The scripts read existing files on the CPU. Run from the standalone project root.

```sh
d=measurements/20261212_rotation_proxy
nice -n 19 python3 -B "$d/holdout.py" --sample
python3 -B "$d/recover.py" runs/c206_export/results/summary.json
nice -n 19 python3 -B "$d/raw_pool.py" runs/c206_export
```

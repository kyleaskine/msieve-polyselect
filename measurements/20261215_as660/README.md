# AS660 C209, December 15

## Follow-up on December 16

The [pasted 6,126,120 candidate](6126120.poly) matches AS660. Host rescoring reproduced its lattice score (1.515112e9, 6.60% below s0007), job Murphy E (3.608535e-9, 7.30% below) and tracker E (1.22710627e-15, 12.12% below). S0007 led at all 13 modeled q values from 80M to 920M in steps of 70M. No test sieve was run on this candidate.

The raw leading coefficient recovered from the resultant is 6,126,120 with absolute multiplier 36. The best rotation denominator was also 36 and Q was 3.714906104e-6. Y1 factors as 269 × 2521 × 10567 × 17095139 × 33736201. The first three give stage 1 special-q 7,166,000,483. Assuming the planned 1 through 2^33 search, the host counter places this q at roots 65,386,618–65,386,622 out of 206,957,347 (31.59%). The pasted candidate alone cannot establish completion, hit rank or the outcome of pooling the searches.

## Search

The six uploaded files include the complete stage 1 hit list and settings. The [hit scan](hits.txt) counted 2,086,357 records and 2,011,456 unique polynomials, matching the export after removing adjacent duplicates within each coefficient. Each of the four exported parent families reconstructs to an actual raw hit. The search used 360360 × 1 through 6, with q through 2^33 and a two-million-record stop at coefficient boundaries.

| Parent | Raw coefficient | Raw Q rank | Position in coefficient | Lattice score | Tracker E |
|---|---:|---:|---:|---:|---:|
| s0007 | 1,801,800 | 39 | 9.93% | 1.622117e9 | 1.39628993e-15 |
| s0010 | 1,801,800 | 126 | 88.50% | 1.619196e9 | 1.42583133e-15 |
| s0003 | 1,801,800 | 7 | 56.08% | 1.580565e9 | 1.34073306e-15 |
| s0025 | 360,360 | 8 | 87.12% | 1.544486e9 | 1.33022344e-15 |

[Q](../20261212_rotation_proxy/README.md) is the raw rotation approximation error, smaller is better. Only 23,992 hits (1.19%) passed 0.001. The rates by coefficient ranged from 1.18% to 1.21%. The fifth coefficient supplied 23.4% of the inputs and three of the four exported families, despite having the lowest pass fraction. This supports previewing individual low-Q hits but gives little reason to choose coefficients by their Q pass fraction. The winner needed multiplier 15 and the alternative needed 9.

Positions count special-q roots in the [factory traversal order](../20261213_stopping/position.cpp). The winner's q was 931,797,809 and s0010's was 8,430,916,927. A q ceiling of 2^32 would have missed s0010. In [estimated work](work.tsv), s0007 and s0010 arrived at 66.8% and 84.0% of stage 1 respectively. Coefficient six cost 13.5% and supplied no exported family. That is a retrospective bound on savings. Ending at five could change downstream results, and the export lacks the original stage timing and intermediate ranks.

The work table uses the [host counter](../20261115_as3366/qroots.cpp) over 1..8589934592, including the single q = 1 root added by search.cpp. Width is p_max − p_min. Divide width times roots by [K](../20261201_stage1_rate/README.md) and 3600 to estimate hours, with K = 1.1e11 for the 5070 or 1.6e11 for the 5080. Rows with searched = 0 are budget estimates only.

## Scores

The [host checks](export.txt) reproduced all 371 lattice scores, job Murphy E values and skews. S0010 leads on tracker E by 2.12% and job Murphy E by 1.29%. S0007 wins the production lattice score by 0.18%. With denser sampling of the same 80M–500M band that advantage falls to 0.05%. Extending the modeled band through 920M gives s0010 a 1.25% edge. The extended comparison holds the two configurations fixed.

Both results look weak against the [November tracker snapshot](../20261115_as3366/tracker_all.py). Only one of the 215 residuals lies below either candidate in the all-size fit. The fit restricted to ±10 digits has just 14 observations and predicts E of 1.55e-15 at log10 N = 208.6094234. S0007 is 9.9% below that line and s0010 is 8.0% below. These are descriptive comparisons, with too few records here to infer the probability of a better polynomial.

## Reproduction

Run from the repository root with the uploaded files in results/. The CPU audit extracts both candidates under runs/as660_compare/. The local export archive is runs/as660_compare/export.tar.gz. The GPU command uses the shared replay guard and STOP file. It resumes completed windows from runs/as660_sieve/. The last command uses only the saved measurements.

```sh
d=measurements/20261215_as660
mkdir -p build/as660
for t in position skewopt
do
    nice -n 19 g++ -O2 -std=c++17 -Isrc -Ibuild measurements/20261213_stopping/$t.cpp build/libps_host.a -lgmp -fopenmp -o build/as660/$t
done
nice -n 19 python3 -B "$d/hits.py"
nice -n 19 python3 -B "$d/export.py"
python3 -B "$d/paired.py" run
python3 -B "$d/report.py"
```

## Matched test sieve

Keep [s0007](../../runs/as660_compare/s0007.poly) for a low start. The [14 measurements](results.json) used the local RTX 5070, cuda-sieve bf35c543-dirty, algebraic q, 16/32768 geometry, LPB 33/34, and the C206 limits of 200M/300M and MFB 64/96 as a proxy. Seven 2,500-wide windows per candidate alternated order. All 65,113 relations verified, with zero duplicates in the samples and zero busy windows. The run lasted 306 seconds. The paired archive is runs/sieve_history/paired-1fd216a6a0feadcd.

S0010 produced 3.78% fewer relations per root across q of 80M–500M (95% interval 1.89–5.64% fewer), and 2.17% fewer across 80M–920M by interpolation with expected root density 1/log(q). The full-band midpoint-weighted tool estimate was 2.20% fewer. Starting at 150M shrinks the interpolated deficit to 1.15% and the interval includes zero. These intervals capture sampling by special-q prime. They exclude timing noise, interpolation error and filtering.

The [common-start projections](comparison.md) assume a maximum q ratio of 6.5. S0010 processed individual roots faster in this pass. At 1.1 billion raw relations s0007 saves 5.15 hours using the measured times or 22.52 hours holding time per root equal within each window. At 1.2 billion the measured difference is just 0.21 hours in favor of s0010. Each timing was sampled once. The 1.35 billion scenario cannot be priced under these constraints. Confirm production limits, start and target before extrapolating. Another 12 hours of selection would need roughly 1.9% expected savings at 26.42 days on the same card.

After verification the two generated factor bases and temporary build/as660 directory were removed. Recompile as above for the CPU checks. A fresh sieve run generates new factor bases. Raw logs and test relations remain in runs/as660_sieve.

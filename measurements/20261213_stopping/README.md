# Stopping after a whole coefficient and investigating AS933436

December 13, 2026. The replays, AS933436 extension and matched sieves use the local RTX 5070. The initial C198 comparison used only the CPU and the two final exports.

## Results

**On C206, the sixth coefficient was worth searching at comparable GPU-hour costs. The seventh left the winner unchanged.** All three [replays](saved/replays.json) completed. Each prefix selected the best earlier family present in its full export, including the same coefficients and skew. This is a retrospective check on three selected runs. They give examples of stopping costs, without establishing a threshold for a new input.

| Extension | Extra stage 1 hours | Prefix score | Extended score | Gain vs prefix |
|---|---:|---:|---:|---:|
| C206, 5 to 6 | 6.46 | 2,228,295,000 | 2,285,006,000 | 2.55% |
| C206, 6 to 7 | 10.06 | 2,285,006,000 | 2,285,006,000 | 0% |
| C177, 8 to 9 | 1.14 | 119,276,600 | 120,844,000 | 1.31% |
| C178, 7 to 8 | 1.79 | 547,418,600 | 547,418,600 | 0% |

The table measures the gain over the shorter run. The JSON field `score_change_pct` measures the shorter run relative to the full run. C177 resumed from seven completed depth checkpoints after linear algebra. C178's export writes the algebraic polynomial with the opposite sign under a newer output convention. The internal winner, skew and scores agree.

### C206 matched test sieve

The [26 samples](saved/results.json) contain 658,598 verified relations, five duplicates within the sampled data and zero windows flagged busy. The siever reported build `8bba3961-dirty`. Six beat five in yield by 9.4% near q = 80M, 2.5% near 500M and less than 1% in either direction for most windows from 570M up. Over the original scoring band of 80M to 500M the integrated yield advantage was 5.16% (95% interval 4.50% to 5.83%, clustered by special-q prime). The intervals concern yield. Each timing was measured once.

| Illustrative raw target | Five, 5070 days | Six, 5070 days | Projected 5070 hours saved |
|---|---:|---:|---:|
| 1.10 billion | 17.77 | 16.77 | 23.80 |
| 1.35 billion | 22.80 | 21.67 | 27.29 |
| 1.50 billion | 26.18 | 25.07 | 26.78 |

The [common-start calculation](saved/comparison.md) uses a q ratio ceiling of 6.5. At 1.35 billion, both start near 89.13M. Six reaches the target near 552.39M, five near 579.36M. Assigning the mean of the two timings to both candidates in each window gives 28.97 hours saved. The original 6.46 search hours ran on a 5080. The 27.29/6.46 ratio gives a break-even price ratio of about 4.2 before incremental optimization and testing. This comparison assumes equivalent raw relation targets are useful. Full production filtering and duplicate rates remain unmeasured.

Recompute the table with `python3 -B measurements/20261213_stopping/cost.py measurements/20261213_stopping/saved`. The complete local archive including jobs and sources is `runs/sieve_history/paired-083c56b193187b6c/`. The raw relation files, verification logs and frozen binaries remain in `runs/c206_prefix_sieve/`.

## C198

The four files copied to `results/` matched `runs/as933436/results/` byte for byte. AS933436 and AS19560 have nearly identical log10 N (197.011036 and 197.011086). Both used job 32/33, log I parameter 15.5, lattice 16 by 16,384 and seven q points from 80M to 450M. They are different composites and the exports came from different builds.

| Quantity | AS933436 | AS19560 |
|---|---:|---:|
| Unique raw inputs | 1,729,956 | 1,859,217 |
| Exported configurations | 345 | 359 |
| Distinct coefficient pairs | 147 | 156 |
| Recovered raw families in export | 7 | 4 |
| Winning parent | 23 | 1 |
| Winner, lattice score | 1.115071e9 | 1.173895e9 |
| Winner, job Murphy E | 5.495595e-9 | 5.798793e-9 |
| Winner, tracker E | 8.14005105e-15 | 8.87450791e-15 |
| Tracker E percentile in the [November fit](../20261115_as3366/tracker_all.txt) | 5th | 31st |

The AS933436 winner also has the highest tracker E among all its saved candidates. Its family leads at every modeled q point. All four AS19560 families have a higher best lattice score than AS933436's winner. The two winners trace to the same raw leading coefficient 554,400, with absolute multipliers 6 and 3. Their Q values are 2.86e-6 and 4.36e-6. Every exported family on each job passes 0.001. A small Q did identify promising hits in these examples, but the smaller of the winners' Q values belongs to the weaker polynomial.

The smaller job by input count had 6.95% fewer hits and won with a 5.01% lower lattice score and an 8.28% lower tracker E. One pair cannot attribute the gap to the number of hits, choice of coefficients or any search step. The rented machine is gone and the export omits the hits and the unselected families. These scores do not measure actual sieve speed.

[Per-family results](c198.tsv) show separate maxima for the lattice, job Murphy and tracker scores. [Window profiles](c198_windows.tsv) show the best lattice configuration of each family. The host scorer reproduced all 704 reported lattice scores, skews and job Murphy values. The tracker calculation independently maximizes E over skew for each distinct coefficient pair. Reproduction from the repository root follows.

```sh
d=measurements/20261213_stopping
mkdir -p build/early-stop
g++ -O2 -std=c++17 -Isrc "$d/skewopt.cpp" build/libps_host.a -lgmp -fopenmp -o build/early-stop/skewopt
nice -n 19 python3 -B "$d/export_audit.py"
nice -n 19 python3 -B "$d/window.py"
nice -n 19 python3 -B "$d/last_block.py"
```

### Fresh coefficients for AS933436

Try 360360 first. If its result still looks weak, try 720720 separately. Both include 13 and fall outside the original sequence of multiples of 138600. The exported families establish that the first five multiples were searched. The exact stopping point is unknown. On [C208 and C214](../20261123_c217_ad/README.md) and [C217](../20261210_as4788_pool/README.md) these two coefficients supplied 1.12–1.27 times their share of the top 10,000 e0 inputs. The C217 winner came from another coefficient. This is a reason to try them, with no calibrated probability of beating the incumbent.

| Raw a_d | Special-q roots | p width | Approx. unique hits | Stage 1 hours on 5070 | Stage 1 hours on 5080 |
|---:|---:|---:|---:|---:|---:|
| 360360 | 276,642,198 | 8,863,718 | 390k | 6.2 | 4.0 |
| 720720 | 259,748,365 | 8,411,462 | 370k | 5.5 | 3.5 |

Counts use [qroots.cpp](../20261115_as3366/qroots.cpp) with `--window 1 8589934592` plus the q = 1 root that stage 1 adds. The width is `r.p_max - r.p_min` in the same loop. Assuming the original search finished at five, 1,729,956 unique hits over 1,224,144,615 roots gives 0.001413 hits/root. AS19560's known five give 1,859,217 over 1,272,730,446 or 0.001461. The time estimate divides roots times width by 3600 and by K of [1.10e11 on a 5070](../20261201_stage1_rate/README.md) or [1.72e11 on the original 5080](../20261212_bench_box/boxes.txt) at comparable p widths. Allow extra time for the remaining stages.

Run `bash measurements/20261213_stopping/c198.sh 360360` from the project root. Append `--show-settings` for a CPU-only preview. Substitute `720720` for the optional second search. Each uses its own run directory and full optimization budget. Keep the printed `runs/as933436-<ad>.tar.gz` archive, which includes the raw hits, stage 1 log, settings and results. Compare each winner to 1.115071e9 under the original scoring settings and test sieve a promising challenger against the original. These independent runs cannot reproduce a pooled ranking with the missing hits.

### AS933436 result at 360360

The run finished in 24,325.4 seconds (6 h 45 min), including 22,448.3 seconds in stage 1. All 276,642,198 special-q roots were processed. The 420,862 valid records gave 403,948 unique inputs and 308 breadth searches. The archived files matched the live run and the SHA-256 of the hits matched the stage 1 summary.

| Metric | Original | New | Change |
|---|---:|---:|---:|
| Lattice score | 1,115,071,000 | 1,152,891,000 | +3.39% |
| Job Murphy E | 5.495595e-9 | 5.695265e-9 | +3.63% |
| Tracker E | 8.14005105e-15 | 8.64815623e-15 | +6.24% |
| Percentile in the November fit | 5th | 20th | +15 points |

The new winner was s0001 with multiplier 1. Its family led at each of the seven modeled q points. Only this family beat the old winner among four exported families. The other three peaked at 1.100919e9, 1.090122e9 and 1.053107e9. We reproduced all 353 configuration scores and checked tracker E on all 156 distinct pairs. The new winner also led by tracker E.

**When it appeared.** Factoring the winning Y1 gives two large primes 12,226,223 and 12,535,111 and stage 1 special-q = 71 × 139 × 661 × 1097 = 7,156,179,673. The factory enumerates products by largest prime factor. This q is above 2^32 and arrived only 6.43% of the way through the coefficient. Its 25 roots occupied positions 17,785,936–17,785,960. The checkpoints immediately before and after were at 12:45:32 and 12:45:50 EST, about 23 minutes from the 12:22:44 start. A numerical q cutoff at 2^32 would have missed it.

Its [raw rotation score](../20261212_rotation_proxy/README.md) was 2.01542e-7, third among the 403,948 distinct hits and best so far when it arrived. The two lower values appeared at 43.69% and 60.93%. The winner ranked first at effort zero, effort 50 and breadth. A cutoff of 0.001 retained 4,806 hits (1.19%), 420 of the e0 top 1,000, 162 of 300 parents and all 16 depth families. A multiplier penalty of 0.1 log2(|λ|) raised the number of depth families in the first 50 parents from 11 to 15 in this run.

**Implication for a preview.** The raw hit was available to a hypothetical early optimizer. The current pipeline sent it to sopt only after the whole coefficient finished. A shorter run could change the subsequent selection. In the [15 previous jobs](positions.tsv), three winners arrived within the first 10% of their winning coefficient and seven after halfway. The median was 37.64%. A useful experiment is to score promising hits at checkpoints and compare them with the incumbent while retaining the rest of the search. These data give no fixed stopping threshold.

The [position calculation](positions.py) enumerates possible factorizations of Y1 using the logged p and q bounds. All 16 had a unique q. [The host counter](position.cpp) counts all roots from smaller largest primes, resumes the factory at the largest prime, and checks the group and total counts against a full count and the stage 1 log. These are positions within a coefficient in the current factory order. They do not give wall times for runs lacking checkpoints.

```sh
d=measurements/20261213_stopping
mkdir -p build/early-stop
g++ -O2 -std=c++17 -Isrc -Ibuild "$d/position.cpp" build/libps_host.a -lgmp -fopenmp -o build/early-stop/position
nice -n 19 python3 -B "$d/positions.py"
nice -n 19 python3 -B "$d/positions.py" --preview
nice -n 19 python3 -B measurements/20261212_rotation_proxy/raw_pool.py runs/as933436-360360
```

### AS933436 matched test sieve

**Use the new polynomial.** It yielded more verified relations per root in all ten windows. Across q = 80M to 450M the interpolated gain was 7.03% (95% interval 5.91% to 8.16%). The [20 samples](saved/c198/results.json) contain 195,659 verified relations, zero duplicates within the samples and zero busy windows. The siever reported build `8bba3961-dirty`. The comparison took 481.8 wall seconds.

At an illustrative target of 650 million raw relations the projection falls from 8.33 to 7.50 RTX 5070 days. That saves 20.01 GPU hours, or 15.41 hours if both polynomials are charged identical times per root. Subtracting the 6.76-hour extension and 0.13-hour comparison leaves 13.12 or 8.52 hours of projected net savings in those scenarios. Another six hours of search would require roughly a 3.3% expected reduction in the remaining 7.50 days to pay for itself on the same GPU. There is no estimate of that probability from this pair.

The [matched sieve](c198_sieve.py) used both exported skews and the scoring geometry of logI 16 and J 16,384. We borrowed the other parameters from the local C197 cuda-sieve job with the same lattice geometry. The test used algebraic special-q, limits 200M and 300M, lpb 32/33 and mfb 62/95. No production target or final sieve configuration was supplied for AS933436. The two polynomials alternated first position at ten q locations from 80M to 635M, each window 5,000 wide. Seven windows cover the original scoring band through 450M.

The [comparison](saved/c198/comparison.md) prices several illustrative targets. Starting from the same q for both polynomials, integrate measured relations and seconds per root with expected root density 1/log(q), stopping at the target. To isolate the effect of yield, repeat with the two measured times averaged at each q. The interval for yield reflects sampling of special-q primes within windows. Timing noise, interpolation, production duplicates and filtering are additional uncertainties.

Regenerate the comparison on CPU with `python3 -B measurements/20261213_stopping/cost.py measurements/20261213_stopping/saved/c198`. The command for the original GPU experiment is `python3 -B measurements/20261213_stopping/c198_sieve.py run`. It uses the shared rotation replay lock and STOP file. It reuses completed rows and checks frozen inputs. A fresh run needs a new output directory.

The archive in `runs/sieve_history/paired-4ab62e6af0753851` includes both input polynomials and sieve jobs. The raw relations and verification logs remain in `runs/as933436_sieve`. The two generated factor bases and temporary build directories were removed after verification. Rebuild the host tools with the commands above. Preparing a new GPU comparison regenerates the factor bases. The full 360360 search and compressed archive are both retained.

## Final coefficient

Across [15 multi-coefficient runs](last_block.tsv) with archived stage 1 logs, standard search widths and one run per N, the last coefficient supplied three winners. Choosing a raw record uniformly within each job would give 2.94 expected wins from those final coefficients. This is a descriptive comparison. The three wins were C177, C193 and the local C217 search, with model improvements of 1.31%, 3.14% and 1.36% over the best *exported* earlier families. These earlier families benefited from the full-run ranking. They cannot substitute for rerunning short searches.

## GPU replays

The [prefix builder](prefixes.py) reads complete coefficient blocks, verifies the decompressed hits against the published SHA-256 and total count, removes adjacent duplicates within each block, and checks the full unique count against the original export. The queue uses original settings, the [existing launch checks](../20261212_rotation_proxy/queue_replays.py) and one job at a time.

| Job | Coefficients kept | Unique hits | Stage 1 time omitted |
|---|---:|---:|---:|
| C206 | 5 of 7 | 1,521,927 | 16.52 h |
| C177 | 8 of 9 | 1,003,259 | 1.14 h |
| C178 | 7 of 8 | 1,000,275 | 1.79 h |

The earlier [C206 six-coefficient replay](../20261212_rotation_proxy/replays.md) reproduced the original winning file byte for byte. Going from five coefficients to six took 6.46 h on the original RTX 5080. The seventh took another 10.06 h. All replays preserve the full downstream budget. Comparisons are in `runs/rotation_replay/<job>.comparison.json`. A negative score change means the prefix scored lower.

After the three runs, [sieve.py](sieve.py) compares the five- and six-coefficient winners if they differ. The paired test uses the external msieve-s matched-window tool with cuda-sieve's bench binaries. Geometry follows C206. Sieve limits and target scenarios use the [C208 precedent](../20261120_as3366_testsieve/README.md). Algebraic q, logI 16 and J 32,768, limits 200M and 300M, lpb 33/34, mfb 64/96. Each candidate takes the same 13 windows of width 10,000 across 80M–920M, alternating first position. The outer queue watches for LA and STOP. Each external command is separately gated.

The output `runs/c206_prefix_sieve/comparison.md` prices each candidate at a common start and three illustrative raw relation targets with qmax/qmin ≤ 6.5. The [calculation](cost.py) uses interpolation within the sampled band, without extrapolating past it. Check the estimated differences against timing noise, duplicate rates, extra optimization and test costs, and relative costs of the two GPUs. The paired results and source polynomials are also saved in `runs/sieve_history/`.

```sh
d=measurements/20261213_stopping
nice -n 19 python3 -B "$d/prefixes.py"
python3 -B "$d/run.py" launch
python3 -B "$d/run.py" status
tail -f runs/rotation_replay/queue.log
```

Use the shared `runs/rotation_replay/STOP` file to stop the queue. Clear it and use the same launch command to resume. The original December 12 queue command operates on the earlier jobs.

After checking hashes we removed the generated prefix inputs, imported hit lists, e0 text and rankings, GPU pools, temporary host scorer and the two generated sieve factor bases. The original hit archives and all comparison data remain. Recreate the prefix inputs with `prefixes.py`. Use fresh output directories for a full GPU rerun since completed jobs are skipped.

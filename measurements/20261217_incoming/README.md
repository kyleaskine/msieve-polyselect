# Six completed searches, December 17

The archives passed zstd integrity testing. The [CPU scan](scan.py) checked the SHA-256 and record count of every hit file, the saved output hashes of top-level checkpoints where the outputs were present, and the counts after deduplication by coefficient. All effort-zero shortlists were found among the 7,717,047 unique hits. The winners below are the exported model winners. No GPU replay or test sieve was run.

## Winner ranks and time

Ranks are one-based within a job. Q is the [raw rotation approximation error](../20261212_rotation_proxy/README.md), with smaller values better. The e0 and seed columns give effort-zero rank and effort-50 parent rank. Breadth ranks families by their highest breadth score.

| Job | Unique hits | Q rank | e0 | Seed | Breadth | Winning coefficient | Stage 1 | Hit appeared |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| [C137](c137-ad7333dc0df3ddf3.json) | 31,276 | 801 | 21 | 22 | 1 | 420 (1/1) | 15 s | 73% |
| [C159](c159-c782494e8ccea47b.json) | 748,903 | 3,057 | 45 | 49 | 2 | 7,560 (3/7) | 27.8 min | 32% |
| [C177](c177-74c86fb12d075b1f.json) | 1,347,021 | 3 | 123 | 2 | 1 | 166,320 (6/9) | 3.62 h | 56% |
| [C189](c189-821aa570f86b8044.json) | 2,055,284 | 48 | 347 | 2 | 1 | 554,400 (4/4) | 13.91 h | 79% |
| [C193](c193-127eafd2cc57d57d.json) | 1,589,406 | 6 | 2 | 3 | 3 | 138,600 (1/4) | 14.84 h | 10% |
| [C197](c197-fdb2bc95e14bf422.json) | 1,945,157 | 5 | 1 | 1 | 1 | 415,800 (3/5) | 19.67 h | 50% |

Timing uses logged RTX 5080 stage 1 seconds by coefficient. We approximate the elapsed fraction of the winning coefficient by its fraction of enumerated roots using the [factory counter](../20261213_stopping/position.cpp). The JSON position field is within that coefficient only. Checkpoint records put C193's hit between 1:26:05 and 1:26:18 after the first log line. It was in the first coefficient, which finished in 2.74 hours. The subsequent three coefficients took 12.11 hours. C197's last two took 8.33 hours after the winning coefficient. These are possible savings with hindsight. Rerunning shorter prefixes would test whether the changed shortlist still produces the same result.

## What to test

- C193 is the first prefix replay to try. C197 is the second. Their [November tracker](../20261115_as3366/tracker_all.py) residuals were at the 94th and 96th percentiles respectively. C159, C177 and C189 were at 43, 68 and 43. C137 falls outside the sample size range.
- C189 is the control for stopping too soon. The winner came from the last coefficient and scored 2.18% above the best exported family from the earlier coefficients. Reducing e0 retention from 1,000 to 300 would have dropped this winner.
- The four C177–197 winners ranked in the top 50 by Q. Q ≤ 0.001 retained 85,437 of 6,936,868 hits (1.23%) and 62 of 64 depth families. The 0.005 threshold retained 406,730 (5.86%) and all 64. These are retrospective survival counts under the original selection, with no score for most discarded hits.
- C137 used a narrower 200/40/4 funnel. Its winner had Q = 0.001843 and would miss the tighter cutoff. C159 passed at 0.000298, but only 10 of 16 depth families passed 0.001. Across all six runs the two cutoffs retained 73 and 82 of 84 depth families. Keep full searches as controls for any preview.
- In the five jobs with 300 parents the previously tested adjustment exp_E + 0.1 log2(|multiplier|) increased depth families among the first 50 from 56 to 61 of 80. The effect came mainly from C189 (8 to 11). This does not estimate the quality of a truncated search.

## Reproduction

Run from the project root. Use a fresh scratch directory for extraction. The source archives in results/ are unchanged. The six reports can be regenerated with the following commands.

```bash
mkdir -p runs/dec17 build/dec17
for f in results/c{137,159,177,189,193,197}-*.tar.zst; do
    zstd -qt "$f" && tar --zstd --no-same-owner -xf "$f" -C runs/dec17 || exit 1
done
g++ -O2 -std=c++17 -Isrc -Ibuild measurements/20261213_stopping/position.cpp build/libps_host.a -lgmp -fopenmp -o build/dec17/position
nice -n 19 python3 -B measurements/20261217_incoming/scan.py runs/dec17/c*
```

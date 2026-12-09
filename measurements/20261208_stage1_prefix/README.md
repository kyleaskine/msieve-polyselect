# Stage 1 batch inversion on the RTX 5070

The reverse pass grouped consecutive special-q roots by comparing running products. Two different q values can produce equal products when the second q² is the Montgomery identity modulo p². The fix groups records by the q value used in the forward pass.

## Correctness

The device replay used the three production CUDA kernel entry points on the same inputs as `check_equal_prefix_transforms` in `tests/test_stage1.cpp`. The first two rows use adjacent C116 records at leading coefficient 840, p = 29,893 and q = 21,436,883. The expected residue solves q² × offset + qroot ≡ start (mod p²). The third row uses a 64-bit modulus, with a skipped non-coprime q followed by two roots of a wide q.

| Device result | Before | Fixed and expected |
| --- | ---: | ---: |
| C116, 32-bit output, second residue | 37,985,639 | 142,987,898 |
| C116, 64-bit output, both offsets for the second root | −855,605,810 and 37,985,639 | −750,603,551 and 142,987,898 |
| 64-bit modulus, four slots | 2, 954,466,307, −1,908,903,481, 477,291,407 | 2, 0, −1, −2 |

All six steps of `make gate-stage1` passed. The C157 and two C194 golden comparisons reproduced 12,739, 314 and 631 polynomials respectively. The suite also exercised all capacity replay paths, one and three lanes, and CPU comparisons on narrow, wide and extended q ranges. All 11 host test programs passed. [GPU gate results](gate.txt)

## Timing method

Both executables used the production Makefile, CUDA 13.5, GCC 13.3 and `sm_120`. The baseline is commit `c4d3082f9084065142e82fedf04b47f1105fcc24` (build `350d8052768a`). The fixed build is `f0014c085fd6`. Only `src/stage1/trans.h` differed among production sources.

The C116 measurement used AS3373380, leading coefficient 420, p up to 34,816 and q from 4,294,967,296 through 4,494,967,296 (`--no-q-bound`). With one offset per progression (`--aprog 1`), the transform writes 32-bit keys. With three offsets (`--aprog 3`), it writes 64-bit keys. The otherwise identical inputs exercise the two wide-q kernels whose register allocations increased from 56 to 64 and 72 to 80, respectively.

The C116 input was `44315228585958642372286835717418890431724866847944929343445769290059107953317744789117930379761248196675517560350581`. The C194 measurement used N from `fixtures/stage1/c194_60060_q1e8.json`, leading coefficient 60,060, q from 100,000,000 through 102,000,000, and the default offset count. This exercises the usual C194 path with q below 2³².

After one warm-up per build and workload, six interleaved pairs alternated which build ran first. Two-lane wall times include context setup, search and hit export, measured with `/usr/bin/time` after the GPU idle check. Separate one-lane Nsight Systems runs summed CUDA kernel durations for the transform, with one lane to remove overlap between batches. Each invocation used a fresh run directory.

For each workload, run `polyselect stage1 --n N --min-coeff AD --max-coeff AD --qmin LO --qmax HI --run-dir DIR --lanes 2` with the settings above, after `sh tests/gpu_free.sh`. To reproduce the kernel timings, change to one lane, trace CUDA with `nsys profile -t cuda --sample=none --cpuctxsw=none`, export the report to SQLite, and sum `end - start` for the named transform in `CUPTI_ACTIVITY_KIND_KERNEL`.

## Results

The paired change is the median of the six within-pair percentage changes in elapsed time. Each build's median is calculated separately.

| C116 wide-q measurement | Before median | Fixed median | Paired change | Range across pairs |
| --- | ---: | ---: | ---: | ---: |
| 32-bit keys, full command | 5.550 s | 5.505 s | +0.08% | −7.28% to +7.38% |
| 32-bit keys, transform only | 408.3 ms | 454.6 ms | +11.10% | +10.46% to +13.18% |
| 64-bit keys, full command | 7.950 s | 7.975 s | −2.13% | −4.59% to +3.34% |
| 64-bit keys, transform only | 1,313.0 ms | 1,316.3 ms | +1.21% | −1.47% to +2.64% |

Both builds processed all 6,231,791 q roots. Their exported hit files were byte-identical on every run, with 11,946 polynomials for one offset and 47,350 for three. The 32-bit-key transform took longer in every pair, roughly 46 ms extra over 580 launches. End-to-end timings varied in both directions. [C116 timings and hit hashes](c116.tsv)

On the narrow-q C194 slice, end-to-end medians were 8.59 s before and 8.62 s after. The median paired change was +0.34%, with pairs ranging from −5.27% to +6.44%. Every run processed 82,715 q roots in 1,622 batches and exported the same 134 polynomials byte for byte. [C194 timings and hit hashes](c194.tsv)

The temporary baseline build, run directories and Nsight traces were discarded after extracting the tables. The input windows, commands and build identities above reproduce the measurements.

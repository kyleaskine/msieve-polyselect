# Short-batch Stage 1 transform on AS4788

Experiment 3 uses the packed collision engine in both arms. The baseline
uses the existing GPU transform from commit `5d84d04705a5`. The candidate
uses a separate pp64/r64 kernel when a batch has one to three distinct q
values. It passes the ends of consecutive q groups as kernel arguments
and clips them to the existing tile boundaries. A thread keeps the valid
prefix products in scalar registers, inverts the final product once per
p and tile, and walks back to the individual inverses. This removes the
general kernel's use of the output buffer for prefix scratch. The general
kernel handles larger batches and the two pp32 output variants.

Both arms use the existing launch geometry, gcd checks, wide modular
reductions, progression groups and collision processing. Builds and
experiments use the same measurement executable, whose SHA-256 here was
`c9320634ee086520f67b1479fc535ff5b3b02a20fe908cea5bdcaed0c88afed6`.
CUDA 13.5.37 compiled it for the RTX 5070 at sm_120.
[Short transform source](../20261208_stage1_collision_replay/short_transform.cuh)

## Batch distribution

The CPU survey uses the production factory and batch partitioning for
AS4788 C217, coefficient 332,640, stage 1 norm 9.796855987424675e32,
with automatic offset counts. Each interval includes both endpoints.

| q window | q roots | Batches with one distinct q | Two | Three | More than three |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100,000,000–100,500,000 | 10,605 | 52 | 24 | 889 | 0 |
| 1,000,000,000–1,000,500,000 | 8,990 | 42 | 33 | 743 | 0 |
| 4,294,967,296–4,295,967,296 | 16,000 | 125 | 85 | 1,245 | 0 |

The surveyed windows all fit the specialization. Three-group batches
made up 86–92% of each slice. [Raw histogram](shapes.tsv)

## Arithmetic checks and compilation

The new host and CUDA checks solve the modular equation independently
with 128-bit products. They cover all three group counts, narrow and
wide q, repeated roots, noncoprime slots, a valid zero residue, clipped
and empty tiles, one, two and five offset planes, and both single-plane
windows. They also compare every output slot against the general
transform, including guard slots belonging to an adjacent progression
group. [Exact check source](../20261208_stage1_collision_replay/short_cases.cuh)

The production host `test_stage1` suite also passed, including the
equal-prefix regression.

| Kernel | Narrow q registers | Wide q registers |
| --- | ---: | ---: |
| General pp64/r64 | 64 | 64 |
| One group | 56 | 56 |
| Two groups | 64 | 64 |
| Three groups | 64 | 72 |

ptxas reported zero spill loads, spill stores and stack bytes for every
row. [Compiler resource counts](registers.tsv)

On the real narrow and wide slices, the two GPU kernels produced identical
keys for all 965 and 1,455 batches respectively. The search emitted
9 raw collisions at narrow q and 12 at wide q. In the C194 fallback
check, 29 of 1,622 batches took the short path and 1,593 took the
general path. The run reproduced the archived packed engine's 134
collisions and hashes. On the forced two-plane C194 case, 36 of 167
batches took the short path and the run reproduced all 16 collisions.
[Correctness logs](correctness.txt) · [C194 batch histogram](fallback-shapes.tsv)

## Two-lane wide-q timing

| Measurement | General | Short |
| --- | ---: | ---: |
| Median Stage 1 wall time | 15.45 s | 15.02 s |

The short kernel won all six interleaved pairs. The median within-pair
change was −2.74%, ranging from −3.65% to −1.19%. The warm-ups and timed
runs had identical per-lane collision hashes and polynomial hashes. Every
batch in this slice used the specialization in the short arm.
[Raw wall times and polynomial hashes](wall.tsv)

## One-lane wide-q transform time

The median CUDA transform time was 3.760 s for the general kernel
and 3.353 s for the short kernel. The median within-pair change was
−10.83%, ranging from −10.90% to −10.72% across six pairs. These
times sum all transform launches for the coefficient in a one-lane
trace. The paired two-lane benchmark above measures the coefficient's
wall time with CUDA tracing disabled. The narrow and middle C217 slices
establish batch coverage. The paired performance measurement covers the
wide slice. [Paired transform times](transform.tsv) · [Profile phases](phases.tsv)

## Reproduction

```sh
d=measurements/20261208_stage1_collision_replay
sh "$d/build.sh"
build/collision-replay/replay short-host-test
python3 "$d/run.py" survey runs/short-transform-survey
python3 "$d/run.py" check runs/short-transform-check --short-transform \
  --workload c217-low --workload c217
python3 "$d/run.py" check runs/short-transform-fallback-check --short-transform --workload c194
python3 "$d/run.py" timing runs/short-transform-wall --short-transform --workload c217
python3 "$d/run.py" profile runs/short-transform-profile --short-transform --workload c217
python3 "$d/profile.py" runs/short-transform-profile
```

The correctness arm computes both transforms on identical GPU inputs and
checks keys before running the packed collision path. The wall-time arm
warms both modes and alternates six two-lane pairs. A separate one-lane
profile does the same to measure CUDA transform time without cross-lane
overlap. Every timed arm checks raw collision and polynomial hashes.

## Production port

Production selects the specialization for pp64/r64 batches with high q
words and one to three q groups. Narrow batches and larger batches use
the general transform. The packed collision engine is used after either
kernel. The benchmark generator selects its own transform so its
packed arm still measures the general kernel after integration.

The production regression prefills single-plane slots before the
transform and keeps adjacent-group guard slots. It checks exact modular
residues and compares the whole buffer to the general transform. An
isolated build with the noncoprime zero stores removed failed the new
`offset == 0` check.

Build `65677cd252d2` passed all 11 host test programs and all six
`gate-stage1` groups. The GPU hit files matched the exact CPU reference
byte for byte on the wide slice at 3 × 2³² and the slice at 10× the
formula's q bound. [Integrated gate log](integrated-gate.txt)

```sh
make -j8 BUILD=build/short-transform-integrated all test
sh tests/gpu_free.sh &&
  WORK=build/short-transform-integrated/gate-stage1 make BUILD=build/short-transform-integrated gate-stage1
```

The production driver also replayed the wide C217 slice on two lanes.
It processed 16,000 q roots in 1,455 batches and published 12 polynomials
from 12 collisions. For comparison with the timing harness, remove the
`n:` header and separating blank line from each `hits.ms` record, sort
the records bytewise, and hash them with one trailing newline per
record. The resulting SHA-256 was
`c9cc65fbc0fba213d2d7ee435f286419b29f587e8502cdb182891c1a7cfcdb00`,
matching all seven packed runs in [wall.tsv](wall.tsv).

```sh
d=measurements/20261208_stage1_collision_replay
b=build/short-transform-integrated
printf '332640\n' > "$b/as4788-coeff.txt"
sh tests/gpu_free.sh &&
  "$b/polyselect" stage1 --n "$(cat "$d/as4788-n.txt")" \
    --coeff-list "$b/as4788-coeff.txt" --stage1-norm 9.796855987424675e+32 \
    --qmin 4294967296 --qmax 4295967296 --lanes 2 \
    --run-dir runs/short-transform-integrated-c217
```

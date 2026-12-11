# Collision replay by special-q root record

Experiment 2 in the standalone plan. The reference is commit `5d84d04705a5`.
The experiment builds its own executable from a generated copy of the
production CUDA backend. The coefficient search, progression generation,
transform launches, packed reference and polynomial expansion come from the
repository code. In comparison mode both prototypes consume the exact
device buffer that the packed engine just read. Nothing is copied to disk
between the transform and the three engines.

Measured on the RTX 5070 at sm_120 with CUDA 13.5.37. The replay executable's
SHA-256 was `8ca84013af440c294cdc4036aab845dda3953a2be92eea7c7a1cb9279e6754fb`.

## Workloads

| Workload | Leading coefficient | Inclusive special-q range | Stage 1 norm |
| --- | ---: | --- | --- |
| C194 reference | 60,060 | 100,000,000–102,000,000 | Default for the fixture |
| AS4788 C217 | 332,640 | 4,294,967,296–4,295,967,296 | 9.796855987424675e32 |

The C194 input comes from the existing stage 1 fixture. The C217 window
starts at 2³² and uses the saved local run's coefficient and norm. The
correctness run also forces two planes on the first 100,000 of the C194
window. The two main slices use automatic offset counts.
[C194 fixture](../../fixtures/stage1/c194_60060_q1e8.json) · [C217 input N](as4788-n.txt)

## Replay methods

- **Packed** uses the current scatter, per-bucket filter, radix sort and exact
  emitter, including its original buffer growth and readback.
- **Buckets** stores one 32-bit transform entry index per populated slot.
  It assigns each q-root record a separate range of buckets. Successive
  chunks append to those same buckets across the whole buffer. The host
  grows the slot capacity and replays scatter when any bucket overflows.
  A block sorts the fingerprints within each bucket and checks matching
  entries against their original keys. Very hot buckets use an exact
  pairwise scan. Each emit uses the original record index and tests gcd.
- **Counting** divides a 16 MiB table into disjoint sections for the q-root
  records. It marks a second arrival with the second bit of the cell,
  compacts every entry in a repeated cell and groups survivors by a
  fingerprint of the key and record index. Each final comparison verifies
  both the key and record and tests gcd.

The record index for global entry t is `(t % plane) / num_entries`, the
same index used by the packed emitter. It is common to all planes and
distinguishes roots that share a numerical q. Every engine skips zero
keys and keeps multiplicity. The correctness run compares sorted
`Found` multisets per batch. The synthetic input also uses an
independent host enumeration for its expected multiset.

| Correctness input | Batches | Special-q roots | Raw collisions |
| --- | ---: | ---: | ---: |
| C194 | 1,622 | 82,715 | 134 |
| AS4788 C217 | 1,455 | 16,000 | 12 |
| C194 forced two planes | 167 | 4,160 | 16 |
| Synthetic | 1 | 3 | 17 |

Every batch matched. All C217 batches used wide q. All batches in the
two-plane run used multiple offsets. The synthetic run forced a filter
alias, bucket growth, packed candidate growth, and found-buffer growth in
all three engines. It checked cross-chunk and cross-plane pairs, repeated-q
records, multiplicity and rejection of noncoprime p. [Raw correctness output](correctness.txt)

## Two-lane wall time

| Workload | Packed median | 4-byte buckets median | Counting median |
| --- | ---: | ---: | ---: |
| C194 | 8.01 s | 16.89 s | 17.17 s |
| C217 | 16.93 s | 23.44 s | 24.87 s |

Relative to packed in the same round, the median ratios were 2.11× for
buckets and 2.13× for counting at C194, and 1.42× and 1.47× at C217.
Both prototypes were slower in every round. All 42 invocations, including
warm-ups, reproduced each workload's per-lane raw collision hashes and
polynomial hash. [Paired times and output hashes](timings.tsv)

## Memory per lane

| Collision scratch | C194 | C217 |
| --- | ---: | ---: |
| Packed | 751.8 MiB | 752.3 MiB |
| 4-byte buckets | 175.4 MiB | 175.5 MiB |
| 16 MiB counting filter and its verifier | 579.2 MiB | 580.3 MiB |

Every lane has about 267 MiB of common transform and q buffers in
addition to the collision scratch above. The prototype timing runs also
retain 144.8 MiB per lane in unused packed-engine device buffers because
the harness reuses the lane's wait events and pinned staging. Shared
coefficient buffers and CUDA context memory are outside these totals.
The counting filter retained 40.24% of the C194 entries and 40.34% of
the C217 entries, with a maximum of about 14.1 million survivors in
one batch. The survivor arrays and radix sort account for most of its
memory.

## One-lane profiles

Device times are summed by phase after the first transform launch. The
bucket verifier sorts and emits in one kernel. The packed and counting
emitters verify the full key, q-root record and gcd in their emit kernel.
Launch time below is CPU time in the CUDA launch API.

| Workload | Engine | Clear | Partition | Filter and sort | Verify and emit | CUDA launches | Launch API |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C194 | Packed | 1.8 ms | 2.712 s | 1.514 s | 0.012 s | 14,597 | 0.416 s |
| C194 | 4-byte buckets | 1.5 ms | 3.869 s | Fused | 9.652 s | 17,839 | 0.312 s |
| C194 | Counting | 21.9 ms | 1.640 s | 11.510 s | 0.281 s | 43,791 | 0.720 s |
| C217 | Packed | 1.6 ms | 2.461 s | 1.375 s | 0.010 s | 13,093 | 0.299 s |
| C217 | 4-byte buckets | 1.3 ms | 2.501 s | Fused | 8.804 s | 16,000 | 0.276 s |
| C217 | Counting | 16.1 ms | 1.412 s | 10.139 s | 0.243 s | 39,283 | 0.561 s |

The packed engine spent 4.226 s in partition and filter/sort at C194,
close to the older 4.21 s profile. Bucket verification alone took
9.65 s at C194 and 8.80 s at C217. Counting reduced partition time by
about a second on both slices, while the main radix-sort kernel alone
took 8.01 s and 7.04 s respectively. The two-lane results favor the
packed engine for throughput on both slices. The 4-byte buckets saved
76.7% of collision scratch on both. [Phase times and launch counts](phases.tsv)

## Reproduction

From the repository root with fresh output directories:

```sh
d=measurements/20261208_stage1_collision_replay
sh "$d/build.sh"
python3 "$d/run.py" check runs/collision-replay-check-final
python3 "$d/run.py" timing runs/collision-replay-wall
python3 "$d/run.py" profile runs/collision-replay-profile
python3 "$d/profile.py" runs/collision-replay-profile
```

The timing run warms each engine on each workload, then runs all six
orders of the three engines with two lanes. Each run checks its raw
collision hashes and polynomial hash against the packed warm-up. A
separate one-lane profile measures kernel phases and launch calls without
overlapping lanes. The reported buffer sizes count the high-water marks
of the individual engines' allocations and the common per-lane buffers.

## Follow-up with the full table per record

Astra's CPU replay of the first real batch found the following survivor
rates. The follow-up asks whether the smaller survivor sort pays for the
extra table clears and launches.

| First batch | q-root records | Split table | Full table per record |
| --- | ---: | ---: | ---: |
| C194 | 51 | 40.38% | 1.01% |
| C217 | 11 | 39.79% | 4.52% |

The `count-full` arm reuses a single 16 MiB table per lane. Each q-root
record clears it, marks repeated cells across all its offset planes, and
appends survivors to a batch-wide array. A block prefix sum reserves
one output span per block with survivors. Clears, marking and appends
are ordered on the same lane stream. The host reads the survivor count
once per batch. The existing counting path then sorts once for the batch
and uses the exact emitter. Collisions remain separated by q-root record
index and include every coprime p pair.

`--full-count` checks the raw collision multiset per batch on both
slices, with an extra forced two-plane C194 check. It warms the two
engines and alternates their order across six two-lane rounds. The logs
include total and peak survivors, scratch bytes, and collision and
polynomial hashes. Judge the result on paired Stage 1 wall time. Use the
one-lane profiles to break down any change.

```sh
d=measurements/20261208_stage1_collision_replay
sh "$d/build.sh"
build/collision-replay/replay host-synthetic
python3 "$d/run.py" check runs/collision-replay-full-check --full-count
python3 "$d/run.py" timing runs/collision-replay-full-wall --full-count
python3 "$d/run.py" profile runs/collision-replay-full-profile --full-count
python3 "$d/profile.py" runs/collision-replay-full-profile
```

The host synthetic check validates record indexing and deliberate aliases,
and enumerates the expected collision multiset. The GPU synthetic check
compares against that multiset, checks the survivor count and forces
found-buffer growth. A singleton in one record aliases a repeated cell
from an earlier record if the table is reused without clearing.

### GPU correctness and survivor counts

The follow-up ran on the RTX 5070 using replay executable SHA-256
`57f9fc6760c5e6ff13ecd09fd8489b99a6a6dfad012979210de69497f8b4691c`.
The GPU synthetic case matched all 17 expected pairs, kept the expected
12 full-table survivors and forced a found-buffer replay. Every real
batch matched the packed collision multiset, including the C217 batches
above 2³² and the forced two-plane C194 run.

| Correctness input | Batches | Raw collisions | Full-table survivor rate | Peak collision scratch per lane |
| --- | ---: | ---: | ---: | ---: |
| C194 | 1,622 | 134 | 1.01% | 159.4 MiB |
| C217 | 1,455 | 12 | 4.59% | 197.9 MiB |
| C194, two planes | 167 | 16 | 2.00% | 167.0 MiB |

Rates use all transform entries across each slice. Scratch includes
survivor storage, sorting and the table. [Raw correctness logs](full-correctness.txt)

### Two-lane results

| Workload | Packed median | Full-table median | Median paired change | Paired range |
| --- | ---: | ---: | ---: | ---: |
| C194 | 8.18 s | 10.11 s | +22.49% | +14.59% to +32.33% |
| C217 | 15.59 s | 16.39 s | +4.75% | +3.86% to +6.98% |

Packed won all six timed pairs on each slice. All 28 invocations,
including warm-ups, reproduced each workload's per-lane raw collision
hashes and polynomial hash. The GPU guard delayed starts while it
detected msieve linear algebra. The lower survivor rate improves on
the split-table prototype. Packed still gives the best Stage 1 wall
time on both workloads, which closes the collision throughput experiment.
[Paired times and output hashes](full-timings.tsv)

### One-lane profiles

| Workload | Engine | Clear | Partition | Record selection | Filter and sort | Verify and emit | CUDA launches | Launch API |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C194 | Packed | 0.002 s | 2.765 s | — | 1.515 s | 0.012 s | 14,595 | 0.280 s |
| C194 | Full table | 0.771 s | 1.379 s | 1.231 s | 0.221 s | 0.008 s | 204,357 | 2.294 s |
| C217 | Packed | 0.002 s | 2.526 s | — | 1.404 s | 0.011 s | 13,093 | 0.304 s |
| C217 | Full table | 0.150 s | 1.193 s | 1.031 s | 0.566 s | 0.016 s | 66,919 | 0.988 s |

The full table saved 0.68 s of collision-engine device time on C194
and 0.99 s on C217. CPU time in the CUDA launch API increased by
2.01 s and 0.68 s. The one-lane C217 trace finished in 16.59 s with
the full table and 17.97 s with packed. There was one profiled run per
arm. The six two-lane pairs are the throughput comparison.
[Phase times and launch counts](full-phases.tsv)

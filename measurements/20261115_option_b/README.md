# M9: a bound on Option B (2026-11-15)

The user's direction after M7 (STANDALONE_PLAN.md, "After M7"): cut stage 1 time,
starting with Option B. Build Option B only if a bound shows at least 10% of stage 1.
**The packed-slot design's bound is 14.8% of the C194 slice's wall time** (32.10 s
against 37.67 s, every pair within 0.04 s of the mean), with the transform's value array
dropped. Keeping that array gives 10.3%. Both clear the 10% rule. **Built, it saves the same
14.8%** (32.10 s against 37.66 s; "The real build", below), with the hits and msieve's
dedup and matched counters unchanged.

## Option B, and why this measures a different design

msieve-s's Option B (`FUSED_TRANS_SCATTER_PLAN.md`, in msieve-s's history before commit
b41d4c3) has three parts:
- drop the transform's output arrays (the root array and the value array);
- have the transform write each entry straight into its bucket;
- store (key, value) pairs in 12-byte bucket slots, and have the match count walk
  buckets instead of rescanning the transform's output.

Its first step, Option A, put the bucket writes inside the transform. It failed: the
transform went from 56 to 72 registers, each launch took 116% longer, and the whole batch
was 25% slower. Option B includes that same fusion, so it starts from a loss, and its
wider slots add 50% to the scatter's bytes. The scatter is limited by L2 throughput.

At the C194's sizes what Option B would remove is real memory traffic. A batch holds 51
special-q of about 686k entries each, so 35M entries. That makes the root array 280 MB,
the value array 140 MB and the bucket arrays 320 MB, far more than the L2. Per batch, the
transform writes 420 MB, the scatter reads 280 MB, and the match count
(`count_and_store`, 9–10% of device time) reads the 280 MB again to find the few
thousand entries whose keys survived the filter.

**The packed-slot design** keeps the transform and the scatter apart (no fusion, no
register cost) and keeps 8-byte slots:
- **The bucket comes from h = key × mix mod 2^key_bits**, a bijection on key_bits-bit
  keys. The bucket is h's top 14 bits, so a slot needn't store them.
- **The slot stores h's low key_bits − 14 bits, with the entry's index above them.** The
  filter hashes only those low bits. It keeps every key that shares its hashes with
  another, as now, so no collision is lost.
- **After the filter**, the survivors are sorted by h. Each run of equal h gives its
  entries straight from their indices: the special-q from the index, p from the
  coefficient's progression tables or the value array.
- **Gone:** the dedup, the secondary hash, the match count and its arena, and one host
  wait per batch. Without the value array, the transform's 140 MB value store goes too.
- **The bit budget** is key_bits − 14 + log2(entries):
  - C194: p up to 16.7M, key_bits 49, 35M entries: 35 + 26 = 61 of 64.
  - C207 (the user's C208 job's N, a_d 2162160): p up to 31.9M, key_bits 51: 37 + 26
    = 63.
  - A batch that doesn't fit would take the current path, so nothing is lost; the
    batch limit could also drop to 2^25 entries.

## What is measured

`variants.py` builds six throwaway copies (`build/optb/<name>`); the tree is unchanged:

| variant | change | measures |
|---|---|---|
| base | none | the control (byte-identical to `build/polyselect`) |
| nopout | the transform skips the value store | what the value array costs the transform |
| nostore | the transform's final stores guarded by a value never matched (its arithmetic kept: 64 registers, as base) | what all its stores cost: what a fusion could save in the transform at best |
| noload | the scatter makes keys from the thread index | what loading the root array costs the scatter |
| packed | the packed-slot design up to the sorted survivors, then the batch ends; no value store | an upper bound on the design: the real one adds a pair emit over a few thousand survivors |
| packed_pout | packed, with the value store | the same, keeping the value array |

`run_all.sh` runs three things, each run gated by `tests/gpu_free.sh`:
1. the lanes A/B again (`../20261114_stage1_gaps/runs_c194_4.tsv`), since the third
   ran under heavy load;
2. nsys of each variant on one lane, on the C194 golden's a_d 60060 with special-q 1e8
   to 1.02e8 (`kernels_<variant>.txt`);
3. a wall-time A/B of base, nopout, packed and packed_pout, five rotating rounds on the
   C194 slice (1e8 to 1.1e8) at the defaults (`runs_ab.tsv`).

**Decision rule** (the user, 2026-11-15): if packed is at least 10% faster than base on
the wall clock, build the design for real. Every gate stays: `make gate-stage1`
against the goldens, the CPU reference, and the tiny capacities. Under 10%, wait for the
user.

## Results (2026-11-15, from 06:04)

The user's msieve linear algebra ended at about 06:04, and `run_all.sh` ran from then
until 06:44. `ecm -pp1` ran at nice 0; the 1-minute load was 1.8–2.8. The lanes A/B
comes first (`../20261114_stage1_gaps/`, fourth A/B).

### Wall time (`runs_ab.tsv`)

Five rounds, the arms' order rotating, the C194 slice (8,196 batches) at the defaults
(two lanes, polling):

| variant | wall s, mean of 5 (range) | vs base, paired | the pairs | CPU per run |
|---|---:|---:|---|---:|
| base | 37.67 (37.65–37.73) | | | 18.8 s |
| nopout | 36.09 (36.04–36.15) | −1.58 s (−4.2%) | −1.58, −1.53, −1.62, −1.56, −1.63 | 18.2 s |
| packed_pout | 33.78 (33.74–33.81) | −3.90 s (−10.3%) | −3.93, −3.90, −3.85, −3.91, −3.90 | 16.3 s |
| packed | 32.10 (32.07–32.13) | −5.57 s (−14.8%) | −5.60, −5.54, −5.57, −5.55, −5.61 | 15.6 s |

base matched the golden (631 hits, hits.log `893056bd…` in all five runs). The other
variants emit no hits, by design. base's 37.67 s equals the lanes A/B's poll2s
(37.78 s), the same build an hour apart.

### Device time (`kernels_<variant>.txt`)

nsys, one lane, special-q 1e8 to 1.02e8 (1,622 batches). Milliseconds of device time:

| variant | busy | idle | transform | scatter | filter | match count | the rest |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 7,068 | 916 (11.5%) | 2,080 | 2,721 | 1,494 | 718 | 55 |
| nopout | 6,746 | 902 (11.8%) | 1,758 | 2,722 | 1,494 | 722 | 50 |
| packed_pout | 6,340 | 567 (8.2%) | 2,075 | 2,724 | 1,508 | none | 33 |
| packed | 6,021 | 566 (8.6%) | 1,764 | 2,717 | 1,508 | none | 32 |
| noload | 5,613 | 552 (8.9%) | 2,084 | 2,451 | 1,066 | none | 12 |

- **The value store is 15% of the transform** (322 ms of 2,080). Without it the
  transform runs no faster per instruction; it just writes 4 bytes less per entry.
- **The match count and its dedup and secondary hash are 760 ms**, 10.8% of the
  device time. The packed design drops them all and needs no new kernel before the sort
  (scatter +0 ms, filter +14 ms).
- **One wait less per batch**: idle falls from 11.5% to 8.6% on one lane. That is 350 ms
  on this slice, part of the wall gain beyond the kernels.
- packed's 14.8% of device time saved (1,047 ms of 7,068) equals its wall gain (14.8%).
- **noload**: the scatter's load of the root array is only 10% of its time (270 ms). The
  scatter is limited by its random 8-byte stores into 320 MB of buckets, so narrower
  slots, not fewer loads, would be the next lever there. Its keys (from the thread
  index) never collide, so its filter time doesn't compare.
- **nostore measured nothing.** Guarding the transform's final stores left its scratch
  stores (the running products of q², written into the root array), so the batches'
  keys were those products. Most of them are equal, so every batch had about 27 million
  matches (the run took 87 s). Its transform alone took 2,160 ms, more than base's: the
  guard's volatile load costs more than the stores it skips. It bounds nothing. The
  failed Option A already showed what fusing costs.

### What it means

- The packed-slot design clears the 10% rule with or without the value array. Without
  it, p comes from a per-coefficient table indexed by the entry's position (the
  transform's layout is plane, special-q, group, root, p), which costs one lookup per
  survivor. That is the version to build.
- What the real design adds to the bound: a pair emit over the sorted survivors (about
  1,200 a batch here), which reloads each one's key from the root array to confirm
  equal keys. Survivors are under 0.01% of the entries, so it should cost well under 1%.
- msieve-s's Option B (a fused transform and 12-byte slots) would have paid the 25%
  fusion cost before saving this.

## The real build (2026-11-15, from 07:01)

The design as built in the tree (`src/stage1/stage1_gpu.cu`; STANDALONE_PLAN.md, M9):
- the scatter stores the packed slots;
- the filter writes each survivor's group key (bucket << hash_bits | its hash bits)
  and its index;
- a stable CUB pair sort, then `emit_collisions_kernel`, one thread per run of equal
  group keys. It reloads each entry's key from the root array, so only equal keys pair.
  It takes the special-q index and p from the entry's position, through a
  per-coefficient table of each entry's p. It also counts msieve's dedup and matched.
- The transform writes no values (`trans.h`'s `kValues`; the host reference still
  writes them).

`run_real.sh` copies `build/polyselect` to `build/optb/real`, profiles it as above
(`kernels_real.txt`), then runs `ab.sh` with `ARMS="base real"` (`runs_real.tsv`). The
load was 1.9–2.5.

| arm | wall s, mean of 5 (range) | vs base, paired | the pairs | CPU per run |
|---|---:|---:|---|---:|
| base | 37.66 (37.63–37.72) | | | 18.8 s |
| real | 32.10 (32.09–32.11) | −5.56 s (−14.8%) | −5.62, −5.58, −5.56, −5.52, −5.54 | 15.8 s |

- **The real build reaches the bound**: 32.10 s, as packed's 32.10 s. hits.log was
  byte-identical to base's in all ten runs (`893056bd…`, 631 hits).
- **Device time** (nsys, as above): busy 6,011 ms against base's 7,068 ms. The emit
  kernel is 11.9 ms over 1,622 batches, and the pair sort 17.3 ms (base's key sort:
  20.6 ms). The emit's end leaves a 32 µs gap before the read-back (52 ms in all), and
  idle is 9.2% on one lane, against packed's 8.6% and base's 11.5%.
- **msieve's counters are unchanged**: dedup 842,789 and matched 1,904,351 on the nsys
  slice, as base's. On the gate's goldens they equal msieve-s's own (C194 q1e8:
  4,256,212 and 9,619,347; C157: 17,344,960 and 35,196,261; the aprog2 slice:
  2,206,021 and 4,987,788). The filter's candidates are 0.04–1.4% fewer (C157:
  68,274,464 against 69,228,520), since it hashes h's bits where msieve hashed the
  key's own.
- `make gate-stage1` passed (0 failures). The three goldens' hit sets are identical,
  and so is the C157's under `--test-caps` (2 bucket, 2 candidate and 5 found-array
  replays, the hash cap in every batch). The five CPU-reference slices are byte for byte
  (pp32_r32, pp32_r64, pp64_r64, two offsets), and so are one lane blocking and three
  polling.

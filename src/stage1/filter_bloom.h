/* The collision filter's selection pass, as a cooperative launch.
 *
 * This is its own translation unit because cg::this_grid().sync() needs -rdc=true, and
 * measurement showed that flag is not free: compiling all of stage1_gpu.cu with it costs
 * 7.3% more registers over its 31 kernels and drops seven of them an occupancy class, one
 * from 24 warps to 16. The transform kernels there were tuned to 40-56 registers precisely
 * to sit above HEAD's occupancy class (STANDALONE_PLAN.md, 2026-12-19), and nothing about
 * the filter requires them to pay for it. Keeping the cooperative kernel here leaves that
 * translation unit compiled as before; nvcc device-links the two automatically.
 *
 * What it replaces: the bucket scatter and the per-bucket hash filter, two kernels and a
 * grow-and-retry loop over a 16 MiB table probed once an entry. What it produces is the
 * same thing those produced -- (sort key, entry index) pairs for a superset of the
 * colliding entries -- so the sort and emit_collisions_kernel after it are unchanged, and
 * the emit still rejects every false pair by exact key.
 *
 * Measured against the packed path on three windows: 1.242x, 1.268x and 1.086x of stage 1
 * wall time, 6 of 6 counterbalanced rounds each (measurements/20261221_bloom_pass2/).
 */
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace ps { namespace s1 {

/* The batch, as the filter reads it. The entry layout is trans.h's: an entry's index
   decodes to its special-q and p, which only the emit needs, so the filter never sees
   p_of_e, q or q_hi. */
/* plane must divide into entries exactly and num_records = plane / entries must divide
   into size exactly: the filter walks num_records * record_size entries, so anything the
   two truncating divisions leave over would never be looked at. bloom_filter_launch
   rejects an input that does not satisfy this rather than dropping the remainder. */
struct BloomFilterInput {
    const void *keys = nullptr; /* root_array */
    uint32_t key_bytes = 0;     /* 4 or 8, as batch_root_bytes gave it */
    uint32_t entries = 0;       /* entries a progression */
    uint32_t plane = 0;         /* num_specialq * entries */
    uint32_t size = 0;          /* entries in the batch, all planes */
};

/* Device buffers, owned and sized by the caller. tids/surv_h hold pass 1's survivors and
   tids2/groups2 pass 2's; a batch's peak was about 1.0M of 9.8M entries on C217, but a
   pathological batch can survive wholesale, so the caller sizes them to `size` unless it
   is prepared to grow and retry. */
struct BloomFilterBuffers {
    uint32_t *seen = nullptr;   /* bloom_filter_seen_words() words */
    uint32_t *dup = nullptr;    /* bloom_filter_dup_words() words */
    uint32_t *tids = nullptr;
    uint64_t *surv_h = nullptr;
    uint32_t *count = nullptr;  /* one word */
    uint32_t *tids2 = nullptr;
    uint64_t *groups2 = nullptr;
    uint32_t *count2 = nullptr;    /* one word */
    /* Pass 2's output buffers may be smaller than the batch -- the caller hands it the
       engine's candidate arrays -- so the filter bounds-checks its stores and counts what
       would not fit. *count2 keeps counting past the end, so the caller sees the true
       number and can grow and retry: no result is dropped silently. */
    uint32_t capacity2 = 0;
    uint32_t *overflow2 = nullptr; /* one word, set non-zero if capacity2 was exceeded */
};

std::size_t bloom_filter_seen_words();
std::size_t bloom_filter_dup_words();

/* The cooperative grid: every block must be co-resident, so the width is capped by warps.
   Queried once a device and cached. Returns 0 if the device does not support cooperative
   launch, has too little L2 to keep seen[] resident (see the .cu: the capability query
   alone admits cards the filter would run several times slower on), or cannot hold the
   kernel -- which is how the caller knows to use the packed path. On a 0, `why` (when
   given) is set to a static phrase naming which of the three it was, for the log: the
   three are not interchangeable to someone wondering why their box is slow, and every
   consumer card since Pascal passes the first. */
uint32_t bloom_filter_blocks(const char **why = nullptr);

/* log2(P), the hash-range slices one record is split into: the kernel uses it as a shift,
   so 3 means eight slices, not three. And R, the whole records grouped into one table
   fill, always at least 1. The two are exclusive: R is 1 whenever P is above 1. */
uint32_t bloom_filter_slice_bits(uint32_t record_size);
uint32_t bloom_filter_chunk_records(uint32_t record_size, uint32_t num_records);

/* Launches the filter and returns the launch's status; the caller reads *count2 for the
   number of survivors and sorts (groups2, tids2) by groups2 before emitting. */
cudaError_t bloom_filter_launch(const BloomFilterInput &in, const BloomFilterBuffers &buf,
                                cudaStream_t stream);

}} // namespace ps::s1

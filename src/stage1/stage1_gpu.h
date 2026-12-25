/* The GPU side of stage 1 (src/stage1/stage1_gpu.cu): msieve's transform kernels and
 * a collision engine that is msieve-s's Gerbicz engine (cub/collision_engine.cu) through
 * its filter and this project's packed slots after it, compiled into this binary with
 * the runtime API. Host code sees only this interface.
 *
 * The selection pass is the cooperative Bloom filter (src/stage1/filter_bloom.cu) unless
 * Stage1GpuOptions::bloom_filter is false or the device cannot launch it cooperatively,
 * in which case the bucket scatter and per-bucket hash described below run instead.
 * Stage1GpuOpen::filter names the one actually in use.
 *
 * No capacity drops. The reference clamps its found array at 999 hits per batch and
 * exits on candidate or value-match overflow; here every fixed-size buffer detects
 * overflow (each counter keeps counting past it) and the batch is redone with room for
 * the full count. The bucket table already grew and retried in the reference. The
 * hash-table cap and a cut in a slot's hash bits only change speed, never the result. */
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "stage1/search.h"

namespace ps { namespace s1 {

/* starting capacities; each grows when a batch needs more. Tests set tiny ones to make
   every replay path run (the hit set must not change). */
struct EngineCaps {
    uint32_t found = 1000;          /* FOUND_ARRAY_SIZE, counter slot included */
    uint32_t candidates = 1u << 22; /* CANDIDATE_CAP */
    uint32_t bucket_start = 0;      /* first per-bucket capacity; 0: msieve's estimate */
    uint32_t hash_words_max = 0;    /* cap on the filter's hash table words; 0: the device's */
    uint32_t hash_bits_max = 0;     /* cap on a slot's hash bits; 0: what the entry's index leaves */
};

struct Stage1GpuOptions {
    int dev = 0;
    uint64_t max_entries32 = 50000000, max_entries64 = 35000000; /* the batch capacity */
    EngineCaps caps;
    /* batches in flight (STANDALONE_PLAN.md, M7: lanes), each lane with a stream and
       buffers of its own; fewer if the free memory doesn't hold them */
    unsigned lanes = 2;
    /* how a lane's thread waits for the GPU: polling with short sleeps, or the context's
       blocking sync, which under WSL2 burns a core while it waits (the default polls:
       1% slower at two lanes, a quarter of the CPU) */
    bool poll_waits = true;
    /* the selection pass: the cooperative Bloom filter (src/stage1/filter_bloom.cu), or
       the packed-slot bucket scatter and per-bucket hash it replaces. Measured at 1.242x,
       1.268x and 1.086x of stage 1 wall on C172, C194 and C217, 6 of 6 rounds each
       (measurements/20261221_bloom_pass2/). Falls back to the packed path on a device
       that cannot launch it cooperatively. */
    bool bloom_filter = true;
};

struct Stage1GpuOpen {
    std::unique_ptr<CollisionBackend> backend; /* null if the GPU can't be used */
    std::string why;                           /* why not */
    std::string device;                        /* name, compute capability, memory */
    unsigned lanes = 0;                        /* the backend's lanes */
    size_t lane_mb = 0;                        /* the memory estimated for each, MiB */
    /* which selection pass the backend will actually use: "bloom" or "packed". Worth
       reporting because the two differ in speed by about 1.19-1.32x and report different
       per-coefficient counters -- the packed-only ones read as real zeros under the Bloom
       -- so a run's log has to name the engine for its numbers to mean anything. */
    std::string filter;
    /* which capability the device lacked, when `filter` is "packed" and it was not asked for */
    std::string filter_why;
};

Stage1GpuOpen open_stage1_gpu(const Stage1GpuOptions &o);

}} // namespace ps::s1

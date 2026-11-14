/* The GPU side of stage 1 (src/stage1/stage1_gpu.cu): msieve's transform kernels and
 * the Gerbicz collision engine (msieve-s cub/collision_engine.cu), compiled into this
 * binary with the runtime API. Host code sees only this interface.
 *
 * No capacity drops. The reference clamps its found array at 999 hits per batch and
 * exits on candidate or value-match overflow; here every fixed-size buffer detects
 * overflow (each counter keeps counting past it) and the batch is redone with room for
 * the full count. The bucket table already grew and retried in the reference. The
 * hash-table cap and the match arena only change speed, never the result. */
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
    uint32_t values = 1u << 22;     /* VALUE_MATCH_CAP */
    uint32_t arena_width = 8;       /* MATCH_ARENA_WIDTH */
    uint32_t bucket_start = 0;      /* first per-bucket capacity; 0: msieve's estimate */
    uint32_t hash_words_max = 0;    /* cap on the filter's hash table words; 0: the device's */
};

struct Stage1GpuOptions {
    int dev = 0;
    uint64_t max_entries32 = 50000000, max_entries64 = 35000000; /* the batch capacity */
    EngineCaps caps;
};

struct Stage1GpuOpen {
    std::unique_ptr<CollisionBackend> backend; /* null if the GPU can't be used */
    std::string why;                           /* why not */
    std::string device;                        /* name, compute capability, memory */
};

Stage1GpuOpen open_stage1_gpu(const Stage1GpuOptions &o);

}} // namespace ps::s1

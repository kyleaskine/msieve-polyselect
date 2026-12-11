// Experiment-only pp64/r64 transform for up to three distinct q values.
enum class ShortMode { Disabled, Enabled, Verify };
ShortMode short_mode = ShortMode::Disabled;

ShortQGroups short_groups(const Batch &batch)
{
    return short_q_groups(batch.q, batch.num_specialq, batch.num_q);
}

template <unsigned Groups, bool Wide>
__global__ void k_trans_pp64_short(const uint32 *p_list, uint32 num_p, const uint64_t *starts, uint32 num_roots,
                                    int64_t *out, const SpecialQ *q, const SpecialQHi *hi, ShortQGroups groups,
                                    uint32 records, uint32 tile_size, uint32 entries, uint32 planes, bool quarter)
{
    trans_pp64_r64_short<Groups, Wide>(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y, p_list, num_p,
                                   starts, num_roots, out, q, hi, groups, records, tile_size, entries, planes,
                                   quarter);
}

__global__ void compare_short_keys(const uint64 *general, const uint64 *short_keys, uint32 n, uint32 *first_bad)
{
    const uint32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && general[i] != short_keys[i])
        atomicMin(first_bad, i);
}

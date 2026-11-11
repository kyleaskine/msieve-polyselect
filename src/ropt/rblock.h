/* Root sieve work units: one block of work (a piece of one u-line), a kept cell, the
 * order of cells within a block, the block's exact best k on the CPU (the GPU kernels in
 * ropt_gpu.cu make the same choice from the same float sums), and the streaming
 * generator that cuts the size model's band pieces into blocks. From msieve-s
 * stage23_gpu/include/rblock.h and rsegment.h, without the residue-class (strided)
 * variant, which stays in msieve-s. */
#pragma once

#include <math.h>
#include <stdint.h>

#include <algorithm>
#include <vector>

#include "core/hd.h"
#include "ropt/rsieve.h"

namespace ps { namespace ropt {

struct Hit {
    float score, key;
    int64_t u, v;
};

/* one block of work: a piece of one line. Cells are chosen by
 * key = aw * score - (L0 + dL * offset), the proxy with the lognorm interpolated linearly
 * across the block (blocks lie between two knots of the size model) */
struct Blk {
    int64_t u, v0;
    uint32_t len;
    float L0, dL;
};

static const int K_MAX = 16; /* at most 32: the GPU keeps a warp's best k one per lane */

/* the sieve's order of cells within a block: higher key first, then lower offset */
PS_HD bool cell_before(float ka, uint32_t oa, float kb, uint32_t ob)
{
    return ka > kb || (ka == kb && oa < ob);
}

/* CPU: the GPU kernels' per-cell sums in the same prime order, and their choice: the
 * block's exact best k cells by cell_before (outputs past the block's cells: score
 * -inf). T holds S.ntab floats, acc is the chunk of cells summed at once. */
inline void cpu_block(const RsSeed &S, const float *PT, const Blk &B, int k, float aw, Hit *out,
                      std::vector<float> &T, std::vector<float> &acc)
{
    rs_line_tables(T.data(), S, PT, B.u);
    float bk[K_MAX], ba[K_MAX];
    uint32_t bo[K_MAX];
    for (int m = 0; m < k; m++) {
        bk[m] = ba[m] = -INFINITY;
        bo[m] = UINT32_MAX;
    }
    for (uint32_t base = 0; base < B.len; base += (uint32_t)acc.size()) {
        const uint32_t n = std::min<uint32_t>((uint32_t)acc.size(), B.len - base);
        std::fill(acc.begin(), acc.begin() + n, 0.0f);
        for (int i = 0; i < RS_NPRIMES; i++) {
            const int64_t q = S.pr[i].qmax;
            const float *Ti = T.data() + S.pr[i].off;
            uint32_t idx = (uint32_t)((((B.v0 + (int64_t)base) % q) + q) % q);
            for (uint32_t c = 0; c < n; c++) {
                acc[c] += Ti[idx];
                if (++idx >= q)
                    idx -= (uint32_t)q;
            }
        }
        for (uint32_t c = 0; c < n; c++) {
            const uint32_t off = base + c;
            const float key = aw * acc[c] - (B.L0 + B.dL * (float)off);
            if (!(key > bk[k - 1])) /* offsets only grow, so a tie with the last loses */
                continue;
            int m = k - 1;
            for (; m > 0 && cell_before(key, off, bk[m - 1], bo[m - 1]); m--) {
                bk[m] = bk[m - 1];
                ba[m] = ba[m - 1];
                bo[m] = bo[m - 1];
            }
            bk[m] = key;
            ba[m] = acc[c];
            bo[m] = off;
        }
    }
    for (int m = 0; m < k; m++)
        out[m] = {ba[m], bk[m], B.u, bk[m] > -INFINITY ? B.v0 + (int64_t)bo[m] : 0};
}

/* a piece of line u from v = a to b, where the lognorm is L0 + dL (v - a) */
struct Seg {
    int64_t u, a, b;
    double L0, dL;
};

inline uint64_t seg_cells(const Seg &s)
{
    return s.b < s.a ? 0 : (uint64_t)s.b - (uint64_t)s.a + 1;
}

inline size_t seg_blocks(const Seg &s, int seg_log)
{
    return s.b < s.a ? 0 : (size_t)((((uint64_t)s.b - (uint64_t)s.a) >> seg_log) + 1);
}

/* the blocks of a list of pieces, at most 2^seg_log cells each, made as they are asked
 * for: memory is bounded by a launch, not by the search */
struct BlockGen {
    const std::vector<Seg> &segs;
    const int seg_log;
    size_t si = 0, made = 0;
    int64_t v = 0;
    bool in_seg = false;
    BlockGen(const std::vector<Seg> &s, int sl) : segs(s), seg_log(sl) {}
    bool next(Blk &B)
    {
        for (; si < segs.size(); si++, in_seg = false) {
            const Seg &S = segs[si];
            if (!in_seg) {
                v = S.a;
                in_seg = true;
            }
            if (S.b < S.a || v > S.b)
                continue;
            const uint64_t rest = (uint64_t)S.b - (uint64_t)v + 1;
            const uint32_t len = (uint32_t)std::min<uint64_t>(rest, 1ull << seg_log);
            B = {S.u, v, len, (float)(S.L0 + S.dL * (double)((uint64_t)v - (uint64_t)S.a)), (float)S.dL};
            made++;
            if (rest <= len) {
                si++;
                in_seg = false;
            } else
                v += (int64_t)len;
            return true;
        }
        return false;
    }
};

} } // namespace ps::ropt

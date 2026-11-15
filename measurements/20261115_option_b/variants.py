#!/usr/bin/env python3
"""Throwaway stage 1 builds for the Option B bound (STANDALONE_PLAN.md, M9; README.md here).

Each variant is a copy of Makefile and src/ in build/optb/<name>/ with a patch to
src/stage1/stage1_gpu.cu and src/stage1/trans.h, built there (the main build's objects are
copied in first, so only what the patch touches recompiles). None of them produces correct
hits except base; they exist to time kernels and batches. The tree itself is not changed.

    python3 measurements/20261115_option_b/variants.py [NAME...]     (default: all)

  base      unpatched (a control: the same copy-and-build route as the others)
  nopout    the transform doesn't write p_out (each entry's value, 4 bytes): what that
            store costs the transform
  nostore   the transform's final root and value stores happen only when a root equals a
            value read from device memory (never), so its arithmetic stays: what the
            stores cost, the most a fused Option B could take off the transform
  noload    the scatter makes its keys from the thread index instead of loading the root
            array: what that load costs the scatter
  packed    the packed-slot design ("B-tid"): the scatter stores, in place of the key, the
            low key_bits - 14 bits of h = key * mix mod 2^key_bits (the bucket is h's top
            14 bits) with the entry's index above them; the filter hashes those bits; after
            the filter the survivors are sorted and the batch ends (no dedup, secondary
            hash, match count or emit). The transform doesn't write p_out. An upper bound
            on the design's time: the real one adds a pair emit over the few thousand
            survivors.
  packed_pout  packed, with the transform still writing p_out
"""
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(ROOT, 'build', 'optb')

TRANS_MACROS = '''
/* measurements/20261115_option_b/variants.py: store hooks for timing variants */
#ifndef PS_OPTB_P
#define PS_OPTB_P(s) s
#endif
#ifndef PS_OPTB_R
#define PS_OPTB_R(val, s) s
#endif
'''

SENTINEL = '''
/* measurements/20261115_option_b: never equal to a root, unknown to the compiler */
__device__ unsigned long long ps_optb_sentinel = 0xFFFFFFFFFFFFFFFFull;
#ifdef __CUDA_ARCH__
#define PS_OPTB_GUARD(val) ((unsigned long long)(val) == *(volatile unsigned long long *)&ps_optb_sentinel)
#else
#define PS_OPTB_GUARD(val) true
#endif
'''


def patch_trans(src):
    """the transform's final stores through PS_OPTB_P / PS_OPTB_R (scratch stores untouched)"""
    s = src.replace('#include "core/hd.h"\n', '#include "core/hd.h"\n' + TRANS_MACROS, 1)
    n0 = s.count('p_out[')
    s = re.sub(r'(\s)(p_out\[[jr]\] = \(q << shift\) \| p);', r'\1PS_OPTB_P(\2);', s)
    s = re.sub(r'(\s)(roots_out\[[jr]\] = ((?:\(int64_t\))?(newroot64|newroot)));', r'\1PS_OPTB_R(\4, \2);', s)
    assert s.count('PS_OPTB_P(p_out') == 12, s.count('PS_OPTB_P(p_out')
    assert s.count('PS_OPTB_R(newroot') == 12, s.count('PS_OPTB_R(newroot')
    assert s.count('p_out[') == n0
    return s


def rep(s, old, new, count=1):
    assert s.count(old) == count, (old[:70], s.count(old))
    return s.replace(old, new)


def patch_gpu(src, name):
    s = src
    pre = ''
    if name in ('nopout', 'packed'):
        pre += '#define PS_OPTB_P(s) /* no value store */\n'
    if name == 'nostore':
        pre += SENTINEL
        pre += '#define PS_OPTB_P(s) do { if (PS_OPTB_GUARD(p)) { s; } } while (0)\n'
        pre += '#define PS_OPTB_R(val, s) do { if (PS_OPTB_GUARD(val)) { s; } } while (0)\n'
    if pre:
        s = '/* measurements/20261115_option_b variant: %s */\n%s\n' % (name, pre) + s

    if name == 'noload':
        s = rep(s, '''    uint64 k;
    if (root_bytes == sizeof(uint32))
        k = ((const uint32 *)roots)[tid];
    else
        k = ((const uint64 *)roots)[tid];
    if (k == 0)
        return;
    const uint32 bucket = compute_bucket(k);''', '''    /* variant noload: a key from the thread index, not the root array */
    uint64 k = ((uint64)(tid + 1) * 0xD6E8FEB86659FD93ull) >> 15;
    if (k == 0)
        return;
    const uint32 bucket = compute_bucket(k);''')

    if name in ('packed', 'packed_pout'):
        # the scatter: bucket from h's top 14 bits, the slot holds h's low bits and the index
        s = rep(s, '''                                     uint32 *__restrict__ bucket_count, uint32 *__restrict__ overflow_flag,
                                     uint64 *__restrict__ bucket_storage)
{''', '''                                     uint32 *__restrict__ bucket_count, uint32 *__restrict__ overflow_flag,
                                     uint64 *__restrict__ bucket_storage, uint32 key_bits)
{''')
        s = rep(s, '''    if (k == 0)
        return;
    const uint32 bucket = compute_bucket(k);
    /* warp-aggregated slots;''', '''    if (k == 0)
        return;
    const uint64 kmask = key_bits >= 64u ? ~0ull : ((1ull << key_bits) - 1ull);
    const uint32 lowbits = key_bits - kLog2NumBuckets;
    const uint64 h = ((k & kmask) * kBucketHashMix) & kmask;
    const uint32 bucket = (uint32)(h >> lowbits);
    k = (h & ((1ull << lowbits) - 1ull)) | ((uint64)tid << lowbits);
    /* warp-aggregated slots;''')
        s = rep(s, '''            scatter_roots_kernel<<<scatter_grid, block256, 0, stream>>>(keys_in, root_bytes, n, max_per_bucket,
                                                                         bucket_count.p, fl + F_BUCKET_OVERFLOW,
                                                                         arr_a.p);''', '''            scatter_roots_kernel<<<scatter_grid, block256, 0, stream>>>(keys_in, root_bytes, n, max_per_bucket,
                                                                         bucket_count.p, fl + F_BUCKET_OVERFLOW,
                                                                         arr_a.p, key_bits);''')
        # the filter hashes the stored low bits, placed where it expects the key's bits
        s = rep(s, '''    const size_t offset = (size_t)bucket * max_per_bucket;
    uint64 *arr_in = arr_a + offset;''', '''    const uint64 ps_lowmask = (1ull << (key_bits - kLog2NumBuckets)) - 1ull;
#define PS_VK(x) (((x) & ps_lowmask) << kLog2NumBuckets)
    const size_t offset = (size_t)bucket * max_per_bucket;
    uint64 *arr_in = arr_a + offset;''')
        s = rep(s, '(item >> my_shift', '(PS_VK(item) >> my_shift', count=3)
        # after the filter: sort the survivors, then end the batch
        s = rep(s, '''        S1_CHECK(cub::DeviceRadixSort::SortKeys(cub_sort.p, cub_sort_bytes, candidate_keys.p, sorted_keys.p,
                                                (int)cand_cnt, 0, (int)(sizeof(uint64) * 8), stream));''', '''        S1_CHECK(cub::DeviceRadixSort::SortKeys(cub_sort.p, cub_sort_bytes, candidate_keys.p, sorted_keys.p,
                                                (int)cand_cnt, 0, (int)(sizeof(uint64) * 8), stream));
        if (cand_cnt) { /* variant packed: the batch ends after the sort */
            read_back(found, stage, stage_n, stream);
            return EngineStatus::Ok;
        }''')
    return s


VARIANTS = ['base', 'nopout', 'nostore', 'noload', 'packed', 'packed_pout']


def make(name):
    d = os.path.join(OUT, name)
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d)
    shutil.copy2(os.path.join(ROOT, 'Makefile'), d)
    shutil.copytree(os.path.join(ROOT, 'src'), os.path.join(d, 'src'))
    os.makedirs(os.path.join(d, 'build'))
    shutil.copytree(os.path.join(ROOT, 'build', 'src'), os.path.join(d, 'build', 'src'))
    for f in ('flags.stamp', 'source_hash.h'):
        p = os.path.join(ROOT, 'build', f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(d, 'build', f))
    if name != 'base':
        tp = os.path.join(d, 'src', 'stage1', 'trans.h')
        gp = os.path.join(d, 'src', 'stage1', 'stage1_gpu.cu')
        with open(tp) as f:
            t = f.read()
        with open(gp) as f:
            g = f.read()
        with open(tp, 'w') as f:
            f.write(patch_trans(t))
        with open(gp, 'w') as f:
            f.write(patch_gpu(g, name))
    r = subprocess.run(['nice', '-n', '19', 'make', '-j4', 'build/polyselect'], cwd=d,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(os.path.join(d, 'build.log'), 'w') as f:
        f.write(r.stdout)
    errs = [l for l in r.stdout.splitlines() if 'error' in l.lower()]
    print('%s: make exit %d%s' % (name, r.returncode, (': ' + errs[0]) if errs else ''))
    return r.returncode == 0


if __name__ == '__main__':
    names = sys.argv[1:] or VARIANTS
    ok = all([make(n) for n in names])
    sys.exit(0 if ok else 1)

# Where stage 1's GPU time sits now the cooperative filter is the default (2026-12-25)

Asked before starting transform item 4. The 2026-12-19 bound on that item ("a 1.5x
transform is about 1.10x off C217 wall time") rested on the transform being 30-45% of
stage 1 GPU time, measured when `scatter_roots_kernel` was still ~33% of the C217 window
on its own. The cooperative filter has since replaced that kernel and taken 1.19-1.32x
off wall time, so the denominator moved. The transform kernels did not: they are
register-for-register what they were on 12-19, so this re-measures the share, not them.

## Conditions

RTX 5070, sm_120, CUDA 13.5, WSL2. The stage 1 sources profiled are byte-identical to
`119e45a`, which the user committed while these runs were in flight; that commit also
carries driver and pipeline work, which cannot reach a stage 1 kernel time.
`bench_box.sh`'s own C172 and C217 windows, so the shares line up with its reference
seconds and with the 12-22 A/B. One lane unless stated. Both runs reported the bloom
filter in their `GPU:` line and the expected hit sets (5217 and 197 polynomials). The box
ran the user's `ecm` clients throughout, load 6.8-7.7 -- which does not reach these
numbers: nsys/CUPTI device start/end is the kernel's own time on the GPU, and host
contention, launch gaps and blocking-sync spin cannot leak into it. That is why this is
not `engine_ms` or wall.

`MEMSET` is counted with `KERNEL`. Leaving it out understated a phase by 60.3 ms once
already (`20261221_bloom_pass2/`). Here it is 23-43 ms of ~59,000, so the attribution
cannot move anything; all but `root_array`'s clear are the engine's.

Method: `sh measurements/20261225_transform_share/nsys_share.sh [c172 c217]`, then
`share.py` (device ms by phase) and `overlap.py` (how much of a phase is hidden behind
another, for the two-lane trace). `overlap.py`'s interval union is unit-tested, and on a
one-lane trace it reports 0.0% hidden for every phase with the union equal to the sum,
which is the right answer for a single stream.

## Result

| phase | C172 ms | share | C217 ms | share |
|---|---:|---:|---:|---:|
| transform (`k_trans_*`) | 23,041 | 38.2% | 29,166 | **49.6%** |
| selection (`k_filter_select` + memsets) | 36,217 | **60.1%** | 28,619 | 48.7% |
| sort (CUB radix) | 872 | 1.4% | 875 | 1.5% |
| emit (`emit_collisions_kernel`) | 168 | 0.3% | 125 | 0.2% |
| total | 60,298 | | 58,785 | |

Per launch, on C217's 18,110 batches: `k_filter_select` 1.58 ms a batch in one launch,
the transform 0.54 ms a batch over three.

`scatter_roots_kernel` and `filter_per_bucket_kernel` do not appear at all, which is the
trace confirming the Bloom path replaces them rather than running beside them.

### Two lanes do not overlap GPU work

| phase | sum ms | union ms | alone ms | hidden |
|---|---:|---:|---:|---:|
| transform | 29,958 | 29,041 | 28,393 | **2.2%** |
| selection | 28,645 | 28,644 | 28,538 | 0.4% |
| sort | 1,091 | 1,063 | 536 | 49.6% |
| emit | 136 | 134 | 91 | 32.5% |

GPU busy is 58.22 s on two lanes against 58.76 s on one: the same device work either way.
The cooperative filter holds all 288 blocks, so nothing can overlap it, and the lanes
earn their keep by hiding the ~60 us host gap a blocking sync leaves under WSL2
(`20261114_stage1_gaps/`), not by overlapping kernels. Only the sort and the emit overlap
appreciably, and together they are under 2% of device time.

**So the one-lane device share is the wall-relevant share.** That was the thing worth
checking: had the transform been largely hidden behind the filter, its device share would
have overstated what speeding it up is worth.

## What item 4 is worth

A speedup of the transform removes `share x (1 - 1/speedup)` of device time; what reaches
wall time is the realization factor.

| | C217 device removed | C217 wall | C172 device removed | C172 wall |
|---|---:|---:|---:|---:|
| 1.25x transform | 9.9% | 1.07-1.09x | 7.6% | 1.05-1.07x |
| 1.5x transform | 16.5% | **1.11-1.15x** | 12.7% | **1.09-1.11x** |
| 2x transform | 24.8% | 1.18-1.25x | 19.1% | 1.13-1.18x |

Two realization factors, because there are two measurements of it and they disagree:
**62%** from the 12-19 record-step change (a transform change, measured directly, which
is the like-for-like one) and **78-80%** implied by the filter change itself (device
1.25x on these windows against 1.186x wall measured on C217). The second is a derivation,
not a measurement: it assumes the filter was 1.5-1.516x on the selection phase, which is
what the harness measured. Treat the range as the honest spread.

Against 12-19's 1.10x and 1.16x for a 1.5x and 2x transform on C217, item 4 is now worth
modestly more, as expected once the denominator shrank -- but not dramatically more, and
on C172 less than on C217.

## What this says about what to do next

1. **Item 4 is sound work with a bounded payoff.** No further profiling is needed to
   start: the transform is instruction-issue-limited (44.5% of SM peak against 13.0% of
   DRAM peak, dominant instances issuing on 43-45% of cycles, 12-19), and all three
   sub-items cut instruction count, which is the right attack on that profile. The Hensel
   `modinv32` already has its groundwork -- about half the Euclid work, division-free seed
   verified on 324,332 cases.
2. **The selection pass is still the largest phase on C172 (60.1%) and level with the
   transform on C217 (48.7%).** `k_filter_select` is one kernel at 1.58 ms a batch, ncu put
   it at 53.8% memory and 23.3% compute -- latency-bound at full occupancy
   (`20261221_bloom_pass2/`) -- so its own polish (K = 2/4 ILP batching) attacks a target
   at least as large as item 4's, and larger on C172. Shipping the filter did not make the
   filter a small slice; it made it a comparable one.
3. **Dropping the CUB sort is worth almost nothing on device time.** The sort is 1.4-1.5%,
   and half of what little there is already overlaps on two lanes. Its value would be the
   host wait it removes, which is the realization-factor side, not this table.

Kept: `nsys_share.sh`, `share.py`, `overlap.py` and this README. The traces
(`build/nsys_share/`, 618 MB of `.nsys-rep` and exported `.sqlite`) are deleted after
write-up; rerun the script to regenerate them, about 6 minutes of GPU for all three.

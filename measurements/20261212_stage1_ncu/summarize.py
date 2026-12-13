import csv, sys, re
from collections import defaultdict
cols = {'dur':'gpu__time_duration.sum','sm':'sm__throughput.avg.pct_of_peak_sustained_elapsed',
 'mem':'gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed','dram':'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed',
 'l2':'lts__throughput.avg.pct_of_peak_sustained_elapsed','l1':'l1tex__throughput.avg.pct_of_peak_sustained_active',
 'issue':'sm__issue_active.avg.pct_of_peak_sustained_elapsed','occ':'sm__warps_active.avg.pct_of_peak_sustained_active',
 'alu':'sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active','fmah':'sm__inst_executed_pipe_fmaheavy.avg.pct_of_peak_sustained_active',
 'lsu':'sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active','clk':'gpc__cycles_elapsed.avg.per_second',
 'waves':'launch__waves_per_multiprocessor','grid':'launch__grid_size'}
for f in sys.argv[1:]:
    r = list(csv.reader(open(f)))
    h = r[0]; units = r[1]
    idx = {k: h.index(v) for k, v in cols.items()}
    ki = h.index('Kernel Name')
    assert units[idx['dur']] in ('ms','us','ns'), units[idx['dur']]
    agg = defaultdict(lambda: defaultdict(float)); cnt = defaultdict(int)
    tot = 0
    for row in r[2:]:
        name = re.sub(r'^void ', '', row[ki]).replace('ps::<unnamed>::', '').split('(')[0]
        name = re.sub(r'<(radix_sort|reduce)::.*', '', name).replace('radix_sort::DeviceRadixSort', 'sort ').replace('reduce::DeviceReduce', 'reduce ')
        v = {k: float(row[i].replace(',','')) if row[i] not in ('','n/a') else 0.0 for k, i in idx.items()}
        d = v['dur']; tot += d; cnt[name] += 1
        for k in cols:
            agg[name][k] += v[k] * (d if k != 'dur' else 1)
    print(f'== {f}: {sum(cnt.values())} kernels, {tot:.1f} {units[idx["dur"]]}, clock {agg[next(iter(agg))]["clk"]/agg[next(iter(agg))]["dur"]:.2f} {units[idx["clk"]]}')
    print(f'{"kernel":32s} {"n":>4s} {"time%":>6s} {"SM%":>5s} {"mem%":>5s} {"DRAM%":>5s} {"L2%":>5s} {"L1%":>5s} {"issue":>5s} {"occ%":>5s} {"alu":>5s} {"fmaH":>5s} {"lsu":>5s} {"waves":>6s}')
    W = defaultdict(float)
    for name in sorted(agg, key=lambda n: -agg[n]['dur']):
        a = agg[name]; d = a['dur']
        w = lambda k: a[k] / d if d else 0
        for k in cols:
            if k != 'dur': W[k] += a[k]
        print(f'{name[:32]:32s} {cnt[name]:4d} {100*d/tot:6.1f} {w("sm"):5.1f} {w("mem"):5.1f} {w("dram"):5.1f} {w("l2"):5.1f} {w("l1"):5.1f} {w("issue"):5.1f} {w("occ"):5.1f} {w("alu"):5.1f} {w("fmah"):5.1f} {w("lsu"):5.1f} {w("waves"):6.1f}')
    print(f'{"all (time-weighted)":32s} {"":4s} {100.0:6.1f} ' + ' '.join(f'{W[k]/tot:5.1f}' for k in ('sm','mem','dram','l2','l1','issue','occ','alu','fmah','lsu')))

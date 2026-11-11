#!/usr/bin/env python3
"""Per-phase sums (sieve, size model, refine) from ropt job logs: the reference's
per-seed logs (fixtures/large/<run>/logs/<step>/*.log) and the port's batch logs.

  python3 phases.py                  the gate runs, every step (gate_logs/)
  python3 phases.py SEEDS LOG...     the first SEEDS breadth seeds of C188, against
                                     the port's reruns of them (LOG...)
"""
import glob, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')

JOB = re.compile(r'(?:s23_ropt|polyselect ropt): (\S+?), (?:search: ([0-9.e+]+) cells, sieve ([0-9.]+) s .*?|saved-pool replay)'
                 r', size model ([0-9.]+) s, refine ([0-9.]+) s')

def jobs(lines):
    out = {}
    for l in lines:
        m = JOB.search(l)
        if m:
            seed = m.group(1).rsplit('/', 1)[-1]
            out[seed] = [float(m.group(2) or 0), float(m.group(3) or 0), float(m.group(4)), float(m.group(5))]
    return out

def reference(run, step):
    lines = []
    for f in sorted(glob.glob(f'{ROOT}/fixtures/large/{run}/logs/{step}/*.log')):
        lines += open(f).read().splitlines()
    return jobs(lines)

def show(name, js):
    c = sum(j[0] for j in js.values()); sv = sum(j[1] for j in js.values())
    sm = sum(j[2] for j in js.values()); rf = sum(j[3] for j in js.values())
    rate = f'{c / sv:.3g} cells/s' if sv else '-'
    print(f'  {name:22s} {len(js):3d} jobs: sieve {sv:7.1f} s ({rate}), size model {sm:6.1f} s, refine {rf:6.1f} s')

if len(sys.argv) == 1:
    for run in ('c188', 'c194'):
        for step in ('breadth', 'depth', 'murphy'):
            print(f'{run} {step}')
            show('reference (2 workers)', reference(run, step))
            show('port (gate, 1 worker)', jobs(open(f'{HERE}/gate_logs/{run}.{step}.log').read().splitlines()))
else:
    n = int(sys.argv[1])
    ref = reference('c188', 'breadth')
    seeds = sorted(ref)[:n]
    print(f'c188 breadth, first {n} seeds')
    show('reference (2 workers)', {s: ref[s] for s in seeds})
    gate = jobs(open(f'{HERE}/gate_logs/c188.breadth.log').read().splitlines())
    show('port gate (contended)', {s: gate[s] for s in seeds})
    for log in sys.argv[2:]:
        js = jobs(open(log).read().splitlines())
        show(f'port {log}', {s: js[s] for s in seeds})

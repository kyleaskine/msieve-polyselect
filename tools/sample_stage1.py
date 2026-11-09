#!/usr/bin/env python3
"""Passively sample a live msieve stage 1 run (STANDALONE_PLAN.md, open question 5).

  python3 -I tools/sample_stage1.py PID SECONDS OUTDIR [MS_FILE]

Nothing here touches the run: it reads nvidia-smi, /proc and the size of the run's
.ms file. It writes into OUTDIR:
  gpu.csv      nvidia-smi every 100 ms: utilization (percent of time a kernel ran),
               memory utilization, power, SM clock, memory used
  threads.csv  every 0.5 s: CPU ticks of each of PID's threads
  hits.csv     every 0.5 s: size of MS_FILE (hits arrive as appended records)
  system.txt   load, other busy processes, and the run's command line, at start and end
  summary.json the numbers below
"""

import json
import os
import statistics
import subprocess
import sys
import time

TICK = os.sysconf('SC_CLK_TCK')


def threads(pid):
    out = {}
    base = f'/proc/{pid}/task'
    for tid in os.listdir(base):
        try:
            stat = open(f'{base}/{tid}/stat').read()
        except OSError:
            continue
        comm = stat[stat.index('(') + 1:stat.rindex(')')]
        fields = stat[stat.rindex(')') + 2:].split()
        out[int(tid)] = (comm, int(fields[11]) + int(fields[12]))  # utime + stime
    return out


def system_snapshot(pid):
    top = subprocess.run(['top', '-b', '-n', '1', '-w', '200'], capture_output=True, text=True).stdout
    cmd = open(f'/proc/{pid}/cmdline').read().replace('\0', ' ')
    return f'{time.strftime("%FT%T%z")}\nloadavg {open("/proc/loadavg").read()}cmd {cmd}\n' + \
        '\n'.join(top.splitlines()[:25]) + '\n\n'


def percentile(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def main():
    pid, seconds, outdir = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    ms = sys.argv[4] if len(sys.argv) > 4 else None
    os.makedirs(outdir, exist_ok=True)
    with open(f'{outdir}/system.txt', 'w') as f:
        f.write(system_snapshot(pid))
    gpu_file = open(f'{outdir}/gpu.csv', 'w')
    smi = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,utilization.memory,'
                            'power.draw,clocks.sm,memory.used', '--format=csv,noheader,nounits',
                            '-lms', '100'], stdout=gpu_file)
    # The window is [t0, t_end]: thread ticks and the .ms size are both read at its two
    # ends, so CPU percentages and hits/s cover the same interval. If the process exits
    # during the window, the last successful sample ends it.
    try:
        t0 = time.time()
        first = threads(pid)
        ms0 = ms_end = os.path.getsize(ms) if ms else 0
        last, t_end = first, t0
        with open(f'{outdir}/threads.csv', 'w') as tf, open(f'{outdir}/hits.csv', 'w') as hf:
            tf.write('t,tid,comm,ticks\n')
            hf.write('t,bytes\n')
            while time.time() - t0 < seconds:
                try:
                    now, sample = time.time(), threads(pid)
                except OSError:
                    break  # the process exited
                size = os.path.getsize(ms) if ms else 0
                last, t_end, ms_end = sample, now, size
                for tid, (comm, ticks) in sample.items():
                    tf.write(f'{now - t0:.2f},{tid},{comm},{ticks}\n')
                if ms:
                    hf.write(f'{now - t0:.2f},{size}\n')
                time.sleep(0.5)
    finally:
        smi.terminate()
        smi.wait()
        gpu_file.close()
    elapsed = t_end - t0
    if os.path.exists(f'/proc/{pid}'):
        with open(f'{outdir}/system.txt', 'a') as f:
            f.write(system_snapshot(pid))

    util, mem, power, clock = [], [], [], []
    for line in open(f'{outdir}/gpu.csv'):
        parts = [p.strip() for p in line.split(',')]
        try:
            util.append(float(parts[1]))
            mem.append(float(parts[2]))
            power.append(float(parts[3]))
            clock.append(float(parts[4]))
        except (IndexError, ValueError):
            continue
    cpu = {f'{comm} {tid}': round(100 * (last[tid][1] - first[tid][1]) / TICK / elapsed, 1)
           for tid, (comm, _) in last.items() if tid in first and elapsed > 0}
    hits_records = None
    if ms:
        # Count the records that start inside [ms0, ms_end), the bytes appended during
        # the window.
        with open(ms, 'rb') as f:
            f.seek(ms0)
            chunk = f.read(ms_end - ms0)
            hits_records = chunk.count(b'\nn: ') + chunk.startswith(b'n: ')
    summary = {
        'pid': pid, 'seconds': round(elapsed, 1), 'gpu_samples': len(util),
        'gpu_util_mean': round(statistics.mean(util), 1) if util else None,
        'gpu_util_median': percentile(util, 0.5) if util else None,
        'gpu_util_p10': percentile(util, 0.1) if util else None,
        'gpu_util_p90': percentile(util, 0.9) if util else None,
        'gpu_util_below_50_fraction': round(sum(u < 50 for u in util) / len(util), 4) if util else None,
        'mem_util_mean': round(statistics.mean(mem), 1) if mem else None,
        'power_mean_w': round(statistics.mean(power), 1) if power else None,
        'sm_clock_mean_mhz': round(statistics.mean(clock)) if clock else None,
        'thread_cpu_percent': cpu,
        'ms_bytes_appended': (ms_end - ms0) if ms else None,
        'hits_appended': hits_records,
        'hits_per_s': round(hits_records / elapsed, 3) if hits_records is not None and elapsed > 0 else None,
    }
    with open(f'{outdir}/summary.json', 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()

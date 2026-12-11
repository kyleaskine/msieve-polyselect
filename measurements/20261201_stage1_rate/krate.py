"""Stage 1 rate per logged coefficient (README.md here): roots per second, K = roots per second
times the p range width, and polynomials per special-q root, from every runs/*/logs/stage1.log.
Run from the project root: python3 measurements/20261201_stage1_rate/krate.py > krate.tsv
Coefficients under 60 s are left out."""
import re, sys, glob, os, json
hdr = re.compile(r'coeff (\d+) norm \S+ specialq (\d+) - (\d+) other (\d+) - (\d+)')
done = re.compile(r'coeff (\d+): (\d+) polys in ([\d.]+) s; \d+ batches, (\d+) q roots of (\d+)')
gpu = re.compile(r'GPU: (.*?), sm_')
rows = []
for log in sorted(glob.glob('runs/*/logs/stage1.log')):
    run = log.split('/')[1]
    cur = {}; dev = None
    nfile = None
    for line in open(log, errors='replace'):
        m = gpu.search(line)
        if m: dev = m.group(1)
        m = hdr.search(line)
        if m: cur[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)))
        m = done.search(line)
        if m and m.group(1) in cur:
            ad, polys, secs, roots, tot = m.group(1), int(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5))
            q0, q1, p0, p1 = cur[m.group(1)]
            if secs < 60 or roots == 0: continue
            rows.append((run, dev, ad, q1, p1 - p0, roots, secs, polys))
digits = {}
for run in {r[0] for r in rows}:
    digits[run] = 0
    try: digits[run] = len(str(json.load(open('runs/%s/stage1/settings.json' % run))['n']))
    except Exception:  # a box run copied back without stage1/: best.poly's n
        try: digits[run] = len(next(l for l in open('runs/%s/results/best.poly' % run) if l.startswith('n: '))[3:].strip())
        except Exception: pass
print('run\tC\tgpu\ta_d\tq_top\tp_width\troots\tsecs\troots/s\tK\tpolys/root')
for run, dev, ad, q1, w, roots, secs, polys in rows:
    r = roots / secs
    print('%s\t%d\t%s\t%s\t%.3g\t%.3g\t%d\t%.0f\t%.0f\t%.3g\t%.3g' % (run, digits[run], (dev or '?').replace('NVIDIA GeForce ', ''), ad, q1, w, roots, secs, r, r * w, polys / roots))

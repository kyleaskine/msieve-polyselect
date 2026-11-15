#!/usr/bin/env python3
"""Stage 1's norm bound on each real job, and where the best hits sit (README.md here).

    python3 geometry.py RUN_DIR [RUN_DIR ...]

For each finished run directory: the digits of n, msieve's default stage 1 norm for
them (src/stage1/coeff.cpp's prebuilt table, interpolated in log), and for each leading
coefficient among the deduplicated hits the cap coeff_bounds puts on the norm so that
special_q_max stays below 2^32 (1637.8 m0^0.7, m0 = (n / a_d)^(1/5)): how many of the
job's coefficients the cap binds (cap below the default) and the range of cap/default.
Then the share of the best 1000 hits by effort-0 exp_E (import/e0_rank.txt, 1-based
input numbers) whose raw |c3| is below the median raw |c3| of all hits (50% = the best
hits sit like all hits).
"""
import json
import math
import os
import statistics
import sys

TABLE = [(100, 9.89E+015), (105, 4.60E+016), (110, 2.63E+017), (115, 1.50E+018), (120, 8.75E+018),
         (125, 4.99E+019), (130, 2.62E+020), (135, 1.04E+021), (140, 4.43E+021), (145, 1.77E+022),
         (150, 7.09E+022), (159, 2.00E+024), (165, 8.00E+024), (170, 5.00E+025), (175, 3.00E+026),
         (180, 1.80E+027), (185, 1.00E+028), (190, 6.00E+028), (197, 1.00E+030), (200, 3.10E+030),
         (205, 2.00E+031), (210, 1.00E+032), (215, 6.00E+032), (220, 2.40E+033)]


def hits_path(run):
    """the run's deduplicated hits, or, once that copy is deleted (runs/backups keeps no
    import/hits.poly), the backup's msieve.dat.deduped.ms beside the import's input,
    which measurements/20261115_backups/ found identical record by record"""
    p = os.path.join(run, 'import', 'hits.poly')
    if os.path.exists(p):
        return p
    src = json.load(open(os.path.join(run, 'import', 'source.json')))['source']
    return os.path.join(os.path.dirname(src), 'msieve.dat.deduped.ms')


def default_norm(digits):
    for i in range(len(TABLE) - 1):
        if digits < TABLE[i + 1][0]:
            break
    (d0, n0), (d1, n1) = TABLE[i], TABLE[i + 1]
    return math.exp((math.log(n0) * (d1 - digits) + math.log(n1) * (digits - d0)) / (d1 - d0))


def main():
    for run in sys.argv[1:]:
        name = os.path.basename(run.rstrip('/'))
        n, c3, c5 = None, [], {}
        with open(hits_path(run)) as f:
            for line in f:
                if n is None and line.startswith('n: '):
                    n = int(line[3:])
                elif line.startswith('c3: '):
                    c3.append(abs(int(line[4:])))
                elif line.startswith('c5: '):
                    a = int(line[4:])
                    c5[a] = c5.get(a, 0) + 1
        digits = math.log10(n)
        dn = default_norm(digits)
        ratio = {a: 1637.8 * (n / a) ** (0.7 / 5) / dn for a in c5}
        bound = [a for a in c5 if ratio[a] < 1]
        with open(os.path.join(run, 'import', 'e0_rank.txt')) as f:
            top = [int(l) for _, l in zip(range(1000), f)]
        med = statistics.median(c3)
        print('%-5s %.1f digits, default norm %.3g; the 2^32 cap binds %d of %d a_d (cap/default %.2f..%.2f, '
              '%d of %d hits); best 1000 by e0 with |c3| below the median: %.0f%%' % (
                  name, digits, dn, len(bound), len(c5), min(ratio.values()), max(ratio.values()),
                  sum(c5[a] for a in bound), sum(c5.values()), 100.0 * sum(1 for i in top if c3[i - 1] < med) / 1000))


if __name__ == '__main__':
    main()

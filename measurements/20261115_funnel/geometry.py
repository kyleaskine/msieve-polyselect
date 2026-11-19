#!/usr/bin/env python3
"""Stage 1's norm and special-q range on each real job, and where the best hits sit
(README.md here).

    python3 geometry.py RUN_DIR [RUN_DIR ...]

A port of src/stage1/coeff.cpp's coeff_bounds and search.cpp's coefficient_ranges
(checked first against tests/test_stage1.cpp's C157 a_d 420: norm 7.12e+23, special-q
1..135631423, p 712666..1710400). For each finished run directory and each leading
coefficient among its deduplicated hits, with msieve's default stage 1 norm for the
size (the prebuilt table, interpolated in log):
  cap       how many a_d the norm cap 1637.8 m0^0.7 binds (cap below the default)
  q asked   special_q_max before the clamp, p_size_max / p_max^2, in units of 2^32
            (min..max over the a_d)
  clamped   how many a_d coefficient_ranges clamps to 2^32 - 1 (MAX_SPECIAL_Q)
  2^32 at   the norm that would put special_q_max at 2^32, as k in k m0^0.7 (the cap's
            comment says 1724, from msieve's CPU sieve)
Then the share of the best 1000 hits by effort-0 exp_E (import/e0_rank.txt, 1-based
input numbers) whose raw |c3| is below the median raw |c3| of all hits (50% = the best
hits sit like all hits).
"""
import json
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TABLE = [(100, 9.89E+015), (105, 4.60E+016), (110, 2.63E+017), (115, 1.50E+018), (120, 8.75E+018),
         (125, 4.99E+019), (130, 2.62E+020), (135, 1.04E+021), (140, 4.43E+021), (145, 1.77E+022),
         (150, 7.09E+022), (159, 2.00E+024), (165, 8.00E+024), (170, 5.00E+025), (175, 3.00E+026),
         (180, 1.80E+027), (185, 1.00E+028), (190, 6.00E+028), (197, 1.00E+030), (200, 3.10E+030),
         (205, 2.00E+031), (210, 1.00E+032), (215, 6.00E+032), (220, 2.40E+033)]
CAP = 1637.8          # NORM_MAX_COEFF_DEG5
MAX_OTHER = 2.0 ** 27
MAX_SPECIAL_Q = 2 ** 32 - 1
P_SCALE = 2.4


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
    """coeff.cpp's default_stage1_norm: interpolated in msieve's degree-5 table, and
    refused outside it (stage 1 refuses the input there)"""
    if digits < TABLE[0][0] or digits >= TABLE[-1][0]:
        raise ValueError('%.1f digits: outside the default norm table (%d to %d)' % (digits, TABLE[0][0], TABLE[-1][0]))
    i = 0
    while i < len(TABLE) - 2 and digits >= TABLE[i + 1][0]:
        i += 1
    (d0, n0), (d1, n1) = TABLE[i], TABLE[i + 1]
    return math.exp((math.log(n0) * (d1 - digits) + math.log(n1) * (digits - d0)) / (d1 - d0))


def ranges(n, a, norm_user, cap=CAP):
    """coeff_bounds then coefficient_ranges: (norm in effect, special_q_max before the
    clamp, special_q_max, p_min, p_max)"""
    m0 = (n / a) ** 0.2
    opt = cap * m0 ** 0.7
    norm = opt if opt < norm_user else norm_user
    skew = (m0 / norm) ** (2.0 / 3.0)
    coeff_max = norm / math.sqrt(skew)
    p_size_max = coeff_max / skew
    target = coeff_max / m0
    p = int(min(MAX_OTHER, math.sqrt(p_size_max)))
    p = int(min(p, math.sqrt(0.5 / target)))
    asked = p_size_max / p / p
    q = max(1, int(min(MAX_SPECIAL_Q, asked)))
    return norm, asked, q, max(1, int(p * 64 / P_SCALE)), p * 64


def norm_for_2_32(n, a):
    """k such that the norm k m0^0.7 gives special_q_max = 2^32 (bisection in log k)"""
    m0 = (n / a) ** 0.2
    lo, hi = 1.0, 1e5
    for _ in range(200):
        k = math.sqrt(lo * hi)
        if ranges(n, a, k * m0 ** 0.7, cap=1e300)[1] > 2.0 ** 32:
            hi = k
        else:
            lo = k
    return math.sqrt(lo * hi)


def self_check():
    src = open(os.path.join(ROOT, 'tests', 'test_stage1.cpp')).read()
    m = re.search(r'const char \*kC157 = ((?:\s*"[0-9]+")+);', src)
    if m is None:
        raise SystemExit('kC157 not found in tests/test_stage1.cpp')
    n = int(''.join(re.findall(r'"([0-9]+)"', m.group(1))))
    norm, _, q, pmin, pmax = ranges(n, 420, default_norm(math.log10(n)))
    got = ('%.2e' % norm, q, pmin, pmax)
    if got != ('7.12e+23', 135631423, 712666, 1710400):
        raise SystemExit('the port disagrees with test_stage1.cpp on the C157: %r' % (got,))


def main():
    self_check()
    print('the port reproduces test_stage1.cpp\'s C157 a_d 420 (7.12e+23, q 1..135631423, p 712666..1710400)')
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
        if n is None:
            raise SystemExit('%s: no n in %s' % (name, hits_path(run)))
        digits = math.log10(n)
        dn = default_norm(digits)
        rows = {a: ranges(n, a, dn) for a in c5}
        capped = sum(1 for a in c5 if rows[a][0] < dn)
        asked = [rows[a][1] / 2.0 ** 32 for a in c5]
        clamped = sum(1 for a in c5 if rows[a][1] > MAX_SPECIAL_Q)
        ks = [norm_for_2_32(n, a) for a in c5]
        with open(os.path.join(run, 'import', 'e0_rank.txt')) as f:
            top = [int(l) for _, l in zip(range(1000), f)]
        med = statistics.median(c3)
        print('%-5s %.1f digits, default norm %.3g; %2d a_d: cap binds %2d, q asked %.3g..%.3g x 2^32, '
              'clamped %2d; 2^32 at %.0f..%.0f m0^0.7; best 1000 by e0 with |c3| below the median: %.0f%%' % (
                  name, digits, dn, len(c5), capped, min(asked), max(asked), clamped, min(ks), max(ks),
                  100.0 * sum(1 for i in top if c3[i - 1] < med) / 1000))


if __name__ == '__main__':
    main()

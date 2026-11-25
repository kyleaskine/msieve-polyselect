# AS3366's C208 (msieve-s stage 1 on the RTX 5070): each leading coefficient's special-q
# roots, hits and GPU time from its msieve.log, and its good hits per GPU hour (README.md here).
#   python3 c208_per_hour.py [MSIEVE_LOG]
# A session's coefficients are the multiples of its multiplier from its "searching leading
# coefficients from A"; each ends at its found_array line (whose total is its hit count),
# the first starts at the session's engine line. Good hits: by_ad_c208.txt's share of the
# e0 best 10,000 per hit.
import collections, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    '~/code/polyselect-distributed/polylocal-work/f85839f8-94c3-4f06-a9c0-a81c82e670bb/msieve.log')
def stamp(line):
    return time.mktime(time.strptime(line[:24], '%a %b %d %H:%M:%S %Y'))
units = []
mult = a = t0 = None
for line in open(LOG):
    if 'leading coeff multiplier:' in line:
        mult = int(line.split(':')[-1])
    elif 'searching leading coefficients from' in line:
        lo = int(re.search(r'from (\d+)', line).group(1))
        a = -(-lo // mult) * mult
    elif 'using Gerbicz' in line:
        t0 = stamp(line)
    elif 'found_array stats' in line:
        t = stamp(line)
        units.append((a, int(re.search(r'total (\d+)', line).group(1)), t - t0))
        a += mult
        t0 = t
roots = collections.Counter()
for line in open(os.path.join(HERE, '..', '20261115_as3366', 'qroots_c208.tsv')):
    f = line.split('\t')
    roots[int(f[0])] += int(f[-1])
good = {}
for line in open(os.path.join(HERE, '..', '20261117_c214', 'by_ad_c208.txt')).read().split('\n')[1:]:
    if line.strip():
        f = line.split()
        good[int(f[0])] = float(f[5])
rate = [good[a] * h / (s / 3600) for a, h, s in units]
mean = sum(rate) / len(rate)
print('     a_d   x  roots(M)    hits  hours  roots/s  hits/root  hits/h  top10k/hit  good/h vs mean')
for (a, h, s), g in zip(units, rate):
    print('%8d %3d %8.1f %8d %6.2f %7.0f %10.3e %7.0f %8.2f %10.2f' % (
        a, a // mult, roots[a] / 1e6, h, s / 3600, roots[a] / s, h / roots[a], h / (s / 3600), good[a], g / mean))

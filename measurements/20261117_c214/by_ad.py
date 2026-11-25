# Per leading coefficient: hits, and their share of the e0 best 1,000 and 10,000 over their share of hits (README.md here).
#   python3 by_ad.py RUN_DIR
import sys, collections
run = sys.argv[1]
c5 = []
with open(run + '/import/hits.poly') as f:
    for line in f:
        if line.startswith('c5: '):
            c5.append(int(line[4:]))
with open(run + '/import/e0_rank.txt') as f:
    ranks = [int(l) - 1 for _, l in zip(range(10000), f)]
H = collections.Counter(c5)
T1 = collections.Counter(c5[i] for i in ranks[:1000])
T10 = collections.Counter(c5[i] for i in ranks)
n = len(c5)
print('a_d       hits   top1k top10k  top1k/hit top10k/hit')
for a in sorted(H):
    print('%-8d %7d %6d %6d   %6.2f    %6.2f' % (a, H[a], T1[a], T10[a], (T1[a] / 1000) / (H[a] / n), (T10[a] / 10000) / (H[a] / n)))

# Time to a common raw relation target

These scenarios use the first common start where both candidates can reach the target within the sampled band and qmax/qmin ≤ 6.5. Positive hours saved favor the second candidate. Each timing is a single sample per window. The sign of a small difference may change on repetition.

| Target | Start q | End q (original) | End q (fresh) | Days (original) | Days (fresh) | GPU hours saved |
|---|---:|---:|---:|---:|---:|---:|
| 500M | 80.000M | 310.899M | 291.887M | 6.1765 | 5.5327 | +15.45 |
| 650M | 80.000M | 396.312M | 370.627M | 8.3325 | 7.4987 | +20.01 |
| 800M | 80.000M | 487.508M | 454.865M | 10.5754 | 9.5968 | +23.48 |
| 900M | 86.682M | 563.435M | 525.712M | 12.2348 | 11.1391 | +26.30 |

Over q = 80M to 450M the new polynomial changes raw yield by +7.03% (95% interval +5.91% to +8.16%, clustered by special-q prime). This interval excludes timing uncertainty. Both the search (6.76 hours) and test sieve ran on the RTX 5070. Production filtering and duplicates could change these estimates.

With both candidates charged the mean time per root in each window, the projected savings from yield alone are as follows.

| Target | GPU hours saved |
|---|---:|
| 500M | +11.56 |
| 650M | +15.41 |
| 800M | +19.17 |
| 900M | +21.98 |

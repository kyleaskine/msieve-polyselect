# Time to a common raw relation target

These scenarios use the first common start where both candidates can reach the target within the sampled band and qmax/qmin ≤ 6.5. Positive hours saved favor the second candidate. Each timing is a single sample per window. The sign of a small difference may change on repetition.

| Target | Start q | End q (five) | End q (six) | Days (five) | Days (six) | GPU hours saved |
|---|---:|---:|---:|---:|---:|---:|
| 1100M | 80.000M | 457.341M | 433.692M | 17.7650 | 16.7732 | +23.80 |
| 1350M | 89.132M | 579.359M | 552.390M | 22.8035 | 21.6663 | +27.29 |
| 1500M | 103.228M | 670.980M | 644.723M | 26.1844 | 25.0686 | +26.78 |

C206 coefficient six took 6.46 hours on the original RTX 5080. The sieve projections are for the RTX 5070. Convert these costs to the same units and include any extra optimization or testing before deciding whether to continue.

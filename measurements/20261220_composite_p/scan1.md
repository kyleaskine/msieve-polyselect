# Scan 1: composite-p parity, raw hits against the e0 best 1,000

| job | corpus sampled | corpus composite | top 1000 composite | odds ratio |
|---|---:|---:|---:|---:|
| c159 | 100,000 | 53,579 (53.58%) | 472 of 1000 (47.20%) | 0.775 |
| c177 | 100,000 | 37,649 (37.65%) | 353 of 1000 (35.30%) | 0.904 |
| c189 | 100,000 | 31,279 (31.28%) | 250 of 1000 (25.00%) | 0.732 |
| c193 | 100,000 | 27,037 (27.04%) | 256 of 1000 (25.60%) | 0.929 |
| c197 | 100,000 | 26,183 (26.18%) | 221 of 1000 (22.10%) | 0.800 |
| **all five** | 500,000 | 175,727 (35.15%) | 1552 of 5000 (31.04%) | 0.831 |

**Mantel-Haenszel odds ratio** across 227 strata of (job, c5, sign(nu), |nu| quartile): **0.844**

| job | median e0 rank, composite | median e0 rank, prime+prime |
|---|---:|---:|
| c159 | 452 (n=472) | 537 (n=528) |
| c177 | 494 (n=353) | 504 (n=647) |
| c189 | 488 (n=250) | 504 (n=750) |
| c193 | 505 (n=256) | 498 (n=744) |
| c197 | 458 (n=221) | 516 (n=779) |

| job | median abs(nu) composite | median abs(nu) prime+prime | negative-nu share composite | negative-nu share prime+prime |
|---|---:|---:|---:|---:|
| c159 | 1.9472e+18 | 1.8948e+18 | 49.8% | 50.1% |
| c177 | 2.9527e+20 | 2.8258e+20 | 50.0% | 50.3% |
| c189 | 1.5246e+22 | 1.4723e+22 | 49.7% | 50.3% |
| c193 | 7.8088e+22 | 7.4735e+22 | 50.2% | 49.8% |
| c197 | 2.9468e+23 | 2.8292e+23 | 49.9% | 49.9% |

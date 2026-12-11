# Stage 1 offset sign on the goldens and six saved winner pools

On December 8 we reconstructed the sign of the collision offset using exact integers. The inputs were the three frozen stage 1 hit sets and the raw e0 top 1,000 in each of six completed runs. The C185, C188 and C193 runs cover the proposed size range for an asymmetric-window trial. C208, C214 and C217 give three larger inputs. All used their original search windows.

## Check on the goldens

| Golden | Records | Positive offsets | Offset sign agrees with the discriminant test |
| --- | ---: | ---: | ---: |
| C157, leading coefficient 420 | 12,739 | 6,275 | 12,738 |
| C194, q near 100M | 631 | 309 | 631 |
| C194, two offsets per progression | 314 | 158 | 314 |

The comparison is `offset > 0` against `Dk >= 0`, where Dk is the discriminant of the quadratic for cancelling the cubic and quadratic coefficients after translation and rotation. The single exception is a negative offset with a nonnegative discriminant. [Golden files](../../fixtures/stage1/) · [Derivation of Dk](../20261124_sopt_roots/README.md)

## Saved e0 pools and winners

Each winner's Y1 matched a unique raw polynomial in that run's `pipeline/top_input.ms`. The final column is the offset divided by the smaller progression modulus squared, where both progressions could be identified as primes above the special-q factor-base limit.

| Run | Positive offsets among e0 top 1,000 | Winning raw offset sign | Winning offset / smaller p² |
| --- | ---: | --- | ---: |
| AS2484 C185 | 802 | Positive | +0.3560 |
| Backup C188 | 779 | Positive | +0.3025 |
| AS1134 C193 | 815 | Positive | +0.0543 |
| AS3366 C208 union | 829 | Positive | +0.2403 |
| Original C214 | 830 | Negative | −0.1955 |
| AS4788 C217 local slice | 861 | Positive | |

The C214 result distinguishes two experiments. For the original model winner, q was 591,056,881, the smaller p was 33,552,641 and the offset was −220,101,170,196,851. The same entry fits a single-offset window with α = 0.25 and falls outside it for α = 0.125 or 0. For the later C214 test-sieve comparison, both candidates had positive offsets. The repeat-sieve favorite, s0008, was at +0.00564 of the smaller p². The retained pools only contain hits admitted by the original search. To measure the yield of the newly covered positive region requires generating its collisions and ranking them. [Original model winner](../../runs/c214/results/report.txt) · [Later test-sieve comparison](../20261126_lambda_replays/README.md)

## Reconstructing the sign

For each raw record take `a = c5`, `P = Y1` and `m = -Y0`. Recover the centered residue `t` of c4 modulo P and set `M = 5*a*m + t*P`. On every record we verified `2*abs(t) <= 5*a` and `M**5 ≡ T (mod P²)` for `T = 5**5 * a**4 * N`. Then `delta = M - floor(T**(1/5))`, taking the integer fifth root exactly. Stage 1 constructs `delta = qroot + offset*q²` with `0 <= qroot < q²`. The engine omits zero keys. Thus the sign of delta gives the sign of the offset. When the factorization of P contains two primes above 200,000, they must be the two progressions on these jobs and `q = P/(p1*p2)`. Floor division of delta by q² then recovers the exact offset. [Collision arithmetic](../../src/stage1/coeff.cpp) · [Factor-base rules](../20261115_as3366/sq_work.py)

To check Dk without rounding, use `A = 10*a*m + 2*c4*P`, `B = 4*c4*m + 2*c3*P`, and `C = c3*m + c2*P`. The sign is that of `B² − 4*A*C`. The six pool directories under `runs/` were `as2484`, `backups/c188`, `as1134`, `as3366_c208_union`, `c214` and `as4788_local`. Winner Y1 came from each directory's `results/best.poly`.

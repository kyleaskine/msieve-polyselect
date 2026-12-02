# Lattice choice near C150

On December 1 we rescored the retained finalists from three completed selector runs
on the CPU. For each input we kept the polynomial pair, its exported skew, the 29/30
rational/algebraic large-prime bounds, and seven q points from 10M to 27M fixed. We
changed the geometry from 13e to 14e and set the MurphyE area to `2^logI × J × qmin`
in each arm. Selection and root optimization had already finished when these pools
were saved. The replay measures how the final ranking responds to the geometry.

| Saved pool | Polynomial/skew configurations | Distinct pairs | Winning row in both arms (zero-based) | Winning skew | Pairs shared by the two top fives |
|---|---:|---:|---:|---:|---:|
| [AS9336 C144](../../runs/as9336_c144_5min/results/finalists.poly) | 181 | 83 | 0 | 2,473,772 | 5 |
| [AS3373380 C148](../../runs/as33733380/results/finalists.poly) | 340 | 152 | 0 | 5,279,725 | 5 |
| [AS3373380 C151](../../runs/as3373380/results/finalists.poly) | 343 | 152 | 1 | 11,329,601 | 5 |

The 13e and 14e winners had identical coefficients and skew for all three numbers. In a
third C151 arm we held 14e fixed and extended the upper q to 30M, the original job's
band. Rows 0 and 1 have the same coefficients. At 27M, row 1 led row 0 by 0.00151%.
At 30M, row 0 led row 1 by 0.00430%, reproducing the original winning skew of
10,878,679. Comparing usable relations per second in matched sieve windows on the
same C151 polynomial would measure which geometry is faster.

[Scores for all 864 configurations](scores.tsv) gives the band score printed by
`polyselect score` for each input row and geometry. `pair_first_row` identifies the
first row with the same integer polynomial pair in that pool, across all saved skews.
To reproduce the top fives, take the highest score for each pair in each arm, then
rank the pairs by decreasing score. `NA` marks the 30M control for the two pools scored
only through 27M. Skews in the table above are rounded to integers.

## Reproduction

Run these commands from the repository root with the three archived pools available.
The scorer uses the pipeline's final-validation integration counts and sample stream.
Replaying these commands reproduced all seven original scorer outputs byte for byte.

```sh
mkdir -p build/lattice-cutoff
score() {
    logi=$1 height=$2 qmax=$3 pool=$4
    area=$(( (1 << logi) * height * 10000000 ))
    build/polyselect score -t 4 -Bf 1073741824 -Bg 536870912 -area "$area" \
        -K 16000 -Keval 256000 -useskew -lattice "$logi,$height" \
        -qband "10000000,$qmax,7" -latseed 2 -nlat 256 -npts 4096 "$pool"
}
for run in as9336_c144_5min as33733380 as3373380; do
    pool="runs/$run/results/finalists.poly"
    score 13 4096 27000000 "$pool" > "build/lattice-cutoff/$run-13e.tsv"
    score 14 8192 27000000 "$pool" > "build/lattice-cutoff/$run-14e.tsv"
done
score 14 8192 30000000 runs/as3373380/results/finalists.poly > build/lattice-cutoff/as3373380-14e-30M.tsv
```

| Input | SHA-256 of `results/finalists.poly` |
|---|---|
| C144 | `c596f0d210c725a7f02a3efbfb11cfb4d0b661b2f955f19af8bf5047c7f58c27` |
| C148 | `01c33a4d9a9c49c99e381c2553829fdf9348b9ddbde39ed5735e852f5fa171fb` |
| C151 | `64b90a94be0277a2c949cc8564197f7e13f5b673c68ece13988e69bca0a0c42f` |

#!/usr/bin/env python3
"""Recover the stage 1 window for each hit in the pilot using exact integers."""
from argparse import ArgumentParser
from collections import Counter
from itertools import groupby
from math import prod
from pathlib import Path
from subprocess import run

QMIN, QMAX = 100_000_000, 110_000_000
PMIN, PMAX = 4_734_506, 11_362_816


def integer_fifth_root(value):
    low, high = 0, 1 << ((value.bit_length() + 4) // 5)
    while high - low > 1:
        mid = (high + low) // 2
        if mid ** 5 > value:
            high = mid
        else:
            low = mid
    return low


def parse_hits(path):
    return {
        tuple(int(line.split()[1]) for line in block.splitlines())
        for block in path.read_text().strip().split("\n\n")
    }


def decompose(y1, factors, p_range):
    # q, p1 and p2 are pairwise coprime. A prime power goes wholly into one.
    factors = [(prime, prod(group)) for prime, group in groupby(factors)]
    subsets = [(1, 0, ())]
    for i, (prime, power) in enumerate(factors):
        subsets.extend(
            (value * power, bits | (1 << i), primes + (prime,))
            for value, bits, primes in subsets[:]
        )

    def progression(primes):
        return (len(primes) == 1 and primes[0] > 5000) or all(100 <= p <= 5000 for p in primes)

    progressions = [(value, bits) for value, bits, primes in subsets
                    if p_range[0] <= value <= p_range[1] and progression(primes)]
    triples = []
    for i, (p1, bits1) in enumerate(progressions):
        for p2, bits2 in progressions[i + 1:]:
            if bits1 & bits2:
                continue
            q = y1 // (p1 * p2)
            if QMIN <= q <= QMAX and all(
                prime <= 200_000 for j, (prime, _) in enumerate(factors)
                if not (bits1 | bits2) & (1 << j)
            ):
                triples.append((q, min(p1, p2), max(p1, p2)))
    if not triples:
        raise ValueError(f"Y1 {y1} has no feasible decomposition")
    return triples


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("shifted", type=Path)
    parser.add_argument("--p-range", nargs=2, type=int, default=(PMIN, PMAX), metavar=("MIN", "MAX"))
    args = parser.parse_args()
    control, shifted = parse_hits(args.control), parse_hits(args.shifted)
    y1s = sorted({hit[-2] for hit in control | shifted})
    result = run(["factor"], input="\n".join(map(str, y1s)) + "\n", capture_output=True, text=True, check=True)
    decompositions = {}
    for line in result.stdout.splitlines():
        value, factors = line.split(":")
        y1 = int(value)
        decompositions[y1] = decompose(y1, list(map(int, factors.split())), args.p_range)

    counts = Counter()
    print("membership\tY1\tY0\tq\tp_min\tp_max\toffset\toffset_over_p2\tin_control\tin_shifted")
    for hit in sorted(control | shifted):
        n, ad, c4, *_, y1, y0 = hit
        target = 5 ** 5 * ad ** 4 * n
        t = (c4 + y1 // 2) % y1 - y1 // 2
        m = -5 * ad * y0 + t * y1
        if 2 * abs(t) > 5 * ad or pow(m, 5, y1 ** 2) != target % y1 ** 2:
            raise ValueError(f"invalid lattice root for Y1 {y1}")
        delta = m - integer_fifth_root(target)
        candidates = []
        for q, pmin, pmax in decompositions[y1]:
            offset = delta // q ** 2
            pp = pmin ** 2
            in_control = offset != 0 and -pp <= 2 * offset < pp
            in_shifted = offset != 0 and -pp <= 4 * offset < 3 * pp
            candidates.append((q, pmin, pmax, offset, in_control, in_shifted))
        expected = (any(c[-2] for c in candidates), any(c[-1] for c in candidates))
        actual = (hit in control, hit in shifted)
        if expected != actual:
            raise ValueError(f"Y1 {y1}: expected membership {expected}, observed {actual}")
        membership = "both" if all(actual) else "shifted" if actual[1] else "control"
        counts[membership] += 1
        for q, pmin, pmax, offset, in_control, in_shifted in candidates:
            print(f"{membership}\t{y1}\t{y0}\t{q}\t{pmin}\t{pmax}\t{offset}\t{offset / pmin ** 2:.9f}"
                  f"\t{int(in_control)}\t{int(in_shifted)}")
    print(f"# unique hits by membership: {dict(counts)}")


if __name__ == "__main__":
    main()

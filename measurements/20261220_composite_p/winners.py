#!/usr/bin/env python3
"""Classify the five exported winners and reconstruct their collision offsets. CPU only.

The winner's own best.poly is post-ropt, so its c4/Y0 are rotated and translated and the
December 8 identity does not hold on it. Y1 is invariant under both, so the winner is matched
back to its raw record in pipeline/top_input.ms (which holds the raw pre-sopt polynomials,
verified against stage1/hits.ms) and the reconstruction runs there.
"""
import random
from pathlib import Path

JOBS = ["c159", "c177", "c189", "c193", "c197"]


def sieve(top):
    c = bytearray(top + 1)
    out = []
    for i in range(2, top + 1):
        if not c[i]:
            out.append(i)
            for j in range(i * i, top + 1, i):
                c[j] = 1
    return out


PRIMES = sieve(200000)


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2; s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


# Seeded, so which of the two factors lands in larges[0] -- and so every f printed from
# min(larges) -- is the same on a rerun. It was an unseeded module-level random.
random.seed(20261220)


def rho(n):
    if n % 2 == 0:
        return 2
    while True:
        x = y = random.randrange(2, n)
        c, d = random.randrange(1, n), 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n; y = (y * y + c) % n
            from math import gcd
            d = gcd(abs(x - y), n)
        if d != n:
            return d


def classify(Y1):
    R = Y1
    for p in PRIMES:
        if R > 200000 and p * p > R:
            break
        if R == 1:
            break
        while R % p == 0:
            R //= p
    if R == 1:
        return 0, []
    if is_prime(R):
        return 1, [R]
    f = rho(R)
    g = R // f
    # cls 2 is reported as two prime progressions and winners.py then divides P by their
    # product, so both halves must really be prime: a cofactor with three large factors would
    # split into a prime and a composite, giving a wrong q and a wrong f under a "prime +
    # prime" label. Y1 = q*p1*p2 has exactly two progressions by construction and a
    # 200,000-smooth q, and a Miller-Rabin sweep of 83,588 sampled hits across all five
    # December 17 jobs found no three-factor cofactor (2026-12-22), but the label should not
    # rest on that holding for the next corpus.
    if not is_prime(f) or not is_prime(g):
        raise ValueError(f"cofactor {R} has three or more large factors: {f} * {g}")
    return 2, sorted([f, g])


def iroot(n, k):
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + k - 1) // k + 1)
    while True:
        y = ((k - 1) * x + n // x ** (k - 1)) // k
        if y >= x:
            return x
        x = y


def recs(p):
    out, r = [], {}
    for line in open(p):
        line = line.strip()
        if not line or line.startswith("#"):
            if r:
                out.append(r); r = {}
            continue
        k, _, v = line.partition(":")
        r[k.strip()] = v.strip()
    if r:
        out.append(r)
    return out


print("| job | winner class | primes > 200,000 | e0 rank | delta sign | f |")
print("|---|---|---|---:|---|---:|")
for j in JOBS:
    d = next(Path("runs/dec17").glob(f"{j}-*"))
    best = recs(d / "results" / "best.poly")[0]
    Y1 = int(best["Y1"])
    cls, larges = classify(Y1)
    raws = recs(d / "pipeline" / "top_input.ms")
    rank, raw = None, None
    for i, r in enumerate(raws):
        if int(r["Y1"]) == Y1:
            rank, raw = i + 1, r
            break
    fs, dsign = "-", "?"
    if raw:
        a, P, m, N = int(raw["c5"]), Y1, -int(raw["Y0"]), int(raw["n"])
        t = int(raw["c4"]) % P
        if 2 * t > P:
            t -= P
        M = 5 * a * m + t * P
        T = 5 ** 5 * a ** 4 * N
        ok = pow(M, 5, P * P) == T % (P * P)
        delta = M - iroot(T, 5)
        dsign = ("+" if delta > 0 else "-") + ("" if ok else " (identity FAILED)")
        if cls == 2:
            q = P // (larges[0] * larges[1])
            fs = "%+.4f" % ((delta // (q * q)) / min(larges) ** 2)
    names = {0: "composite + composite", 1: "prime + composite", 2: "prime + prime"}
    print(f"| {j} | {names[cls]} | {', '.join(str(x) for x in larges) or 'none'} | "
          f"{rank} | {dsign} | {fs} |")

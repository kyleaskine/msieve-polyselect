#!/usr/bin/env python3
"""Scan 2: stage 1's collision offset for the e0 shortlist, reconstructed exactly.

Per measurements/20261208_stage1_offset_sign/README.md: a = c5, P = Y1, m = -Y0, t the centered
residue of c4 modulo P, M = 5*a*m + t*P, T = 5**5 * a**4 * N, and delta = M - iroot5(T), where
stage 1 built delta = qroot + offset*q**2 with 0 <= qroot < q**2. The reconstruction is NOT
translation invariant (translation shifts Y0 by k*Y1 and so moves M modulo P**2), so it must run
on the RAW hits; the shortlist is matched back to them by Y1, which rotation and translation
both preserve.
"""
import sys
from pathlib import Path

JOBS = ["c159", "c177", "c189", "c193", "c197"]
OUT = Path("build/composite_p")


def iroot(n, k):
    if n < 0:
        raise ValueError("negative")
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + k - 1) // k + 1)
    while True:
        y = ((k - 1) * x + n // x ** (k - 1)) // k
        if y >= x:
            return x
        x = y


def raw_records(path, wanted):
    """Yield the raw hit records whose Y1 is in `wanted`."""
    rec, out = {}, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                if rec.get("Y1") in wanted:
                    out.append(dict(rec))
                rec = {}
                continue
            k, _, v = line.partition(":")
            rec[k.strip()] = v.strip()
    if rec.get("Y1") in wanted:
        out.append(dict(rec))
    return out


def main():
    print("# Scan 2: stage 1 collision offset of the e0 best 1,000")
    print()
    print("| job | prime+prime in top 1000 | reconstructed | f < 0 | "
          "f < -0.10 | f < -0.15 | f < -0.20 | f < -0.25 | f < -0.30 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    grand = {"n": 0, "ok": 0}
    cuts = [0.0, -0.10, -0.15, -0.20, -0.25, -0.30]
    gc = [0] * len(cuts)
    all_f = []
    for j in JOBS:
        tf = OUT / f"{j}.top.txt"
        if not tf.exists():
            continue
        pp = {}
        for line in tf.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            f = line.split()
            if int(f[0]) == 2:
                pp[f[7]] = (int(f[1]), int(f[2]), int(f[3]), len(pp) + 1)
        d = next(Path("runs/dec17").glob(f"{j}-*"))
        raws = raw_records(d / "stage1" / "hits.ms", set(pp))
        seen, fs, bad = set(), [], 0
        for r in raws:
            Y1 = r["Y1"]
            if Y1 in seen:
                continue
            seen.add(Y1)
            p1, p2, q, _ = pp[Y1]
            a = int(r["c5"]); P = int(Y1); m = -int(r["Y0"]); N = int(r["n"])
            t = int(r["c4"]) % P
            if 2 * t > P:
                t -= P
            M = 5 * a * m + t * P
            T = 5 ** 5 * a ** 4 * N
            if pow(M, 5, P * P) != T % (P * P):
                bad += 1
                continue
            delta = M - iroot(T, 5)
            if q == 0:
                bad += 1
                continue
            off = delta // (q * q)
            fs.append(off / min(p1, p2) ** 2)
        counts = [sum(1 for x in fs if x < c) for c in cuts]
        for i, c in enumerate(counts):
            gc[i] += c
        all_f += fs
        grand["n"] += len(pp); grand["ok"] += len(fs)
        print(f"| {j} | {len(pp)} | {len(fs)}" + (f" (+{bad} failed)" if bad else "") + " | "
              + " | ".join(str(c) for c in counts) + " |")
    print(f"| **all five** | {grand['n']} | {grand['ok']} | "
          + " | ".join(str(c) for c in gc) + " |")
    if all_f:
        all_f.sort()
        print()
        print(f"f range {all_f[0]:+.4f} to {all_f[-1]:+.4f}, median "
              f"{all_f[len(all_f)//2]:+.4f}, negative share "
              f"{100.0*sum(1 for x in all_f if x < 0)/len(all_f):.1f}%")


main()

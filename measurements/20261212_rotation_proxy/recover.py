"""Recover the raw hit of a degree-5 stage 1 family from a saved seed or finalist."""
import argparse
from pathlib import Path

from audit import check, error, parse, quality, read_json, rotations


def fifth_root(x):
    y = 1 << ((x.bit_length() + 4) // 5)
    while True:
        z = (4*y + x // y**4) // 5
        if z >= y:
            return y
        y = z


def center(v, d):
    v %= d
    return v-d if 2*v > d else v


def recover(poly):
    """Invert the invariants of the stage 1 expansion in src/stage1/coeff.cpp."""
    n, m, p = poly["n"], -poly["Y0"], poly["Y1"]
    val = sum(poly[f"c{i}"] * m**i * p**(5-i) for i in range(6))
    lam, rem = divmod(val, n)
    assert rem == 0 and lam != 0 and p > 1
    a, rem = divmod(poly["c5"], lam)
    assert rem == 0 and a > 0

    # Translation preserves m modulo p. Lift the transformed root modulo p^2
    # and select its representative nearest the integer fifth root.
    T = 5 * (5*a)**4 * n
    x = (5*a*m) % p
    assert (T-x**5) % p == 0
    x += p * (((T-x**5)//p) * pow(5*x**4, -1, p) % p)
    t = fifth_root(T)
    M = t + center(x-t, p*p)
    assert (M**5-T) % (p*p) == 0
    b = center(M * pow(p, -1, 5*a), 5*a)
    m0 = (M-b*p) // (5*a)
    assert m0 > 0 and (m0-m) % p == 0

    # Read the balanced coefficients from N = sum(c_i m0^i p^(5-i)).
    raw = dict(n=n, Y0=-m0, Y1=p)
    z = n
    inv = pow(p, -1, m0)
    for i in range(5):
        c = center(z * inv**(5-i), m0)
        raw[f"c{i}"] = c
        z, rem = divmod(z - c*p**(5-i), m0)
        assert rem == 0
    assert z == a
    raw["c5"] = z
    return raw


def denominator(h):
    """Independent direct scan for the minimizing denominator."""
    return min((error(n, d, q), q) for n, d in rotations(h, 128) for q in range(1, 1001))[1]


def report(path):
    if path.suffix == ".poly":
        lines = [s for s in path.read_text().splitlines() if s and not s.startswith(("#", "skew:"))]
        rows = [dict(poly=parse("\n".join(lines)), parent="best", score="-")]
    else:
        summary = read_json(path)
        rows = [summary["winner"]] + summary["finalists"]
    seen = {}
    for row in rows:
        parent, poly = row["parent"], row["poly"]
        h = recover(poly)
        if parent in seen:
            assert seen[parent] == h
            continue
        seen[parent] = h
        check(h)
        print(path, parent, row["score"], h["c5"], abs(poly["c5"] // h["c5"]),
              denominator(h), f"{quality(h):.10g}", sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="results/summary.json or best.poly")
    print("source", "parent", "score", "raw_ad", "abs_lambda", "denominator", "Q", sep="\t")
    for file in parser.parse_args().files:
        report(file)

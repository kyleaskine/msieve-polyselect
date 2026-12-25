#!/usr/bin/env python3
"""The band model's predicted relations per special-q against what the siever got.

For each job: score the chosen polynomial at the parameters cuda-sieve actually
used, and compare the model's per-q-point yields with the realized relations per q
from the siever's run log.  Usage: calibrate.py ROOT   (ROOT as in summarize.py)
"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
POLY = os.environ.get("POLYSELECT", os.path.join(HERE, "..", "..", "..", "build", "polyselect"))
sys.path.insert(0, HERE)
from summarize import actual_params, relq, state  # noqa: E402


def main():
    root = sys.argv[1]
    print("\t".join(["job", "digits", "actual_lpb", "q_band_Mq", "model_rel_per_q(7 points)",
                     "model_mean", "sieve_rel_per_q", "model/sieve"]))
    for d in sorted(os.listdir(root)):
        jd = os.path.join(root, d)
        poly = os.path.join(jd, "chosen.poly")
        if not (os.path.isdir(jd) and os.path.exists(poly)):
            continue
        p = actual_params(jd)
        pts = relq(jd)
        if not (p and pts):
            continue
        area = 2 ** (2 * p["logI"] - 1) * p["area_q"]
        cmd = ["nice", "-n", "19", POLY, "score", "-t", "4", "-useskew",
               "-Bf", repr(float(2 ** p["lpba"])), "-Bg", repr(float(2 ** p["lpbr"])),
               "-area", repr(float(area)), "-lattice", f"{p['logI']},{p['J']}",
               "-qband", f"{p['q0']},{p['q1']},7", poly]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode:
            sys.exit(f"polyselect score failed on {d}: {out.stderr.strip()[:200]}")
        f = out.stdout.strip().split("\t")
        model = [float(x) for x in f[4:]]
        mean = sum(model) / len(model)
        got = pts[-1][2]  # cumulative relations per q at the end of the band
        st = state(jd)
        print("\t".join([d, str(len(st.get("n", ""))), f"{p['lpbr']}/{p['lpba']}",
                         f"{p['q0']/1e6:.2f}-{p['q1']/1e6:.2f}",
                         " ".join(f"{m:.0f}" for m in model),
                         f"{mean:.1f}", f"{got:.1f}", f"{mean/got:.2f}"]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Summarize a 3x3 progression-range sweep (stage1 + production sopt + optional Y1-free sopt).

Usage: python3 measurements/20261227_pscale_sweep/analyze.py build/pscale_sweep/<target>
"""
import math
import os
import re
import sys


def parse_stage1_log(path):
    text = open(path).read()
    m_hdr = re.search(r"specialq (\d+) - (\d+) other (\d+) - (\d+)", text)
    m_sum = re.search(
        r"coeff \d+: (\d+) polys in ([0-9.]+) s; (\d+) batches, (\d+) q roots of (\d+), "
        r"(\d+) collisions.*?engine ([0-9.]+) s.*?planes max (\d+) \((\d+) multi\)",
        text,
    )
    if not m_hdr or not m_sum:
        raise RuntimeError(f"failed to parse {path}")
    return {
        "q_lo": int(m_hdr.group(1)),
        "q_hi": int(m_hdr.group(2)),
        "p_min": int(m_hdr.group(3)),
        "p_max": int(m_hdr.group(4)),
        "polys": int(m_sum.group(1)),
        "coeff_s": float(m_sum.group(2)),
        "batches": int(m_sum.group(3)),
        "qroots": int(m_sum.group(4)),
        "collisions": int(m_sum.group(6)),
        "engine_s": float(m_sum.group(7)),
        "planes_max": int(m_sum.group(8)),
        "planes_multi": int(m_sum.group(9)),
    }


def parse_hits_ms(path):
    """Return list of (P, abs_nu, P_over_nu, opp_sign) per polynomial in hits.ms."""
    out = []
    cur = {}
    for line in open(path):
        line = line.strip()
        if not line or line[0] in "#ns":
            continue
        if ": " not in line:
            continue
        k, v = line.split(": ", 1)
        cur[k] = int(v)
        if len(cur) == 8:
            y0 = cur["Y0"]
            y1 = cur["Y1"]
            nu = cur["c3"] + cur["c2"] * y1 / (-y0)
            abs_nu = abs(nu)
            pn = y1 / abs_nu if abs_nu > 0 else float("inf")
            opp = (nu * cur["c5"]) < 0
            out.append((y1, abs_nu, pn, opp))
            cur = {}
    return out


def parse_prod_sopt(path):
    """Return list of exp_E (from '# side 1 lognorm ..., exp_E X.XX, ...')."""
    e0 = []
    for line in open(path):
        if line.startswith("# side 1 "):
            m = re.search(r"exp_E ([0-9.+-]+)", line)
            if m:
                e0.append(float(m.group(1)))
    return e0


def parse_spread_sopt(path):
    """Return list of (exp_E, abs_lambda) from sopt_spread driver output."""
    out = []
    for line in open(path):
        parts = line.split()
        if len(parts) >= 4:
            out.append((float(parts[3]), abs(float(parts[2]))))
    return out


def pct(sorted_vals, p):
    if not sorted_vals:
        return float("nan")
    idx = min(len(sorted_vals) - 1, max(0, int(len(sorted_vals) * p)))
    return sorted_vals[idx]


def main():
    base = sys.argv[1]
    timings_path = os.path.join(base, "timings.txt")
    arms = []
    for line in open(timings_path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tag, mult, scale, s1_wall, load1, sopt_wall = line.split()
        rd = os.path.join(base, tag)
        st = parse_stage1_log(os.path.join(rd, "logs", "stage1.log"))
        hits = parse_hits_ms(os.path.join(rd, "stage1", "hits.ms"))
        e0 = parse_prod_sopt(rd + ".sopt.txt")
        assert len(hits) == st["polys"], f"{tag}: hits.ms {len(hits)} != log {st['polys']}"
        assert len(e0) == st["polys"], f"{tag}: sopt {len(e0)} != log {st['polys']}"

        # Also load Y1-free sopt if present
        y1_std_path = rd + ".spread_std.txt"
        y1_multi_path = rd + ".spread_multi.txt"
        y1_std = parse_spread_sopt(y1_std_path) if os.path.exists(y1_std_path) else None
        y1_multi = parse_spread_sopt(y1_multi_path) if os.path.exists(y1_multi_path) else None

        pn = sorted(h[2] for h in hits)
        lognu = sorted(math.log10(h[1]) for h in hits if h[1] > 0)
        opp_frac = sum(1 for h in hits if h[3]) / len(hits) if hits else 0.0
        e0_s = sorted(e0)

        # coeff_s in stage1.log is wall_now() (system_clock, excluding CUDA context startup,
        # same basis as tools/bench_box.sh); wall_s from date includes process startup/export.
        hrs = st["coeff_s"] / 3600.0
        arms.append({
            "tag": tag,
            "mult": int(mult),
            "scale": float(scale),
            "proc_wall_s": float(s1_wall),
            "coeff_s": st["coeff_s"],
            "load1": float(load1),
            "hrs": hrs,
            "st": st,
            "hits": hits,
            "e0": e0,
            "e0_s": e0_s,
            "pn": pn,
            "lognu": lognu,
            "opp_frac": opp_frac,
            "y1_std": y1_std,
            "y1_multi": y1_multi,
        })

    ctrl = next(a for a in arms if a["tag"] == "m64_s2.4")
    # Control e0 tail thresholds (top 5%, top 1%, top 0.5% of control hits)
    t5 = pct(ctrl["e0_s"], 0.05)
    t1 = pct(ctrl["e0_s"], 0.01)
    t05 = pct(ctrl["e0_s"], 0.005)
    ctrl_rate = ctrl["st"]["polys"] / ctrl["hrs"]
    ctrl_t5_rate = sum(1 for x in ctrl["e0"] if x <= t5) / ctrl["hrs"]
    ctrl_t1_rate = sum(1 for x in ctrl["e0"] if x <= t1) / ctrl["hrs"]

    print(f"=== {os.path.basename(base.rstrip('/'))} (control = m64_s2.4) ===")
    print(f"Control e0 thresholds: p5={t5:.2f}, p1={t1:.2f}, p0.5={t05:.2f}")
    print()
    print("| arm | p_min | p_max | batches | planes (multi) | coeff s | polys | polys/hr | vs ctrl | med P/|nu| | p10 P/|nu| | med log10|nu| | opp | mean e0 | p1 e0 | <=p5/hr (x) | <=p1/hr (x) |")
    print("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in arms:
        st = a["st"]
        rate = st["polys"] / a["hrs"]
        c5 = sum(1 for x in a["e0"] if x <= t5) / a["hrs"]
        c1 = sum(1 for x in a["e0"] if x <= t1) / a["hrs"]
        print(
            f"| {a['tag']} | {st['p_min']:,} | {st['p_max']:,} | {st['batches']} | "
            f"{st['planes_max']} ({st['planes_multi']}) | {st['coeff_s']:.1f} | {st['polys']:,} | "
            f"{rate:,.0f} | {rate / ctrl_rate:.2f}x | {pct(a['pn'], 0.5):.3g} | {pct(a['pn'], 0.1):.3g} | "
            f"{pct(a['lognu'], 0.5):.2f} | {a['opp_frac']:.3f} | "
            f"{sum(a['e0'])/len(a['e0']):.3f} | {pct(a['e0_s'], 0.01):.2f} | "
            f"{c5:,.0f} ({c5/ctrl_t5_rate:.2f}x) | {c1:,.0f} ({c1/ctrl_t1_rate:.2f}x) |"
        )

    if any(a["y1_multi"] is not None for a in arms):
        print()
        print("=== Production exact vs Y1-free sopt (PS_MULTI=1) on identical hits ===")
        ctrl_std = sorted(x[0] for x in ctrl["y1_std"])
        ctrl_mul = sorted(x[0] for x in ctrl["y1_multi"])
        ts5, ts1 = pct(ctrl_std, 0.05), pct(ctrl_std, 0.01)
        tm5, tm1 = pct(ctrl_mul, 0.05), pct(ctrl_mul, 0.01)
        cs5 = sum(1 for x in ctrl["y1_std"] if x[0] <= ts5) / ctrl["hrs"]
        cs1 = sum(1 for x in ctrl["y1_std"] if x[0] <= ts1) / ctrl["hrs"]
        cm5 = sum(1 for x in ctrl["y1_multi"] if x[0] <= tm5) / ctrl["hrs"]
        cm1 = sum(1 for x in ctrl["y1_multi"] if x[0] <= tm1) / ctrl["hrs"]
        print(f"Control thresholds: std p5={ts5:.3f} p1={ts1:.3f} | Y1-free p5={tm5:.3f} p1={tm1:.3f}")
        print()
        print("| arm | std mean e0 | std p1 | std <=p5/hr (x) | std <=p1/hr (x) | Y1-free mean | Y1-free p1 | Y1-free <=p5/hr (x) | Y1-free <=p1/hr (x) | med |lam| std -> Y1-free |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for a in arms:
            if not a["y1_std"] or not a["y1_multi"]:
                continue
            es = [x[0] for x in a["y1_std"]]
            em = [x[0] for x in a["y1_multi"]]
            ls = sorted(x[1] for x in a["y1_std"])
            lm = sorted(x[1] for x in a["y1_multi"])
            r_s5 = sum(1 for x in es if x <= ts5) / a["hrs"]
            r_s1 = sum(1 for x in es if x <= ts1) / a["hrs"]
            r_m5 = sum(1 for x in em if x <= tm5) / a["hrs"]
            r_m1 = sum(1 for x in em if x <= tm1) / a["hrs"]
            print(
                f"| {a['tag']} | {sum(es)/len(es):.3f} | {pct(sorted(es), 0.01):.3f} | "
                f"{r_s5:,.0f} ({r_s5/cs5:.2f}x) | {r_s1:,.0f} ({r_s1/cs1:.2f}x) | "
                f"{sum(em)/len(em):.3f} | {pct(sorted(em), 0.01):.3f} | "
                f"{r_m5:,.0f} ({r_m5/cm5:.2f}x) | {r_m1:,.0f} ({r_m1/cm1:.2f}x) | "
                f"{pct(ls, 0.5):,.0f} -> {pct(lm, 0.5):,.0f} |"
            )


if __name__ == "__main__":
    main()

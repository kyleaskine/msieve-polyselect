#!/usr/bin/env python3
"""Per-job summary of the cuda-factor runs: polyselect phases, cost against the
sieve, scoring parameters against the ones the siever actually used, and the
realized relations per special-q.  Usage: summarize.py ROOT [what]

ROOT is a directory of cuda-factor job directories (runs/cuda_factor_jobs_20261222
holds the harvested copy).  `what` is summary | phases | relq | params (default all).
"""
import datetime as dt, json, os, re, sys

TS = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]")


def jobs(root):
    for d in sorted(os.listdir(root)):
        jd = os.path.join(root, d)
        if os.path.isdir(jd) and os.path.exists(os.path.join(jd, "polyselect.log")):
            yield d, jd


def last_run(jd):
    """The final (post-resume) segment of polyselect.log."""
    text = open(os.path.join(jd, "polyselect.log")).read()
    heads = re.findall(r"^=== \d{4}-\d\d-\d\d .*?polyselect ", text, re.M)
    segs = re.split(r"^=== \d{4}-\d\d-\d\d .*?polyselect ", text, flags=re.M)
    return text, segs[-1], max(1, len(heads))


def state(jd):
    p = os.path.join(jd, "state.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def scored_params(seg):
    m = re.search(r"job:(\d+),(\d+),(\d+),(\d+)\s+--lattice (\d+),(\d+)\s+--qband (\d+),(\d+),(\d+)", seg)
    if not m:
        return None
    return dict(lpbr=int(m[1]), lpba=int(m[2]), logI=int(m[5]), J=int(m[6]),
                q0=int(m[7]), q1=int(m[8]), area_q=int(m[4]))


def actual_params(jd):
    p = os.path.join(jd, "sieve.log")
    if not os.path.exists(p):
        return None
    sl = open(p).read()
    a = re.search(r"lpbr / lpba: (\d+) / (\d+)", sl)
    g = re.search(r"geometry:\s+logI=(\d+), J=(\d+)", sl)
    b = re.search(r"band:\s+qmin=(\d+) \(proj qmax ~([\d.]+)M", sl)
    if not (a and g and b):
        return None
    return dict(lpbr=int(a[1]), lpba=int(a[2]), logI=int(g[1]), J=int(g[2]),
                q0=int(b[1]), q1=int(float(b[2]) * 1e6), area_q=int(b[1]))


def phases(seg):
    """Wall-clock seconds per pipeline phase, from the framed log's timestamps."""
    lines = seg.splitlines()
    t0 = next((dt.datetime.strptime(TS.search(l)[1], "%Y-%m-%d %H:%M:%S")
               for l in lines if TS.search(l)), None)
    if t0 is None or not re.search(r"best\.poly at", seg):
        return None
    def mark(pat):
        hits = [dt.datetime.strptime(TS.search(l)[1], "%Y-%m-%d %H:%M:%S")
                for l in lines if re.search(pat, l) and TS.search(l)]
        return (hits[-1] - t0).total_seconds() if hits else None
    total = float(re.search(r"best\.poly at ([\d.]+) s", seg)[1])
    s1 = float(re.search(r"stage 1 done at ([\d.]+) s", seg)[1])
    ranked = float(re.search(r"ranked at ([\d.]+) s", seg)[1])
    order = [("resopt", r"Stage 2 size optimization: effort \d+, (\d+)/\1 inputs"),
             ("breadth", r"Stage 3 breadth: (\d+)/\1 searches"),
             ("breadth_score", r"Stage 3 breadth scoring: (\d+)/\1 rows"),
             ("depth", r"Stage 3 depth: (\d+)/\1 families"),
             ("depth_score", r"Stage 3 depth scoring: (\d+)/\1 rows"),
             ("murphy", r"Stage 3 Murphy \(depth pools\): (\d+)/\1 searches")]
    out = {"total": total, "stage1": round(s1, 1), "e0_tail": round(ranked - s1, 1)}
    prev = ranked
    for name, pat in order:
        t = mark(pat)
        out[name] = None if t is None else round(t - prev, 1)
        if t is not None:
            prev = t
    out["final_score"] = round(total - prev, 1)
    return out


def sieve_wall(jd):
    """Siever wall seconds from the run log's last mark: the band only, 30-60 s
    short of the whole sieve stage that state.json records."""
    p = os.path.join(jd, "sieve.runlog")
    if not os.path.exists(p):
        return None
    marks = re.findall(r"\+(\d+)s", open(p).read())
    return int(marks[-1]) if marks else None


def relq(jd):
    """Local and cumulative relations per special-q from the siever's run log."""
    p = os.path.join(jd, "sieve.runlog")
    if not os.path.exists(p):
        return []
    pat = re.compile(r"\+(\d+)s\s+q=(\d+) nq=(\d+) rel=(\d+)")
    pts, prev, out = [], (0, 0, 0, 0), []
    for line in open(p):
        m = pat.search(line)
        if m:
            pts.append(tuple(int(x) for x in m.groups()))
    for q in pts:
        dnq, drel = q[2] - prev[2], q[3] - prev[3]
        if dnq:
            out.append((q[1], drel / dnq, q[3] / q[2]))
        prev = q
    return out


def main():
    root = sys.argv[1]
    what = sys.argv[2] if len(sys.argv) > 2 else "all"
    rows = []
    for name, jd in jobs(root):
        text, seg, nruns = last_run(jd)
        st = state(jd)
        sv, po = st.get("stages", {}).get("sieve", {}), st.get("stages", {}).get("post", {})
        def grab(pat, cast=str, s=seg):
            m = re.findall(pat, s, re.M)
            return cast(m[-1]) if m else None
        ph = phases(seg)
        rows.append(dict(
            job=name, digits=len(st.get("n", "")), runs=nruns,
            target=grab(r"hit target (\d+)", int), hits=grab(r"stage 1 complete: (\d+) polynomials", int),
            units=grab(r"polynomials from (\d+) units", int), inputs=grab(r"Inputs: (\d+)", int),
            poly_s=(ph or {}).get("total"), sieve_s=sv.get("seconds") or sieve_wall(jd), post_s=po.get("seconds"),
            q_count=sv.get("q_count"), raw=sv.get("raw_relations"),
            score=grab(r"^Score: ([\d.eE+]+)", str), murphyE=grab(r"MurphyE: ([\d.eE+-]+)", str),
            tracker_e=grab(r"msieve E at its best skew\): ([\deE.+-]+) ", str),
            winner=grab(r"Winner: (.+)", str), phases=ph,
            scored=scored_params(seg), actual=actual_params(jd), relq=relq(jd)))

    if what in ("all", "summary"):
        hdr = ["job", "digits", "runs", "target", "hits", "overshoot", "units", "inputs",
               "poly_s", "sieve_s", "post_s", "poly/sieve", "rel_per_q", "score", "murphyE", "tracker_e", "winner"]
        print("# per-job summary")
        print("\t".join(hdr))
        for r in rows:
            r["overshoot"] = round(r["hits"] / r["target"], 2) if r["hits"] and r["target"] else None
            r["poly/sieve"] = round(r["poly_s"] / r["sieve_s"], 2) if r["poly_s"] and r["sieve_s"] else None
            r["rel_per_q"] = round(r["raw"] / r["q_count"], 1) if r["raw"] and r["q_count"] else None
            print("\t".join("" if r.get(h) is None else str(r[h]) for h in hdr))
        print()

    if what in ("all", "phases"):
        keys = ["total", "stage1", "e0_tail", "resopt", "breadth", "breadth_score",
                "depth", "depth_score", "murphy", "final_score"]
        print("# polyselect wall seconds per phase (last run of each job)")
        print("\t".join(["job", "digits"] + keys))
        for r in rows:
            if not r["phases"]:
                continue
            print("\t".join([r["job"], str(r["digits"])] +
                            ["" if r["phases"].get(k) is None else str(r["phases"][k]) for k in keys]))
        print()

    if what in ("all", "params"):
        print("# scoring parameters (from polyselect-defaults.json) vs what cuda-sieve chose")
        print("\t".join(["job", "digits", "scored_lpb", "scored_logI,J", "scored_qband",
                         "actual_lpb", "actual_logI,J", "actual_qband"]))
        for r in rows:
            s, a = r["scored"], r["actual"]
            if not s:
                continue
            f = lambda p: (f"{p['lpbr']}/{p['lpba']}", f"{p['logI']},{p['J']}",
                           f"{p['q0']/1e6:.2f}-{p['q1']/1e6:.2f}M") if p else ("", "", "")
            print("\t".join([r["job"], str(r["digits"])] + list(f(s)) + list(f(a))))
        print()

    if what in ("all", "relq"):
        print("# realized relations per special-q (siever run log)")
        print("\t".join(["job", "digits", "q", "local_rel_per_q", "cum_rel_per_q"]))
        for r in rows:
            for q, loc, cum in r["relq"]:
                print(f"{r['job']}\t{r['digits']}\t{q}\t{loc:.1f}\t{cum:.1f}")


if __name__ == "__main__":
    main()

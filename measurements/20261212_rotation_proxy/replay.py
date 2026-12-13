"""Generate the replay commands and compare actual winners against the archives."""
from audit import parse, poly_key, read_json
from prepare_replay import BASE, OUT, RUNS, digest, save
from recover import recover

BINARY = RUNS.parent / "build/polyselect"
FIELDS = """params lattice qband extract resopt_effort seeds budget maxcells depth_maxcells
            depth_seeds murphy_seeds rerank keep score_top finalists maxlines umax""".split()


def baseline(job):
    return BASE[job.split("-")[0]]


def commands(run, source, settings):
    assert set(settings) == {"policy", *FIELDS}
    assert settings["policy"] in ("legacy-v1", "canonical-v1")
    common = ["--run-dir", str(run), "--slice", "5", "--sopt-threads", "8"]
    yield [str(BINARY), "import", *common, "--input", str(source), "--policy", settings["policy"]]
    opts = [arg for k in FIELDS for arg in ("--"+k.replace("_", "-"), str(settings[k]))]
    yield [str(BINARY), "ropt", *common, *opts, "--launch", "30", "--workers", "2",
           "--ropt-threads", "2", "--score-threads", "8"]


def groups(run):
    top = [poly_key(parse(b)) for b in (run / "pipeline/top_input.ms").read_text().strip().split("\n\n")]
    seeds = {s["parent"]: poly_key(recover(s["poly"])) for s in read_json(run / "seeds.json")
             if s["content"] == 1}
    depth = {seeds[row["parent"]] for row in read_json(run / "scores/depth.json")}
    settings = read_json(run / "settings.json")
    assert len(top) == len(set(top)) == settings["extract"]
    assert len(seeds) == len(set(seeds.values())) == settings["seeds"]
    assert len(depth) == settings["depth_seeds"]
    assert depth <= set(seeds.values()) <= set(top)
    return top, seeds, depth


def compare(ref, run):
    before, after = [read_json(d / "results/summary.json") for d in (ref, run)]
    assert before["n"] == after["n"] and before["objective"] == after["objective"]
    assert read_json(ref / "settings.json") == read_json(run / "settings.json")
    a, b = before["winner"], after["winner"]
    top0, seeds0, depth0 = groups(ref)
    top, seeds, depth = groups(run)
    old, new = seeds0[a["parent"]], seeds[b["parent"]]
    assert old == poly_key(recover(a["poly"])) and new == poly_key(recover(b["poly"]))
    return dict(original_count=before["input_polynomials"], replay_count=after["input_polynomials"],
                original_build=before["settings"]["build"], replay_build=after["settings"]["build"],
                original_score=a["score"], replay_score=b["score"],
                score_change_pct=100*(b["score"]/a["score"]-1),
                same_family=old == new, same_polynomial=poly_key(a["poly"]) == poly_key(b["poly"]),
                same_poly_and_skew=a["poly"] == b["poly"],
                original_winner_e0_rank=top.index(old)+1 if old in top else None,
                original_winner_seed=next((i for i, k in seeds.items() if k == old), None),
                original_winner_in_depth=old in depth,
                replay_winner_e0_rank=top.index(new)+1, replay_winner_seed=b["parent"],
                e0_overlap=len(set(top0) & set(top)), seed_overlap=len(set(seeds0.values()) & set(seeds.values())),
                depth_overlap=len(depth0 & depth))


def inputs(job):
    source = OUT / (job + ".ms")
    info = read_json(OUT / (job + ".json"))
    assert info["input_sha256"] == digest(source), f"input hash mismatch: {job}"
    return source, info


def check_import(run, info):
    assert read_json(run / "checkpoints/raw.json")["signature"]["sha256"] == info["input_sha256"]
    assert read_json(run / "import/e0.json")["count"] == info["count"]
    check_sopt(run, "sopt_e0")


def check_sopt(run, stage):
    log = (run / f"logs/{stage}.log").read_text()
    assert "GPU port with exact fallback" in log and "using recovered rotation" in log, stage


def report(job):
    run = OUT / job
    # Completed runs retain the input digest in the raw checkpoint.
    info = read_json(OUT / (job + ".json"))
    assert read_json(run / "status.json")["stage"] == "complete"
    check_import(run, info)
    check_sopt(run, "resopt")
    for phase in ("breadth", "depth", "murphy"):
        steps = list((run / "checkpoints" / phase).glob("s*.json"))
        assert steps, phase
        for step in steps:
            log = run / "logs" / phase / step.with_suffix(".log").name
            assert "device log verified" in log.read_text(), log
    result = compare(baseline(job), run)
    assert result["replay_count"] == info["count"]
    result["sopt_e0_seconds"] = read_json(run / "checkpoints/sopt_e0.json")["seconds"]
    save(OUT / (job + ".comparison.json"), result)
    return result

"""CPU-only end-to-end smoke test on a small sample of each prepared pool."""
import os
from pathlib import Path
import subprocess
import tempfile

from prepare_replay import JOBS
from replay import BINARY, baseline, commands, compare, inputs, read_json


def smoke(job):
    source, info = inputs(job)
    ref = baseline(job)
    settings = read_json(ref / "settings.json")
    control = compare(ref, ref)
    assert control["same_poly_and_skew"] and control["depth_overlap"] == 16
    settings.update(extract=6, resopt_effort=5, seeds=2, budget=.5, maxlines=100,
                    maxcells=1e7, depth_maxcells=3e7, depth_seeds=2, murphy_seeds=1,
                    rerank=4, keep=4, score_top=3, finalists=3)
    with tempfile.TemporaryDirectory(dir=BINARY.parent) as scratch:
        run = Path(scratch) / "run"
        sample = Path(scratch) / "sample.ms"
        with source.open("rb") as f:
            sample.write_bytes(b"\n\n".join(f.read(16384).split(b"\n\n")[:12])+b"\n\n")
        for cmd in commands(run, sample, settings):
            for flag in ("--workers", "--ropt-threads", "--sopt-threads", "--score-threads"):
                if flag in cmd:
                    cmd[cmd.index(flag)+1] = "1"
            subprocess.run([*cmd, "--cpu"], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        assert read_json(run / "settings.json") == settings
        assert read_json(run / "import/e0.json")["count"] == 12
        assert read_json(run / "status.json")["stage"] == "complete"
        assert compare(run, run)["replay_count"] == 12
        print(job, info["count"], "input hash and CPU pipeline OK", flush=True)


if __name__ == "__main__":
    for job in JOBS:
        smoke(job)

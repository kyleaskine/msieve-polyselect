"""Run the three prepared replays sequentially when the host GPU is free."""
import argparse
import fcntl
import os
import signal
import subprocess
import time

from prepare_replay import JOBS, OUT, RUNS, digest, read_json
from replay import BINARY, baseline, check_import, commands, inputs, report

STOP = OUT / "STOP"
LOG = OUT / "queue.log"
GATE = """sh tests/gpu_free.sh || exit 75
test ! -e "$1" || exit 75
shift
exec nice -n 19 "$@"
"""


def log(*items):
    print(time.strftime("[%F %T]"), *items, flush=True)


def check_stop():
    if STOP.exists():
        raise SystemExit(f"stopped by {STOP}")


def interrupt(signum, frame):
    raise SystemExit(f"queue received signal {signum}")


def guarded(job, cmd, binary_sha):
    stage = cmd[1]
    while True:
        check_stop()
        assert digest(BINARY) == binary_sha, "build/polyselect changed during queue"
        log(job, "checking GPU for", stage)
        started = time.time()
        worker = subprocess.Popen(["sh", "-c", GATE, "guard", str(STOP), *cmd], start_new_session=True)
        try:
            while True:
                try:
                    rc = worker.wait(timeout=3)
                    break
                except subprocess.TimeoutExpired:
                    # Only check for new LA while *our own* process holds the GPU.
                    # This override never reaches a launch or a retry.
                    if STOP.exists() or subprocess.call(["sh", "tests/gpu_free.sh"],
                                                       env=dict(os.environ, FORCE_GPU="1")):
                        log(job, "pausing", stage, "for STOP or linear algebra")
                        rc = 75
                        break
        finally:
            if worker.poll() is None:
                # A test-sieve driver may have a bench process in its session.
                try:
                    os.killpg(worker.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                worker.wait()
        if rc != 75:
            log(job, stage, f"exit {rc}, {time.time()-started:.1f} wall seconds")
            if rc:
                raise SystemExit(rc)
            return
        for _ in range(20):
            check_stop()
            time.sleep(3)


def run_queue(jobs, finish):
    for var in ("FORCE_GPU", "GPU_FREE_IGNORE_PIDS", "GPU_IDLE_MAX", "GPU_MEM_MAX"):
        os.environ.pop(var, None)
    sha = digest(BINARY)
    log("queue PID", os.getpid(), "binary SHA256", sha)
    for job in jobs:
        check_stop()
        run = OUT / job
        status = run / "status.json"
        if not status.exists() or read_json(status)["stage"] != "complete":
            source, info = inputs(job)
            settings = read_json(baseline(job) / "settings.json")
            for cmd in commands(run, source, settings):
                guarded(job, cmd, sha)
                if cmd[1] == "import":
                    check_import(run, info)
        log(job, report(job))
    if finish:
        finish(sha)
    log("all replays complete")


def main(jobs=JOBS, finish=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["launch", "run", "status", "report"])
    action = parser.parse_args().action
    os.chdir(RUNS.parent)
    if not __debug__:
        raise SystemExit("enable Python assertions for replay validation")
    if action == "report":
        for job in jobs:
            status = OUT / job / "status.json"
            if status.exists() and read_json(status)["stage"] == "complete":
                print(job, report(job))
        return
    with (OUT / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            active = False
        except BlockingIOError:
            active = True
        if action == "status":
            print("queue", "active" if active else "inactive", "STOP" if STOP.exists() else "")
            if LOG.exists():
                print("\n".join(LOG.read_text().splitlines()[-6:]))
            return
        if active:
            raise SystemExit("queue already active")
        check_stop()
        if action == "launch":
            # Fork with the lock held so there is no second-launch race.
            with LOG.open("a") as out, open(os.devnull) as null:
                pid = os.fork()
                if pid:
                    print("queue PID", pid, LOG)
                    return
                os.setsid()
                os.dup2(null.fileno(), 0)
                os.dup2(out.fileno(), 1)
                os.dup2(out.fileno(), 2)
        signal.signal(signal.SIGTERM, interrupt)
        os.nice(19)
        run_queue(jobs, finish)


if __name__ == "__main__":
    main()

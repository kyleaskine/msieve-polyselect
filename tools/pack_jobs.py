#!/usr/bin/env python3
"""Preview: python3 tools/pack_jobs.py work [--active JOB]
Add --delete to archive completed jobs as work/JOB.tar.zst and remove verified sources.
Linux, GNU tar, zstd. Archives are for analysis, not resuming a run.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def select(job, paths):
    files = []
    for path in paths:
        rel = path.relative_to(job)
        if path.is_symlink():
            if rel.parts[0] == 'results' or path.name.startswith(('hits.ms', 'hits.poly')):
                raise ValueError(f'symlinked result or hits at {rel}')
            continue
        if path.is_dir():
            if path.name == 'results' and len(rel.parts) > 1:
                raise ValueError(f'nested job at {rel}')
            if path.is_mount():
                raise ValueError(f'mounted directory at {rel}')
            continue
        if not path.is_file():
            raise ValueError(f'special file at {rel}')
        group = rel.parts[0]
        if (group == 'results' or path.suffix == '.json'
                or (len(rel.parts) == 1 and path.name not in ('e0.txt', 'e0.log')
                    and path.suffix in ('.txt', '.poly', '.ms', '.log'))
                or (group == 'logs' and len(rel.parts) == 2 and path.suffix == '.log')
                or (group == 'pipeline' and path.name in ('top_input.ms', 'resopt_output.txt'))
                or (group in ('stage1', 'import') and
                    (path.name.startswith(('hits.ms', 'hits.poly')) or path.name == 'e0_rank.txt'))):
            files.append(rel)
    if not any(p.parts[0] == 'results' for p in files):
        raise ValueError('empty results')
    return sorted(files)


def check_hits(job, files):
    summary = Path('stage1/summary.json')
    if summary not in files:
        return
    meta = json.loads((job/summary).read_text())
    if not any(p.as_posix().startswith('stage1/hits.ms') for p in files) and meta.get('polynomials'):
        raise ValueError('stage1 hits missing')
    path = Path('stage1/hits.ms')
    if path in files and meta.get('hits_sha256'):
        digest = hashlib.sha256()
        with (job/path).open('rb') as stream:
            for block in iter(lambda: stream.read(2**20), b''):
                digest.update(block)
        if digest.hexdigest() != meta['hits_sha256']:
            raise ValueError('hits SHA-256 mismatch')


def snapshot(job):
    # Include omitted files too. Abort removal on changes during compression.
    def fail(error):
        raise error
    state = {}
    for base, dirs, files in os.walk(job, onerror=fail):
        for name in dirs + files:
            path = Path(base)/name
            s = path.lstat()
            state[path] = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    return state


def handle(job, args):
    if not job.is_dir() or job.is_symlink():
        return
    results = job/'results'
    if not results.is_dir() or results.is_symlink():
        return
    if job.name in args.active or job in Path.cwd().parents or job == Path.cwd() or job in Path(__file__).resolve().parents:
        print('SKIP protected', job)
        return
    dest = job.with_name(job.name + '.tar.zst')
    if dest.exists() or dest.is_symlink():
        print('SKIP archive already exists', dest)
        return
    if job.is_mount() or (job/'.lock').is_symlink():
        raise ValueError('mount point or symlinked lock')
    # Hold the same nonblocking flock as src/driver/rundir.cpp until removal.
    lock = job/'.lock'
    status = job/'status.json'
    best = results/'best.poly'
    if status.is_symlink() or best.is_symlink() or not best.is_file() or not best.stat().st_size:
        print('SKIP no completed best.poly', job)
        return
    if status.exists() and json.loads(status.read_text()).get('stage') != 'complete':
        print('SKIP unfinished', job)
        return
    target = lock if args.delete or lock.exists() else job
    flags = os.O_RDWR | os.O_CREAT if args.delete else os.O_RDONLY
    fd = os.open(target, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('SKIP locked', job)
            return
        if status.exists() and json.loads(status.read_text()).get('stage') != 'complete':
            print('SKIP unfinished', job)
            return
        before = snapshot(job)
        files = select(job, before)
        print('PACK' if args.delete else 'PREVIEW', job, '->', dest, len(files), 'files', flush=True)
        if not args.delete:
            return
        check_hits(job, files)
        with tempfile.TemporaryDirectory(prefix='.packing-', dir=job.parent) as tmp:
            archive = Path(tmp)/'job.tar.zst'
            manifest = b''.join(os.fsencode(job.name+'/'+str(p))+b'\0' for p in files)
            env = dict(os.environ, ZSTD_NBTHREADS='2')
            env.pop('TAR_OPTIONS', None)
            subprocess.run(['tar','--zstd','-cf',archive,'--hard-dereference','--no-recursion',
                            '--null','-T','-'], input=manifest, cwd=job.parent, env=env, check=True)
            subprocess.run(['zstd','-qt',archive], check=True)
            env.pop('ZSTD_NBTHREADS', None)
            subprocess.run(['tar','--zstd','-df',archive], cwd=job.parent, env=env, check=True)
            with archive.open('rb') as stream:
                os.fsync(stream.fileno())
            if snapshot(job) != before or not os.path.samestat(os.fstat(fd), lock.stat()):
                raise ValueError('job changed while packing')
            os.link(archive, dest)  # Atomic publication without overwriting.
            parent = os.open(job.parent, os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
            # Free the original name atomically so a new run cannot be swept up.
            retired = Path(tmp + '.verified')
            job.rename(retired)
            if not os.path.samestat(os.fstat(fd), (retired/'.lock').stat()):
                raise ValueError(f'job replaced, preserved at {retired}')
            shutil.rmtree(retired)
            print('VERIFIED and removed', job, flush=True)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', nargs='?', type=Path, default=Path('work'))
    parser.add_argument('--active', action='append', default=[], type=lambda s: Path(s).name,
                        help='job name or job directory to protect (repeatable)')
    parser.add_argument('--delete', action='store_true', help='pack and delete verified jobs (default preview)')
    args = parser.parse_args()
    root = args.work.resolve(strict=True)
    if not root.is_dir() or root == root.parent:
        parser.error('expected a work directory')
    failed = False
    for job in sorted(root.iterdir()):
        try:
            handle(job, args)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print('ERROR', job, exc, file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())

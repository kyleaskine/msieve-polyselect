"""Keep compact, immutable test-sieve snapshots outside the source run directories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'runs/sieve_history'
BENCH = Path.home() / 'code/cuda-sieve/bench'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive(kind, files):
    hashes = {k: sha(data) for k, data in files.items()}
    index = json.dumps(hashes, sort_keys=True, indent=2).encode()+b'\n'
    folder = ARCHIVE / (kind + '-' + sha(index)[:16])
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=ARCHIVE) as tmp:
            for key, data in files.items():
                path = Path(tmp) / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            (Path(tmp) / 'sha256.json').write_bytes(index)
            Path(tmp).rename(folder)
    for key, expected in hashes.items():
        if sha((folder / key).read_bytes()) != expected:
            raise ValueError(f'archive mismatch: {folder / key}')
    print(folder)
    return folder


def ggnfs(path):
    job = path.read_bytes()
    report = path.with_suffix(path.suffix+'.summary').read_bytes()
    # test_sieve.sh hashes the CR-normalized job with the lss line excluded.
    normalized = b''.join(s+b'\n' for s in job.splitlines() if not re.match(rb'lss[ \t]*:', s))
    if not report.startswith(b'Job SHA256: '+sha(normalized).encode()+b'\n'):
        raise ValueError('summary and job do not match')
    return archive('ggnfs', {'result.job': job, 'result.job.summary': report})


def paired(run):
    files = {'results.json': (run/'results.json').read_bytes()}
    result = json.loads(files['results.json'])
    passes = sorted(run.glob('pass*/manifest.json')) or [run/'manifest.json']
    for manifest in passes:
        folder = manifest.parent
        for file in [manifest, folder/'results.json', *folder.glob('jobs/*.job'), *folder.glob('sources/*.poly')]:
            files[str(file.relative_to(run))] = file.read_bytes()
        hashes = json.loads(files[str(manifest.relative_to(run))])['sha256']
        for name in result['settings']['polys']:
            for key in (f'jobs/{name}.job', f'sources/{name}.poly'):
                data = files[str((folder/key).relative_to(run))]
                if sha(data) != hashes[key] or data != files[str((passes[0].parent/key).relative_to(run))]:
                    raise ValueError(f'inconsistent input: {folder/key}')
    return archive('paired', files)


def cuda_rows(log, rows):
    """Validate completeness. testsieve.sh can print projections after failed points."""
    header = re.search(r'band \[(\d+), (\d+)\)  (\d+) points x (\d+)-wide', log)
    if not header or re.search(r'FAILED:|UNPARSED:|\*\*\* EXACT-NORM WIDTH:|no usable points', log):
        raise ValueError('incomplete test sieve or normscan warning')
    lo, hi, count, width = map(int, header.groups())
    geoms = re.findall(r'--- logI (\d+), J (\d+) ', log)
    expected = [(f'{i},{j}', lo+int(max(0, hi-lo-width)*k/max(1, count-1)), width)
                for i, j in geoms for k in range(count)]
    actual = []
    for line in rows.splitlines():
        geom, q, w, pairs, exp, rel, secs, watts = line.split()
        if int(pairs) <= 0 or not float(secs) > 0:
            raise ValueError('empty or untimed window')
        actual.append((geom, int(q), int(w)))
    if not expected or actual != expected:
        raise ValueError('missing or unexpected windows')


def cuda(job, flags):
    if {'--keep', '--poly', '--interactive', '-i'} & set(flags):
        raise ValueError('supply one job as the first argument, noninteractively, without --keep')
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    files = {'input.job': job.read_bytes()}
    env = os.environ.copy()
    for key in ('FORCE_GPU', 'GPU_FREE_IGNORE_PIDS', 'GPU_IDLE_MAX', 'GPU_MEM_MAX'):
        env.pop(key, None)
    meta = dict(job=str(job.resolve()), options=flags, started=time.time(),
                binaries={name: sha((BENCH/name).read_bytes()) for name in
                          ('bench', 'testsieve.sh', 'normscan', 'fbgen', 'fbgen_gpu') if (BENCH/name).is_file()})
    meta['gpu'] = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'], text=True).strip()
    with tempfile.TemporaryDirectory(dir=ARCHIVE) as tmp:
        work = Path(tmp)
        (work/'input.job').write_bytes(files['input.job'])
        # --keep is private to this wrapper. Copy the compact tables out of
        # this isolated temporary directory before discarding relation dumps.
        cmd = ['sh', '-c', 'sh tests/gpu_free.sh && cd "$1" && shift && exec nice -n 19 "$@"',
               'testsieve', str(BENCH), './testsieve.sh', '--poly', str(work/'input.job'), '--keep', *flags]
        with subprocess.Popen(cmd, cwd=ROOT, env=dict(env, TMPDIR=tmp), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL) as proc:
            output = bytearray()
            for line in proc.stdout:
                output.extend(line)
                print(line.decode(errors='replace').rstrip(), flush=True)
        files['console.txt'] = bytes(output)
        meta.update(exit_code=proc.returncode, wall_seconds=time.time()-meta['started'])
        tables = list(work.glob('*/rows.txt'))
        if len(tables) == 1:
            files['rows.txt'] = tables[0].read_bytes()
        try:
            if proc.returncode:
                raise ValueError(f'test sieve exited {proc.returncode}')
            cuda_rows(files['console.txt'].decode(errors='replace'), files.get('rows.txt', b'').decode())
        except ValueError as exc:
            meta['invalid'] = str(exc)
        files['run.json'] = json.dumps(meta, indent=2).encode()
        dest = archive('invalid' if 'invalid' in meta else 'cuda', files)
        if 'invalid' in meta:
            raise SystemExit(meta['invalid'])
        return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    sub.add_parser('ggnfs').add_argument('job', nargs='?', type=Path,
                                        default=Path.home()/'code/test-sieve/result.job')
    sub.add_parser('paired').add_argument('run', type=Path)
    p = sub.add_parser('cuda')
    p.add_argument('job', type=Path)
    p.add_argument('flags', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if hasattr(args, 'flags'):
        cuda(args.job, args.flags)
    elif hasattr(args, 'run'):
        paired(args.run)
    else:
        ggnfs(args.job)

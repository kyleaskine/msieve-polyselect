#!/usr/bin/env python3
"""Record the frozen reference environment (STANDALONE_PLAN.md, M0).

  python3 -I tools/reference_env.py > fixtures/reference_env.json

Bit-exactness is defined against this environment: msieve-s at a named revision and
diff, its executables and build records, the CADO build its goldens came from, the
compilers, glibc, GMP and the CUDA driver, and the exact commands of the golden runs.
Tooling only: nothing on the build or test path runs this.
"""

import glob
import hashlib
import json
import os
import platform
import subprocess
import sys

HOME = os.path.expanduser('~')
MSIEVE_S = os.path.join(HOME, 'msieve-s')
CADO = os.path.join(HOME, 'cado-nfs')
CADO_BUILD = os.path.join(CADO, 'build', 'DESKTOP-3J4UC68')
RUNS = {
    'c188': 'stage23_gpu/runs/20261106_new_jobs/c188',
    'c194': 'stage23_gpu/runs/20261103_new_jobs/c194',
    'c180': 'stage23_gpu/runs/20261106_new_jobs/c180',
}
EXECUTABLES = [
    'msieve', 'stage1_core.ptx', 'cub/collision_engine.so', 'cub/sort_engine.so',
    'stage23_gpu/build/s23_sopt', 'stage23_gpu/build/s23_ropt',
    'stage23_gpu/build/s23_sopt_cpu', 'stage23_gpu/build/s23_ropt_cpu',
    'stage23_bench/tools/cado_murphy', 'stage23_bench/tools/cado_expe',
]
BUILD_RECORDS = [
    'stage23_gpu/build/s23_sopt.provenance.json', 'stage23_gpu/build/s23_ropt.provenance.json',
    'stage23_bench/tools/cado_murphy.build.json', 'stage23_bench/tools/cado_expe.build.json',
]
# Untracked in msieve-s but part of the record (the source of the plan's timing table).
UNTRACKED = ['stage23_bench/data/gpu_pipeline/20261106_new_jobs.json']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def run_bytes(*argv, cwd=None):
    """stdout of a command that must succeed; any failure stops the record."""
    try:
        return subprocess.run(argv, cwd=cwd, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f'reference_env: {" ".join(argv)} failed in {cwd or os.getcwd()}: {e}')


def run(*argv, cwd=None):
    return run_bytes(*argv, cwd=cwd).decode('utf-8', 'replace')


def first_line(*argv):
    lines = run(*argv).strip().splitlines()
    return lines[0] if lines else ''


def git_state(repo):
    # Hash the diff as raw bytes, so `git diff HEAD --binary | sha256sum` reproduces it.
    diff = run_bytes('git', 'diff', 'HEAD', '--binary', cwd=repo)
    return {
        'path': repo,
        'head': run('git', 'rev-parse', 'HEAD', cwd=repo).strip(),
        'head_date': run('git', 'log', '-1', '--format=%cI', cwd=repo).strip(),
        'diff_head_sha256': hashlib.sha256(diff).hexdigest(),
        'diff_head_bytes': len(diff),
        'status': run('git', 'status', '--porcelain', cwd=repo).splitlines(),
    }


def file_record(path):
    st = os.stat(path)
    return {'sha256': sha256(path), 'bytes': st.st_size,
            'mtime': int(st.st_mtime)}


def gmp_version(header):
    fields = {}
    try:
        for line in open(header):
            parts = line.split()
            if len(parts) == 3 and parts[0] == '#define' and parts[1].startswith('__GNU_MP_VERSION'):
                fields[parts[1]] = parts[2]
    except OSError:
        return None
    return '.'.join(fields.get(k, '?') for k in
                    ('__GNU_MP_VERSION', '__GNU_MP_VERSION_MINOR', '__GNU_MP_VERSION_PATCHLEVEL'))


def toolchain():
    nvidia = run('nvidia-smi', '--query-gpu=name,driver_version,compute_cap',
                 '--format=csv,noheader').strip()
    libgmp = os.path.realpath('/usr/local/lib/libgmp.so.10')
    return {
        'kernel': platform.release(),
        'distro': first_line('lsb_release', '-ds'),
        'gcc': first_line('gcc', '--version'),
        'g++': first_line('g++', '--version'),
        'nvcc': run('/usr/local/cuda/bin/nvcc', '--version').strip().splitlines()[-2:],
        'cuda_default': os.path.realpath('/usr/local/cuda'),
        'cuda_installs': sorted(glob.glob('/usr/local/cuda-*')),
        'glibc': first_line('ldd', '--version'),
        'libc_sha256': sha256('/lib/x86_64-linux-gnu/libc.so.6'),
        'libm_sha256': sha256('/lib/x86_64-linux-gnu/libm.so.6'),
        'gmp': {'version': gmp_version('/usr/local/include/gmp.h'), 'library': libgmp,
                'sha256': sha256(libgmp)},
        'gpu': nvidia,
        'python3': first_line('python3', '--version'),
    }


def flags_make(rel):
    """C_FLAGS and CXX_FLAGS of one CADO CMake target."""
    out = {}
    try:
        for line in open(os.path.join(CADO_BUILD, rel)):
            key, _, value = line.partition('=')
            if key.strip() in ('C_FLAGS', 'CXX_FLAGS'):
                out[key.strip()] = value.strip()
    except OSError:
        pass
    return out


def cado():
    state = git_state(CADO)
    state['build_dir'] = CADO_BUILD
    # gcc in an ISO C dialect (-std=c99) defaults to -ffp-contract=off, so CADO's C files
    # are unfused even with -march=native. g++ contracts in ISO C++ mode too, so its C++
    # files (-std=c++20) are fused where g++ chose (murphyE.cpp, double_poly.cpp).
    state['local_sh'] = open(os.path.join(CADO, 'local.sh')).read() \
        if os.path.exists(os.path.join(CADO, 'local.sh')) else None
    state['compile_flags'] = {
        'polyselect_common': flags_make('polyselect/CMakeFiles/polyselect_common.dir/flags.make'),
        'utils': flags_make('utils/CMakeFiles/utils.dir/flags.make'),
    }
    state['libraries'] = {p: file_record(os.path.join(CADO_BUILD, p)) for p in
                          ('polyselect/libpolyselect_common.a', 'utils/libutils.a', 'polyselect/sopt')
                          if os.path.exists(os.path.join(CADO_BUILD, p))}
    return state


def msieve_s():
    state = git_state(MSIEVE_S)
    state['untracked_recorded'] = {p: file_record(os.path.join(MSIEVE_S, p)) for p in UNTRACKED}
    state['executables'] = {p: file_record(os.path.join(MSIEVE_S, p)) for p in EXECUTABLES
                            if os.path.exists(os.path.join(MSIEVE_S, p))}
    records = {}
    for p in BUILD_RECORDS:
        full = os.path.join(MSIEVE_S, p)
        if os.path.exists(full):
            records[p] = {'sha256': sha256(full), 'content': json.load(open(full))}
    state['build_records'] = records
    return state


def runs():
    out = {}
    for name, rel in RUNS.items():
        d = os.path.join(MSIEVE_S, rel)
        entry: dict = {'path': rel}
        bins = {}
        for b in sorted(glob.glob(os.path.join(d, 'bin', '*'))):
            key = os.path.basename(b)
            bins[key] = json.load(open(b)) if b.endswith('.json') else file_record(b)
        entry['bin'] = bins
        entry['settings'] = json.load(open(os.path.join(d, 'settings.json')))
        entry['commands'] = {os.path.basename(c): json.load(open(c)).get('argv')
                             for c in sorted(glob.glob(os.path.join(d, '*_command.json')))}
        out[name] = entry
    return out


def main():
    record = {
        'format': 1,
        'recorded': run('date', '-Is').strip(),
        'scope': 'Bit-exactness is defined against this environment: WSL2, this machine, sm_120. '
                 'Any other environment needs its own gate.',
        'toolchain': toolchain(),
        'msieve_s': msieve_s(),
        'cado_nfs': cado(),
        'golden_runs': runs(),
    }
    json.dump(record, sys.stdout, indent=1, sort_keys=False)
    sys.stdout.write('\n')


if __name__ == '__main__':
    main()

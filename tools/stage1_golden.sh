#!/bin/sh
# Make a stage 1 golden by running the reference: msieve-s's GPU stage 1 with the Gerbicz
# engine, as fixtures/stage1/c157_420.json was made. A tool (needs msieve-s, its build
# outputs, the GPU and Python); nothing on the build or test path runs it. msieve-s is
# only read: the run happens in fixtures/large/stage1_<NAME>/, with N in worktodo.ini
# (-nps takes a following command-line N as its argument string) and a copy of
# stage1_core.ptx, which msieve loads from the working directory.
#
#   sh tools/stage1_golden.sh NAME N A_D [MSIEVE_ARG...]
#
# MSIEVE_ARG are extra -np1 arguments, e.g. stage1_qmin=100000000 stage1_qmax=200000000
# (msieve-s's audit controls for a fixed slice of work). Writes
# fixtures/stage1/NAME.canonical.ms.gz and NAME.json; refuses while the GPU is busy or
# CUDA linear algebra runs (tests/gpu_free.sh).
set -e
cd "$(dirname "$0")/.."
[ $# -ge 3 ] || { sed -n 2,14p "$0"; exit 2; }
name=$1 n=$2 ad=$3
shift 3
extra="$*"
ref=${MSIEVE_S:-/home/kylea/msieve-s}
dir=fixtures/large/stage1_$name
[ -e "$dir" ] && { echo "stage1_golden: $dir exists; move it aside first"; exit 1; }
sh tests/gpu_free.sh
mkdir -p "$dir"
printf '%s\n' "$n" > "$dir/worktodo.ini"
printf '%s\n' "$n" > "$dir/n.txt"
cp "$ref/stage1_core.ptx" "$dir/"
args="min_coeff=$ad max_coeff=$ad collengine=gerbicz collstats=1 colllib=$ref/cub/collision_engine.so${extra:+ $extra}"
printf 'cd %s && %s/msieve -np1 "%s" -nps   # N from worktodo.ini\n' "$(pwd)/$dir" "$ref" "$args" > "$dir/command.txt"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/gpu before: /' > "$dir/gpu_before.txt"
date -Iseconds > "$dir/start.txt"
(cd "$dir" && /usr/bin/time -v "$ref/msieve" -np1 "$args" -nps > stdout.txt 2> stderr.txt) || true
date -Iseconds > "$dir/end.txt"
[ -s "$dir/msieve.dat.ms" ] || { echo "stage1_golden: msieve wrote no msieve.dat.ms; see $dir"; exit 1; }
python3 -I tools/stage1_canonical.py "$dir/msieve.dat.ms" "fixtures/stage1/$name.canonical.ms.gz"
python3 -I - "$name" "$dir" "$ad" "$ref" "$args" <<'EOF'
import gzip, hashlib, importlib.util, json, os, subprocess, sys
name, d, ad, ref, args = sys.argv[1:]
spec = importlib.util.spec_from_file_location('stage1_canonical', 'tools/stage1_canonical.py')
canon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(canon)
text = gzip.open(f'fixtures/stage1/{name}.canonical.ms.gz', 'rb').read()
desc = canon.describe(text)
records, uniq = desc['records'], desc['unique_records']
def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()
log = open(os.path.join(d, 'msieve.log')).read().splitlines()
pick = lambda key: next((l.split('  ', 1)[-1] for l in log if key in l), None)
stderr = open(os.path.join(d, 'stderr.txt')).read().splitlines()
wall = next((l.split(': ', 1)[1] for l in stderr if 'Elapsed (wall clock)' in l), None)
head = subprocess.run(['git', '-C', ref, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
out = {
    'fixture': f'stage1/{name}.canonical.ms.gz',
    'what': f'GPU stage 1 hit set (Gerbicz engine) for a_d = {ad}, msieve-s with: {args}',
    'n': open(os.path.join(d, 'n.txt')).read().strip(),
    'canonical_form': 'as fixtures/stage1/c157_420.json (tools/stage1_canonical.py)',
    'records': records,
    'unique_records': uniq,
    'md5_canonical': hashlib.md5(text).hexdigest(),
    'sha256_canonical': hashlib.sha256(text).hexdigest(),
    'generated': open(os.path.join(d, 'start.txt')).read().strip(),
    'command': open(os.path.join(d, 'command.txt')).read().strip(),
    'reference': {
        'msieve_s_head': head,
        'msieve_sha256': sha(os.path.join(ref, 'msieve')),
        'stage1_core_ptx_sha256': sha(os.path.join(ref, 'stage1_core.ptx')),
        'collision_engine_so_sha256': sha(os.path.join(ref, 'cub/collision_engine.so')),
    },
    'run': {
        'wall': wall,
        'gpu': open(os.path.join(d, 'gpu_before.txt')).read().strip(),
        'collision_stats': pick('collision stats:'),
        'found_array': pick('found_array stats:'),
    },
    'raw_run_dir': d,
    'use': 'M5 gate (tests/gate_stage1.sh): the port\'s canonical hit set for this slice must equal this file',
}
json.dump(out, open(f'fixtures/stage1/{name}.json', 'w'), indent=2)
open(f'fixtures/stage1/{name}.json', 'a').write('\n')
print(json.dumps(out['run'], indent=2))
EOF

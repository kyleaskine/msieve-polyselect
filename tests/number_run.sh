#!/bin/sh
# Positional N from preview through a killed first run, resume, and export.
# Use a private defaults file so the production tiers can be tuned independently.
set -eu
cd "$(dirname "$0")/.."
bin=$(realpath "${BIN:-build/polyselect}")
work_root=${WORK:-$(dirname "$bin")/number_run}
mkdir -p "$work_root"
work=$(mktemp -d "$(realpath "$work_root")/trial.XXXXXX")
trap 'if [ "$?" -eq 0 ]; then rm -rf "$work"; else echo "number_run: logs in $work" >&2; fi' 0
cd "$work"
n=16440616842746901242867675833505614423682491708885387545220837373012272209339827706733883150529230550296043682723939304928241
n150=$(printf '1%0148d7' 0)
n151=1$n150
cat > defaults.json <<'EOF'
{
  "search": [
    {"through_digits":220, "coeff_mult":60, "num_polys":16, "stage1_qmax":5000,
     "extract":6, "seeds":2, "maxcells":1e7, "depth_seeds":2, "depth_maxcells":3e7, "murphy_seeds":1}
  ],
  "sieve": [
    {"through_digits":150, "lpbr":27, "lpba":27, "logI":13, "J":4096, "qmin":1000000, "qmax":2000000, "points":3},
    {"through_digits":220, "lpbr":28, "lpba":29, "logI":14, "J":8192, "qmin":2000000, "qmax":6000000, "points":7}
  ]
}
EOF
preview() {
    "$bin" "$@" --cpu --show-settings --defaults defaults.json > preview
}
refused() {
    expected=$1 message=$2
    shift 2
    if "$bin" "$@" --cpu > refused.out 2> refused.log; then
        echo "number_run: unexpectedly accepted $*" >&2
        return 1
    else
        test "$?" -eq "$expected"
    fi
    grep -Fq -- "$message" refused.log
    test ! -s refused.out
}
preview "$n150"
grep -q -- '--params job:27,27,13,1000000  --lattice 13,4096' preview
preview "$n151"
grep -q -- '--params job:28,29,14,2000000  --lattice 14,8192' preview
preview "$n150" --lattice 15,8192 --qband 4000000,9000000,5 --qmax 777
grep -q -- '--params job:27,27,14.5,4000000  --lattice 15,8192  --qband 4000000,9000000,5' preview
grep -q 'q 1..777 .*hit target 16' preview
for opt in --lattice --qband; do
    preview "$n" --params job:27,27,13,1000000 "$opt" ""
    grep -qx 'Sieve scoring: --params job:27,27,13,1000000' preview
    refused 2 'requires explicit --params' "$n" --defaults defaults.json "$opt" ""
done
refused 2 'must be supplied together' "$n" --defaults defaults.json --params job:27,27,13,1000000 \
    --lattice "" --qband 1000000,2000000,3
if "$bin" "$n" --cpu --defaults defaults.json --show-settings > /dev/full 2> full.log; then exit 1; else test "$?" -eq 2; fi
grep -q 'settings preview to stdout failed' full.log
test ! -e runs
invalid_settings() {
    refused 1 'needs an explicit --qmax' "$n" "$@" --defaults defaults.json --no-q-bound
    refused 1 '--coeff-mult must be' "$n" "$@" --defaults defaults.json --coeff-mult 0
    refused 1 'misses every unit' "$n" "$@" --defaults defaults.json --max-coeff 120 \
        --qmin 400000000 --qmax 400005000
    refused 1 'no leading coefficient' "$n" "$@" --defaults defaults.json --min-coeff 61 --max-coeff 62
    refused 2 "invalid --lattice 'oops'" "$n" "$@" --defaults defaults.json --lattice oops
    refused 2 "invalid --qband 'oops'" "$n" "$@" --defaults defaults.json --qband oops
    refused 2 'polyselect: --workers must be' "$n" "$@" --defaults defaults.json --workers 0
    refused 1 'defaults.json (search tier through C220): --max-coeff 59 is below the first coefficient (coeff_mult = 60)' \
        "$n" "$@" --defaults defaults.json --max-coeff 59
    refused 1 'polyselect: maximum coefficient 59 is below the effective minimum 60' \
        "$n" "$@" --defaults defaults.json --coeff-mult 60 --max-coeff 59
    refused 1 'defaults.json (search tier through C220): --qmin 5001 exceeds stage1_qmax 5000' \
        "$n" "$@" --defaults defaults.json --qmin 5001
    refused 1 'polyselect: --qmin 5001 is above --qmax 5000' "$n" "$@" --defaults defaults.json --qmin 5001 --qmax 5000
    refused 2 'polyselect: --depth-maxcells must exceed --maxcells' "$n" "$@" --defaults defaults.json --maxcells 3e7
}
invalid_settings --show-settings
invalid_settings
sed 's/"stage1_qmax":5000/"stage1_qmax":4294967295/' defaults.json > msieve-cap.json
refused 1 'stage1_qmax 4294967295 (2^32 - 1); supply --qmax' "$n" --defaults msieve-cap.json --qmin 4294967296
sed 's/"extract":6/"rerank":4, "keep":6, "score_top":3, "extract":6/' defaults.json > bad-rank.json
refused 1 'bad-rank.json (search tier through C220): --rerank must be at least --keep' "$n" --defaults bad-rank.json
"$bin" "$n" --cpu --show-settings --defaults bad-rank.json --rerank 6 > preview
sed 's/"extract":6/"murphy_rerank":2, "extract":6/' defaults.json > bad-murphy.json
refused 1 'bad-murphy.json (search tier through C220): --murphy-rerank must be at least 3, or 0 to follow --rerank' \
    "$n" --defaults bad-murphy.json
refused 2 'polyselect: --murphy-rerank must be at least 3, or 0 to follow --rerank' \
    "$n" --defaults defaults.json --murphy-rerank 2
refused 2 'polyselect: --murphy-rerank must be at least --keep' "$n" --defaults defaults.json --murphy-rerank 199
refused 2 'polyselect: --murphy-rerank must be at most --rerank' "$n" --defaults defaults.json --murphy-rerank 4097
refused 2 'polyselect: --rerank must be at most 16777216' "$n" --defaults defaults.json --rerank 16777217
refused 2 'polyselect: --murphy-rerank must be at most 16777216' "$n" --defaults defaults.json --murphy-rerank 16777217
sed 's/"extract":6/"murphy_rerank":4097, "extract":6/' defaults.json > bad-murphy-hi.json
refused 1 'bad-murphy-hi.json (search tier through C220): --murphy-rerank must be at most --rerank' \
    "$n" --defaults bad-murphy-hi.json
"$bin" "$n" --cpu --show-settings --defaults bad-murphy-hi.json --rerank 4097 > preview
sed 's/"extract":6/"murphy_rerank":256, "extract":6/' defaults.json > murphy-cells.json
"$bin" "$n" --cpu --show-settings --defaults murphy-cells.json > preview
grep -q 'Murphy families of 256 cells' preview
preview "$n"
grep -q 'depth families, 1 Murphy families$' preview
# --depth-gap: validation, defaults tier, preview formatting, and resume checks.
refused 2 'polyselect: --depth-gap must be finite and in [0,1)' "$n" --defaults defaults.json --depth-gap -0.1
refused 2 'polyselect: --depth-gap must be finite and in [0,1)' "$n" --defaults defaults.json --depth-gap 1
refused 2 'polyselect: --depth-gap must be finite and in [0,1)' "$n" --defaults defaults.json --depth-gap nan
refused 2 'polyselect: --depth-gap requires --depth-seeds > 0' "$n" --defaults defaults.json --depth-seeds 0 --depth-gap 0.11
sed 's/"depth_seeds":2/"depth_seeds":2,"depth_gap":1.0/' defaults.json > bad-dgap.json
refused 1 'bad-dgap.json (search tier through C220): --depth-gap must be finite and in [0,1)' "$n" --defaults bad-dgap.json
sed 's/"depth_seeds":2/"depth_seeds":0,"depth_gap":0.11/' defaults.json > bad-dgap-zero.json
refused 1 'bad-dgap-zero.json (search tier through C220): --depth-gap requires --depth-seeds > 0' "$n" --defaults bad-dgap-zero.json
sed 's/"depth_seeds":2/"depth_seeds":2,"depth_gap":0.11/' defaults.json > dgap-defaults.json
"$bin" "$n" --cpu --show-settings --defaults dgap-defaults.json > preview
grep -q 'up to 2 depth families (gap 11%), 1 Murphy families$' preview
"$bin" "$n" --cpu --show-settings --defaults dgap-defaults.json --depth-seeds 0 > preview
grep -q '0 depth families, 1 Murphy families$' preview
# Validate every tier in the real production polyselect-defaults.json via --show-settings,
# and verify C157 keeps coeff_mult 420.
for d in 135 157 160 170 180 195 205 215; do
    nd=$(printf '1%0*d7' "$((d - 2))" 0)
    "$bin" "$nd" --cpu --show-settings > preview
    grep -q "C$d  run directory" preview
    if [ "$d" -eq 157 ]; then
        grep -q 'multiplier 420,' preview
    fi
done
test ! -e runs
sed 's/"depth_maxcells":3e7/"depth_maxcells":1e7/' defaults.json > bad-depth.json
refused 1 'bad-depth.json (search tier through C220): --depth-maxcells must exceed --maxcells' "$n" --defaults bad-depth.json
refused 1 'polyselect: missing.json: ' "$n" --defaults missing.json
test "$(grep -oF missing.json refused.log | wc -l)" -eq 1
printf '{' > malformed.json
refused 1 'polyselect: malformed.json: ' "$n" --defaults malformed.json
test ! -e runs
mkdir empty
refused 1 'needs an explicit --qmax' "$n" --run-dir empty --no-q-bound
test ! -e empty/.lock
preview "$n" --no-q-bound --qmax 5000
grep -q 'q 1..5000 (absolute)' preview
# --p-scale / --p-max-mult: omitted at default 64/2.4, shown when non-default, supported
# in search tiers of defaults.json, overridable on CLI, and mismatch-checked on resume.
preview "$n"
if grep -q 'p mult' preview; then
    echo "number_run: default preview should omit progression range" >&2
    exit 1
fi
preview "$n" --p-max-mult 48 --p-scale 6
grep -q 'p mult 48 scale 6.0' preview
sed 's/"num_polys":16/"num_polys":16,"p_max_mult":48,"p_scale":6.0/' defaults.json > prog-defaults.json
"$bin" "$n" --cpu --show-settings --defaults prog-defaults.json > preview
grep -q 'p mult 48 scale 6.0' preview
"$bin" "$n" --cpu --show-settings --defaults prog-defaults.json --p-max-mult 64 --p-scale 2.4 > preview
if grep -q 'p mult' preview; then
    echo "number_run: overriding tier progression back to 64/2.4 should omit progression" >&2
    exit 1
fi
sed 's/"num_polys":16/"num_polys":16,"p_scale":1.0/' defaults.json > bad-pscale.json
refused 1 'p_scale must be finite and in (1, 1000]' "$n" --defaults bad-pscale.json
sed 's/"num_polys":16/"num_polys":16,"p_max_mult":0/' defaults.json > bad-pmult.json
refused 1 'p_max_mult must be from 1 to 1024' "$n" --defaults bad-pmult.json
test ! -e runs
if POLYSELECT_CRASH_AT=pipeline_settings:after-checkpoint "$bin" "$n" --run-dir prog-saved --cpu \
    --p-max-mult 48 --p-scale 6 --max-coeff 120 --defaults defaults.json > first.out 2> first.log; then
    exit 1
else
    test "$?" -eq 137
fi
preview "$n" --run-dir prog-saved
grep -q 'p mult 48 scale 6.0' preview
preview "$n" --run-dir prog-saved --p-max-mult 48 --p-scale 6
refused 1 'stage 1 settings differ from this run' "$n" --run-dir prog-saved --p-scale 4 --show-settings
refused 1 'stage 1 settings differ from this run' "$n" --run-dir prog-saved --p-max-mult 64 --show-settings
# --q-slices / aprog: parsed from a search tier, shown in the preview, validated, and --
# the point of the test -- NOT inherited by a run that already exists, so adding slices to
# a tier cannot break a job started before it (search_defaults runs only when the run has
# no stage1/settings.json; STANDALONE_PLAN.md, "Sub-coefficient work units").
sed 's/"num_polys":16/"num_polys":16,"aprog":1,"q_slices":4/' defaults.json > slice-defaults.json
"$bin" "$n" --cpu --show-settings --defaults slice-defaults.json > preview
grep -q '4 slices a coefficient' preview
grep -q 'aprog 1' preview
"$bin" "$n" --cpu --show-settings --defaults defaults.json > preview
grep -q 'whole coefficients' preview
# --q-slices on the command line overrides the tier, both ways
"$bin" "$n" --cpu --show-settings --defaults slice-defaults.json --q-slices 1 > preview
grep -q 'whole coefficients' preview
"$bin" "$n" --cpu --show-settings --defaults defaults.json --q-slices 8 --aprog 1 > preview
grep -q '8 slices a coefficient' preview
# a tier that slices without pinning aprog is refused by stage 1's guard, and out-of-range
# counts by the tier reader
sed 's/"num_polys":16/"num_polys":16,"q_slices":4/' defaults.json > slice-noaprog.json
refused 1 'needs an explicit --aprog' "$n" --defaults slice-noaprog.json
sed 's/"num_polys":16/"num_polys":16,"aprog":1,"q_slices":0/' defaults.json > bad-slices.json
refused 1 'q_slices must be from 1 to 1024' "$n" --defaults bad-slices.json
sed 's/"num_polys":16/"num_polys":16,"aprog":1,"q_slices":2000/' defaults.json > big-slices.json
refused 1 'q_slices must be from 1 to 1024' "$n" --defaults big-slices.json
sed 's/"num_polys":16/"num_polys":16,"aprog":9/' defaults.json > bad-aprog.json
refused 1 'aprog must be from 1 to 5' "$n" --defaults bad-aprog.json
test ! -e runs
# a run started before the tier sliced resumes with its own settings, unsliced
if POLYSELECT_CRASH_AT=pipeline_settings:after-checkpoint "$bin" "$n" --run-dir preslice --cpu \
    --max-coeff 120 --defaults defaults.json > first.out 2> first.log; then
    exit 1
else
    test "$?" -eq 137
fi
if grep -q 'q_slices' preslice/selection.json; then
    echo "number_run: a run from an unsliced tier recorded q_slices" >&2
    exit 1
fi
"$bin" "$n" --cpu --show-settings --run-dir preslice --defaults slice-defaults.json > preview
grep -q 'whole coefficients' preview
if grep -q 'slices a coefficient' preview; then
    echo "number_run: an existing run inherited the tier's new q_slices" >&2
    exit 1
fi
# and a run started with slices keeps them on resume without the flag
if POLYSELECT_CRASH_AT=pipeline_settings:after-checkpoint "$bin" "$n" --run-dir sliced --cpu \
    --max-coeff 120 --defaults slice-defaults.json > first.out 2> first.log; then
    exit 1
else
    test "$?" -eq 137
fi
grep -q '"q_slices": 4' sliced/selection.json
"$bin" "$n" --cpu --show-settings --run-dir sliced > preview
grep -q '4 slices a coefficient' preview
refused 1 'stage 1 settings differ from this run' "$n" --run-dir sliced --q-slices 8 --show-settings
if POLYSELECT_CRASH_AT=pipeline_settings:after-checkpoint "$bin" "$n" --run-dir absolute --cpu \
    --no-q-bound --qmax 5000 --max-coeff 120 --defaults defaults.json > first.out 2> first.log; then
    exit 1
else
    test "$?" -eq 137
fi
preview "$n" --run-dir absolute
grep -q 'q 1..5000 (absolute)' preview
refused 1 'needs an explicit --qmax' "$n" --run-dir absolute --no-q-bound --show-settings
refused 1 'give --no-q-bound with --qmax' "$n" --run-dir absolute --qmax 5000 --show-settings
refused 1 'give --no-q-bound with --qmax' "$n" --run-dir absolute --qmax 5000
preview "$n" --run-dir absolute --no-q-bound --qmax 5000
grep -q 'q 1..5000 (absolute)' preview
mkdir old-absolute
sed 's/"qmax_absolute": 5000/"qmax": 5000, "bound": "none"/' absolute/selection.json > old-absolute/selection.json
preview "$n" --run-dir old-absolute
grep -q 'q 1..5000 (absolute)' preview
refused 1 'give --no-q-bound with --qmax' "$n" --run-dir old-absolute --qmax 5000

cpu_run() {
    "$bin" "$@" --cpu --workers "${WORKERS:-2}" --sopt-threads 4 --score-threads 4
}
small_run() {
    cpu_run "$@" --max-coeff 400 --aprog 1 --resopt-effort 5 --budget 0.5 --maxlines 100 \
        --maxcells 1e7 --rerank 8 --keep 4 --score-top 3 --finalists 3
}
small_run "$n" --run-dir murphy-only --defaults defaults.json --params job:27,27,13,1000000 --lattice "" \
    > murphy.poly 2> murphy.log
cmp murphy.poly murphy-only/results/best.poly
grep -q '"qband": ""' murphy-only/settings.json
# A run that leaves --murphy-rerank alone keeps the settings it had before it existed.
# Not `! grep -q ...`: a negated pipeline is exempt from set -e, so that form passes
# whether the key is there or not.
if grep -q murphy_rerank murphy-only/settings.json; then
    echo "number_run: settings.json gained murphy_rerank without --murphy-rerank" >&2
    exit 1
fi
if grep -q depth_gap murphy-only/settings.json; then
    echo "number_run: settings.json gained depth_gap without --depth-gap" >&2
    exit 1
fi
# With it, the Murphy phase refines its own cells and the other phases keep --rerank.
small_run "$n" --run-dir murphy-cells --defaults defaults.json --murphy-rerank 6 > cells.poly 2> cells.log
test -s cells.poly
grep -q '"murphy_rerank": 6' murphy-cells/settings.json
grep -A1 '"-rerank"' murphy-cells/checkpoints/murphy/*.json | grep -q '"6"'
grep -A1 '"-rerank"' murphy-cells/checkpoints/breadth/*.json | grep -q '"8"'
grep -A1 '"-rerank"' murphy-cells/checkpoints/depth/*.json | grep -q '"8"'
refused 1 'settings differ from this run' "$n" --run-dir murphy-cells --defaults defaults.json --murphy-rerank 7
# --depth-gap: tiny gap (1e-9) prunes strictly weaker candidates, records depth_gap in
# settings.json and depth_gate in summary.json, refuses mismatch on resume (including
# --depth-seeds 0 with exit 1), and produces byte-identical output for --workers 1 and 2.
small_run "$n" --run-dir dgap-w2 --defaults defaults.json --seeds 3 --depth-seeds 3 --depth-gap 1e-9 \
    > dgap-w2.poly 2> dgap-w2.log
test -s dgap-w2.poly
grep -q '"depth_gap": 1e-09' dgap-w2/settings.json
grep -q '"depth_gate":' dgap-w2/results/summary.json
grep -q '"skipped": 2' dgap-w2/results/summary.json
grep -q 'depth: ran 1 of 3 candidates (2 skipped, cutoff ' dgap-w2.log
set -- dgap-w2/checkpoints/depth/*.json
test "$#" -eq 1
test -f "$1"
if grep -q '"depth_gate":' murphy-only/results/summary.json; then
    echo "number_run: ungated run summary.json unexpectedly gained depth_gate" >&2
    exit 1
fi
refused 1 'settings differ from this run' "$n" --run-dir dgap-w2 --defaults defaults.json --depth-gap 0.1
refused 1 'settings differ from this run' "$n" --run-dir dgap-w2 --defaults defaults.json --depth-seeds 0
# Resume completed dgap run cleanly (reuses depth checkpoint and score_depth).
small_run "$n" --run-dir dgap-w2 --defaults defaults.json --seeds 3 --depth-seeds 3 --depth-gap 1e-9 \
    > dgap-w2-resume.poly 2> dgap-w2-resume.log
cmp dgap-w2.poly dgap-w2-resume.poly
# Wide gap (0.99) runs multi-wave depth (wave 0 = 2 seeds, wave 1 = 1 seed) identically
# across --workers 1 and --workers 2, reporting unified 1/3..3/3 phase counters and logging
# the gate decision even when 0 candidates are skipped.
small_run "$n" --run-dir dgap-wave-w2 --defaults defaults.json --seeds 3 --depth-seeds 3 --depth-gap 0.99 \
    > dgap-wave-w2.poly 2> dgap-wave-w2.log
set -- dgap-wave-w2/checkpoints/depth/*.json
test "$#" -eq 3
grep -q 'done (3/3,' dgap-wave-w2.log
grep -q 'Stage 3 depth: 3/3 families,' dgap-wave-w2.log
grep -q 'depth: ran 3 of 3 candidates (0 skipped, cutoff ' dgap-wave-w2.log
grep -q '"skipped": 0' dgap-wave-w2/results/summary.json
WORKERS=1 small_run "$n" --run-dir dgap-wave-w1 --defaults defaults.json \
    --seeds 3 --depth-seeds 3 --depth-gap 0.99 > dgap-wave-w1.poly 2> dgap-wave-w1.log
cmp dgap-wave-w2.poly dgap-wave-w1.poly
cmp dgap-wave-w2/scores/depth.json dgap-wave-w1/scores/depth.json
# Kill after the pipeline settings commit, before stage1/settings.json exists.
if POLYSELECT_CRASH_AT=pipeline_settings:after-checkpoint small_run "000$n" --defaults defaults.json \
    > first.out 2> first.log; then
    exit 1
else
    test "$?" -eq 137
fi
test ! -s first.out
set -- runs/c125-*
test "$#" -eq 1
dir=$1
test -s "$dir/selection.json"
test ! -e "$dir/stage1/settings.json"
cp -r "$dir" resume-by-directory
mkdir preview-other-build
cp "$dir/selection.json" preview-other-build
sed 's/"build": "[^"]*"/"build": "prior-build"/' "$dir/config.json" > preview-other-build/config.json
cp preview-other-build/config.json config.before
refused 1 'run was made by polyselect source' "$n" --run-dir preview-other-build --show-settings
preview "$n" --run-dir preview-other-build --allow-other-build
cmp config.before preview-other-build/config.json
test ! -e preview-other-build/.lock

mv defaults.json original.json
sed 's/"through_digits":150/"through_digits":149/;s/"num_polys":16/"num_polys":17/' original.json > defaults.json
preview "$n150"
grep -q -- '--lattice 14,8192' preview
grep -q 'hit target 17' preview
preview "$n"
grep -q 'Saved settings' preview
grep -q 'hit target 16' preview
mv defaults.json edited.json
cpu_run "$n" --defaults defaults.json > winner.poly 2> resume.log
test -s winner.poly
cmp winner.poly "$dir/results/best.poly"
grep -q 'Stage 2 effort 0:' resume.log
grep -q 'Stage 3 breadth:' resume.log

# The same CADO reader handles pipeline pool blocks. The algebraic side has content 6.
printf '%s\n' 'n: 2' 'Y0: 1' 'Y1: 1' 'c0: 6' 'c1: 0' 'c2: 6' 'skew: 1' > content.poly
"$bin" score -t 1 -K 16 -Keval 16 -useskew content.poly > content.score 2> content.log
grep -q 'gcd of coeffs = 6' content.log
# Give real background process groups a controlling terminal in both job-control modes.
cat > background.sh <<'EOF'
set -e
stty tostop
"$selector" "$number" --cpu > background.poly &
pid=$!
wait "$pid" || { rc=$?; kill -KILL "$pid" 2>/dev/null; exit "$rc"; }
"$selector" score -t 1 -K 16 -Keval 16 -useskew content.poly > background.score &
pid=$!
wait "$pid" || { rc=$?; kill -KILL "$pid" 2>/dev/null; exit "$rc"; }
stty -tostop
"$selector" "$number" --cpu --no-q-bound > invalid.poly &
wait "$!" && exit 1
test "$?" -eq 1
"$selector" "$number" --cpu --bad > invalid.poly &
wait "$!" && exit 1
test "$?" -eq 2
EOF
selector="$bin" number="$n" timeout 60 script -qec 'bash -m background.sh' /dev/null > terminal.log
cmp winner.poly background.poly
cmp content.score background.score
grep -q 'needs an explicit --qmax' terminal.log
grep -q "polyselect: bad argument '--bad'" terminal.log
grep -q 'usage: polyselect N' terminal.log
cpu_run run --run-dir resume-by-directory > directory.out 2> directory.log
cmp winner.poly resume-by-directory/results/best.poly

# The long form with the same resolved settings must search and rank the same polynomials.
small_run run --run-dir explicit --n "$n" --min-coeff 60 --coeff-mult 60 \
    --qmax 5000 --num-polys 16 --extract 6 --seeds 2 --depth-seeds 2 --depth-maxcells 3e7 --murphy-seeds 1 \
    --params job:27,27,13,1000000 --lattice 13,4096 --qband 1000000,2000000,3 > explicit.out 2> explicit.log
for file in settings.json stage1/settings.json stage1/hits.ms results/best.poly results/finalists.poly; do
    cmp "$dir/$file" "explicit/$file"
done
mkdir -p damaged/stage1 legacy
cp explicit/config.json explicit/settings.json damaged/
printf '{' > damaged/stage1/settings.json
refused 2 'JSON' run --run-dir damaged
grep -q '"stage": "failed"' damaged/status.json
grep -q '"error": "JSON' damaged/status.json
for file in config.json settings.json; do
    sed 's/canonical-v1/legacy-v1/' "explicit/$file" > "legacy/$file"
done
refused 1 'ordering policy legacy-v1' "$n" --run-dir legacy --show-settings
test ! -e legacy/status.json
refused 1 'ordering policy legacy-v1' "$n" --run-dir legacy
test ! -e legacy/selection.json
refused 2 'polyselect run: --workers must be' run --run-dir explicit --workers 0
refused 2 '--workers must be' "$n" --run-dir explicit --workers 0
cpu_run "$n" --run-dir explicit --defaults defaults.json > adopted.poly 2> adopted.log
cmp winner.poly adopted.poly
test -s explicit/selection.json
refused 2 '--workers must be' run --run-dir explicit --workers 0
refused 1 'needs an explicit --qmax' "$n" --no-q-bound

cp "$dir/status.json" status.before
if flock "$dir/.lock" "$bin" "$n" --cpu > refused.out 2> refused.log; then exit 1; else test "$?" -eq 1; fi
grep -q 'another polyselect is using' refused.log
cmp status.before "$dir/status.json"
refused 1 'settings differ' "$n" --qmax 5001 --show-settings
cmp status.before "$dir/status.json"
refused 1 'settings differ' "$n" --qmax 5001
grep -q '"stage": "failed"' "$dir/status.json"
refused 1 'settings differ' "$n" --seeds 3
refused 1 'different N' "$n150" --run-dir "$dir"
if cpu_run "$n" > /dev/full 2> full.log; then exit 1; else test "$?" -eq 2; fi
grep -q 'stdout failed' full.log
grep -q '"complete"' "$dir/status.json"

# f=x^2+1, g=x+1 share a root modulo 2. The tracker's size integral exceeds its
# acceptance limit. Exercise the same best.poly analysis used in the export step.
mkdir -p diagnostic/results
cat > diagnostic/results/summary.json <<'EOF'
{"settings":{"params":"job:27,27,13,1000000"},"winner":{"murphy":0,"poly":{"n":2,"Y0":1,"Y1":1,"c0":1,"c1":0,"c2":1}}}
EOF
cat > diagnostic/results/best.poly <<'EOF'
n: 2
Y0: 1
Y1: 1
c0: 1
c1: 0
c2: 1
EOF
"$bin" annotate --run-dir diagnostic > comment.out 2> analysis.log
grep -q '^integrator failed' analysis.log
grep '^#' diagnostic/results/best.poly > expected-comment
cmp expected-comment comment.out
echo 'number_run: settings, recovery, output streams and background execution passed'

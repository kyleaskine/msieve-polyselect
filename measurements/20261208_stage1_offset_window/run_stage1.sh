#!/bin/sh
# Run from the repository root with a fresh destination.
set -eu

baseline=${1:?specify the corrected baseline executable}
candidate=${2:?specify the experimental executable}
out=${3:?specify a fresh run directory}
measurement=$(dirname "$0")
case ${4:-as2484} in
    as2484)
        n=$(cat "$measurement/n.txt")
        norm=9.243606057930772e+27
        coefficient=27720
        ;;
    as1134)
        n=$(cat "$measurement/as1134-n.txt")
        norm=1.833129007423602e+29
        coefficient=138600
        ;;
    *) echo "expected as2484 or as1134" >&2; exit 2 ;;
esac
mkdir "$out"
printf 'pair\talpha\twall_seconds\thits_sha256\n' > "$out/timings.tsv"

gpu_wait() {
    tries=0
    until sh tests/gpu_free.sh; do
        tries=$((tries + 1))
        [ "$tries" -lt 24 ] || return 1
        sleep 5
    done
}

trial() {
    pair=$1
    alpha=$2
    bin=$3
    shift 3
    trial_dir="$out/$pair-$alpha"
    gpu_wait
    /usr/bin/time -f '%e' -o "$trial_dir.wall" "$bin" stage1 --n "$n" \
            --stage1-norm "$norm" --min-coeff "$coefficient" --max-coeff "$coefficient" \
            --qmin 100000000 --qmax 110000000 --aprog 1 --lanes 2 \
            --run-dir "$trial_dir" "$@" > "$trial_dir.stdout" 2>&1
    digest=$(sha256sum "$trial_dir/stage1/hits.ms")
    printf '%s\t%s\t%s\t%s\n' "$pair" "$alpha" "$(cat "$trial_dir.wall")" "${digest%% *}" |
        tee -a "$out/timings.tsv"
}

trial baseline 0.50 "$baseline"
trial warmup 0.50 "$candidate" --offset-alpha 0.50
cmp "$out/baseline-0.50/stage1/hits.ms" "$out/warmup-0.50/stage1/hits.ms"
trial warmup 0.25 "$candidate" --offset-alpha 0.25

for pair in 1 2 3 4 5; do
    if [ $((pair % 2)) -eq 1 ]; then
        set -- 0.50 0.25
    else
        set -- 0.25 0.50
    fi
    for alpha in "$@"; do
        trial "$pair" "$alpha" "$candidate" --offset-alpha "$alpha"
        cmp "$out/warmup-$alpha/stage1/hits.ms" "$out/$pair-$alpha/stage1/hits.ms"
    done
done

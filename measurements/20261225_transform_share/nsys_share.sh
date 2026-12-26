#!/bin/sh
# Where stage 1's GPU time sits now that the cooperative filter is the default selection
# pass, so that transform item 4 can be judged against a current baseline rather than the
# 2026-12-19 one, which was measured when scatter_roots_kernel was still ~33% of the C217
# window. The transform kernels are unchanged since then (register-for-register), so what
# this re-measures is the denominator, not them.
#
# One lane by default: with two, kernels from the two streams overlap and the sum of
# kernel durations stops being the GPU's busy time. LANES=2 traces that case on purpose.
# nsys/CUPTI device time is host-immune, which engine_ms and wall are not.
set -e
cd "$(dirname "$0")/../.."
bin=${BIN:-build/polyselect}
dir=${DIR:-build/nsys_share}
lanes=${LANES:-1}
windows=${*:-"c172 c217"}
mkdir -p "$dir"

n_c172=$(sed -n 's/^n_c172=//p' tools/bench_box.sh)
n_c217=$(sed -n 's/^n_c217=//p' tools/bench_box.sh)

for w in $windows; do
    case $w in
        # a_d, qmin, qmax: bench_box.sh's own windows, so the shares line up with its
        # reference seconds and with the 12-22 A/B
        c172) n=$n_c172 ad=2520   qmin=150000000  qmax=172000000  ;;
        c217) n=$n_c217 ad=360360 qmin=4292000000 qmax=4297000000 ;;
        *) echo "nsys_share: unknown window '$w'"; exit 1 ;;
    esac
    tag=$w-l$lanes
    t=0
    until sh tests/gpu_free.sh > /dev/null 2>&1; do
        t=$((t + 1)); [ "$t" -lt 60 ] || { echo "nsys_share: GPU busy; stopping"; exit 1; }; sleep 5
    done
    rm -rf "$dir/$tag.nsys-rep" "$dir/$tag.sqlite" "$dir/${tag}_rd"
    echo "$w: a_d $ad, q $qmin-$qmax, $lanes lane(s)"
    nsys profile -t cuda --force-overwrite true -o "$dir/$tag" \
        "$bin" stage1 --run-dir "$dir/${tag}_rd" --dev 0 --lanes "$lanes" --n "$n" \
        --min-coeff "$ad" --max-coeff "$ad" --qmin "$qmin" --qmax "$qmax" \
        > "$dir/$tag.log" 2>&1
    # the engine that actually ran, and the hit set, so a trace taken on the packed path
    # or on a different search is not mistaken for this one
    sed -n 's/^GPU: /  /p' "$dir/${tag}_rd/logs/stage1.log"
    echo "  polys $(grep -c '^n: ' "$dir/${tag}_rd/stage1/hits.ms"), load $(cut -d' ' -f1 /proc/loadavg)"
done
echo
python3 measurements/20261225_transform_share/share.py "$dir"/*.nsys-rep

#!/bin/sh
# K-wide ILP batching in k_filter_select, device time first.
#
# Device time, not wall, as the primary read: the box runs the user's ecm clients and the
# question here is whether the kernel itself got faster. nsys/CUPTI start/end is the
# kernel's own time on the GPU, so host contention cannot leak in. Wall follows only if
# the kernel wins, because wall is what finally matters but costs far more to measure.
#
# Arms are two whole builds, BUILD=build/ilp{1,2} with -DPS_BLOOM_ILP={1,2}. K = 1 compiles
# to the scalar loops' exact SASS (1696 lines, identical instruction mix), so the control
# isolates the batching rather than the refactor.
set -e
cd "$(dirname "$0")/../.."
dir=${DIR:-build/ilp_ab}
rounds=${ROUNDS:-3}
# arms as mark:select batch widths; build/ilp_m<m>s<s> must exist for each
arms_spec=${ARMS:-"m1s1 m2s1"}   # literal tags; build/ilp_<tag> must exist
windows=${*:-"c172 c217"}
mkdir -p "$dir"

n_c172=$(sed -n 's/^n_c172=//p' tools/bench_box.sh)
n_c217=$(sed -n 's/^n_c217=//p' tools/bench_box.sh)

r=1
while [ "$r" -le "$rounds" ]; do
    for w in $windows; do
        case $w in
            c172) n=$n_c172 ad=2520   qmin=150000000  qmax=172000000  ;;
            c217) n=$n_c217 ad=360360 qmin=4292000000 qmax=4297000000 ;;
            *) echo "ilp_ab: unknown window '$w'"; exit 1 ;;
        esac
        # counterbalanced: the arm that goes first alternates, so a machine warming up or
        # cooling over a round cannot be charged to one arm
        # counterbalance by rotating the order each round, so no arm is always first
        arms=$arms_spec
        i=1
        while [ "$i" -lt "$r" ]; do
            first=${arms%% *}; rest=${arms#* }
            [ "$rest" = "$arms" ] && break
            arms="$rest $first"
            i=$((i + 1))
        done
        for k in $arms; do
            tag=$w-$k-r$r
            t=0
            until sh tests/gpu_free.sh > /dev/null 2>&1; do
                t=$((t + 1)); [ "$t" -lt 60 ] || { echo "ilp_ab: GPU busy; stopping"; exit 1; }; sleep 5
            done
            rm -rf "$dir/$tag.nsys-rep" "$dir/$tag.sqlite" "$dir/${tag}_rd"
            nsys profile -t cuda --force-overwrite true -o "$dir/$tag" \
                "build/ilp_$k/polyselect" stage1 --run-dir "$dir/${tag}_rd" --dev 0 --lanes 2 \
                --n "$n" --min-coeff "$ad" --max-coeff "$ad" --qmin "$qmin" --qmax "$qmax" \
                > "$dir/$tag.log" 2>&1
            polys=$(grep -c '^n: ' "$dir/${tag}_rd/stage1/hits.ms")
            sha=$(sed -n 's/.*"hits_sha256": *"\([0-9a-f]\{12\}\).*/\1/p' "$dir/${tag}_rd/stage1/summary.json")
            echo "$tag polys=$polys sha=$sha load=$(cut -d' ' -f1 /proc/loadavg)"
            # the run directory is large and the trace holds everything needed from here
            rm -rf "$dir/${tag}_rd"
        done
    done
    r=$((r + 1))
done

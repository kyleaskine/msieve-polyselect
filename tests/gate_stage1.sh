#!/bin/sh
# M5 gate for stage 1 on the GPU (STANDALONE_PLAN.md, M5):
#
#   golden     the canonical hit set of each stage 1 golden (fixtures/stage1/*.json, made
#              by msieve-s; tools/stage1_golden.sh) against polyselect stage1's, md5
#   caps       the C157 golden again with --test-caps: tiny starting capacities for the
#              found array, candidates, buckets and filter hash, and fewer hash bits a
#              slot, so every replay path runs and the emit sees unequal keys in a run;
#              the hit set must not change, nor (against the golden step's run) msieve's
#              dedup and matched counts
#   reference  the GPU against the exact CPU reference on small slices that cover the
#              three transform kernels (pp32_r32, pp32_r64, pp64_r64) and several
#              offsets per progression: hits.ms byte for byte
#   lanes      the C157 golden on one lane with blocking waits (as M6 waited, but with
#              the folded readback) and on three polling (the other steps run the
#              default: two lanes, polling; STANDALONE_PLAN.md, M7)
#   wide       special-q above 2^32 (this project's 64-bit special-q; msieve stops at
#              2^32 - 1, so there is no golden): the C194 at a_d 60060, whose size
#              formula allows 3.54 x 2^32, on windows just above 2^32 and at 3 x 2^32
#              (where most roots mod q^2 pass 64 bits). Every admitted collision must
#              pass Kleinjung's exact check and none may share a factor with q (the
#              transform zeroes such entries, so that count is 0 unless s1_gcd_q is
#              wrong), and hits must come; then a window at 3 x 2^32 against the CPU
#              reference, hits.ms byte for byte, with at least one hit
#   nobound    --no-q-bound past the size formula's bound (msieve stops there, so there
#              is no golden): the C157 golden's a_d 420, whose formula stops at
#              135631423, on q 10x to 10.7x that. The window must be searched as asked
#              (and recorded, as qmax_absolute), every admitted collision must pass
#              Kleinjung's check, none may share a factor with q, and hits must come;
#              then a window at 10x against the CPU reference, hits.ms byte for
#              byte, with at least one hit
#
#   sh tests/gate_stage1.sh [STEP...]       default: golden caps reference lanes wide nobound
#
# Each GPU run first checks the GPU is free (tests/gpu_free.sh: never alongside CUDA
# linear algebra). BIN selects the build; WORK (default build/gate_stage1) holds the runs.
cd "$(dirname "$0")/.." || exit 1
bin=${BIN:-build/polyselect}
work=${WORK:-build/gate_stage1}
steps=${*:-golden caps reference lanes wide nobound}
mkdir -p "$work"
fail=0

# a hit file's canonical form (tools/stage1_canonical.py's): records sorted bytewise,
# each followed by one newline
canonical() {
    awk 'BEGIN { RS = ""; ORS = "\n" } { gsub(/\n/, "\001"); print }' "$1" | LC_ALL=C sort | tr '\001' '\n'
}
json_field() { # $1 file, $2 key (a top-level string or number)
    sed -n "s/^  \"$2\": \"\{0,1\}\([^\",]*\)\"\{0,1\},\{0,1\}\$/\1/p" "$1" | head -n 1
}
# the GPU check, retried for up to two minutes, since the previous run's own utilization
# takes a few seconds to fade from nvidia-smi's reading; never skips the LA check
gpu_wait() {
    tries=0
    until sh tests/gpu_free.sh > /dev/null; do
        tries=$((tries + 1))
        [ "$tries" -lt 24 ] || { sh tests/gpu_free.sh; return 1; }
        sleep 5
    done
}
# $1 run name, then polyselect stage1 arguments (sh has no locals: the run name is
# rs_name, so a caller's own variables survive)
run_stage1() {
    rs_name=$1
    shift
    rm -rf "${work:?}/$rs_name"
    gpu_wait || { echo "gate_stage1: $rs_name: the GPU isn't free"; return 1; }
    if ! "$bin" stage1 --run-dir "$work/$rs_name" "$@" > "$work/$rs_name.out" 2>&1; then
        echo "gate_stage1: $rs_name: polyselect stage1 failed; see $work/$rs_name.out"
        return 1
    fi
}
# the replay counts summed over a run's log: bucket candidate found, hash caps, hash cuts
replays() {
    sed -n 's/.*replays: \([0-9]*\) bucket, \([0-9]*\) candidate, \([0-9]*\) found; hash caps \([0-9]*\), hash cuts \([0-9]*\).*/\1 \2 \3 \4 \5/p' \
        "$1/logs/stage1.log" | awk '{ for (i = 1; i <= 5; i++) s[i] += $i } END { print s[1]+0, s[2]+0, s[3]+0, s[4]+0, s[5]+0 }'
}
# msieve's dedup and matched counts summed over a run's log
dedup_matched() {
    sed -n 's/.* dedup \([0-9]*\) matched \([0-9]*\),.*/\1 \2/p' "$1/logs/stage1.log" |
        awk '{ d += $1; m += $2 } END { print d+0, m+0 }'
}
# the stage1 arguments of a golden: its a_d and audit window from the msieve command
golden_args() {
    cmd=$(sed -n 's/^  "command": "\(.*\)",$/\1/p' "$1")
    ad=$(echo "$cmd" | sed -n 's/.*min_coeff=\([0-9]*\).*/\1/p')
    printf -- '--n %s --min-coeff %s --max-coeff %s' "$(json_field "$1" n)" "$ad" "$ad"
    for k in qmin qmax aprog; do
        v=$(echo "$cmd" | sed -n "s/.*stage1_$k=\([0-9]*\).*/\1/p")
        [ -n "$v" ] && printf ' --%s %s' "$k" "$v"
    done
}
check_golden() { # $1 json, $2 run name, extra args after
    json=$1 name=$2
    shift 2
    # shellcheck disable=SC2046
    run_stage1 "$name" $(golden_args "$json") "$@" || { fail=$((fail + 1)); return; }
    want=$(json_field "$json" md5_canonical)
    have=$(canonical "$work/$name/stage1/hits.ms" | md5sum | cut -d' ' -f1)
    count=$(grep -c '^n: ' "$work/$name/stage1/hits.ms")
    if [ "$have" = "$want" ]; then
        echo "gate_stage1: $name: $count polynomials, identical to the reference ($want)"
    else
        echo "gate_stage1: $name: $count polynomials, md5 $have, the reference's $want ($(json_field "$json" records))"
        fail=$((fail + 1))
    fi
}

for step in $steps; do
    case $step in
    golden)
        for json in fixtures/stage1/*.json; do
            check_golden "$json" "$(basename "$json" .json)"
        done ;;
    caps)
        check_golden fixtures/stage1/c157_420.json c157_420_caps --test-caps
        r=$(replays "$work/c157_420_caps")
        echo "gate_stage1: c157_420_caps: replays (bucket candidate found), hash caps, hash cuts: $r"
        for c in $r; do
            [ "$c" -gt 0 ] || { echo "gate_stage1: c157_420_caps: a capacity path never ran"; fail=$((fail + 1)); break; }
        done
        if [ -f "$work/c157_420/logs/stage1.log" ]; then
            want=$(dedup_matched "$work/c157_420") have=$(dedup_matched "$work/c157_420_caps")
            if [ "$have" = "$want" ]; then
                echo "gate_stage1: c157_420_caps: dedup and matched as the golden step's run ($have)"
            else
                echo "gate_stage1: c157_420_caps: dedup and matched $have, the golden step's run $want"
                fail=$((fail + 1))
            fi
        else
            echo "gate_stage1: c157_420_caps: no golden step run to compare dedup and matched with"
        fi ;;
    lanes)
        for spec in 1:block:blocking 3:poll:polling; do
            k=${spec%%:*} w=${spec#*:} w=${w%%:*} say=${spec##*:}
            check_golden fixtures/stage1/c157_420.json "c157_420_lanes$k" --lanes "$k" --gpu-wait "$w"
            grep -q "GPU: .*, $k lanes*, $say waits" "$work/c157_420_lanes$k/logs/stage1.log" || {
                echo "gate_stage1: c157_420_lanes$k: the run didn't get $k lanes and $say waits"
                fail=$((fail + 1)); }
        done ;;
    reference)
        c157=$(json_field fixtures/stage1/c157_420.json n)
        c115=$(echo "$c157" | cut -c1-114)1
        c125=$(echo "$c157" | cut -c1-124)1
        for spec in "c115_r32:$c115:12:120:3000:1" "c115_r64:$c115:12:120:3000:3" "c115_auto:$c115:12:48:3000:0" \
                    "c125_pp64:$c125:60:400:5000:1" "c125_aprog2:$c125:60:240:5000:2"; do
            IFS=: read -r name n lo hi qmax aprog <<EOF
$spec
EOF
            a="--n $n --min-coeff $lo --max-coeff $hi --qmax $qmax"
            [ "$aprog" -gt 0 ] && a="$a --aprog $aprog"
            # shellcheck disable=SC2086
            run_stage1 "${name}_gpu" $a || { fail=$((fail + 1)); continue; }
            rm -rf "$work/${name}_cpu"
            # shellcheck disable=SC2086
            if ! "$bin" stage1 --run-dir "$work/${name}_cpu" $a --cpu-reference > "$work/${name}_cpu.out" 2>&1; then
                echo "gate_stage1: $name: the CPU reference failed; see $work/${name}_cpu.out"
                fail=$((fail + 1))
                continue
            fi
            count=$(grep -c '^n: ' "$work/${name}_gpu/stage1/hits.ms")
            if cmp -s "$work/${name}_gpu/stage1/hits.ms" "$work/${name}_cpu/stage1/hits.ms"; then
                echo "gate_stage1: $name: GPU and CPU reference identical ($count polynomials)"
            else
                echo "gate_stage1: $name: the GPU's hits differ from the CPU reference's"
                fail=$((fail + 1))
            fi
        done ;;
    wide)
        c194=$(json_field fixtures/stage1/c194_60060_q1e8.json n)
        for spec in "wide_2_32:4294967296:4304967296" "wide_3x2_32:12884901888:12894901888"; do
            IFS=: read -r name lo hi <<EOF
$spec
EOF
            run_stage1 "$name" --n "$c194" --min-coeff 60060 --max-coeff 60060 --qmin "$lo" --qmax "$hi" ||
                { fail=$((fail + 1)); continue; }
            log="$work/$name/logs/stage1.log"
            line=$(grep '^coeff 60060: ' "$log")
            admitted=$(echo "$line" | sed -n 's/.* \([0-9]*\) admitted, .*/\1/p')
            coprime=$(echo "$line" | sed -n 's/.* \([0-9]*\) not coprime, .*/\1/p')
            kleinjung=$(echo "$line" | sed -n "s/.* \([0-9]*\) failed Kleinjung's check.*/\1/p")
            range=$(sed -n 's/.*coeff 60060 norm .* specialq \([0-9]* - [0-9]*\) other.*/\1/p' "$log")
            count=$(grep -c '^n: ' "$work/$name/stage1/hits.ms")
            if [ "$range" = "$lo - $hi" ] && [ "${admitted:-0}" -gt 0 ] && [ "$coprime" = 0 ] && [ "$kleinjung" = 0 ] &&
               [ "$count" -gt 0 ]; then
                echo "gate_stage1: $name: special-q $range, $count polynomials, $admitted admitted collisions, none sharing a factor with q or failing Kleinjung's check"
            else
                echo "gate_stage1: $name: special-q '$range' (wanted $lo - $hi), $count polynomials, ${admitted:-?} admitted, ${coprime:-?} not coprime, ${kleinjung:-?} failed Kleinjung's check"
                fail=$((fail + 1))
            fi
        done
        # at 3 x 2^32, where about 9 in 10 roots mod q^2 pass 64 bits: about 4,000 special-q
        # roots, about 5 minutes on the CPU reference (75 ms a root)
        name=wide_ref
        a="--n $c194 --min-coeff 60060 --max-coeff 60060 --qmin 12884901888 --qmax 12885051888"
        # shellcheck disable=SC2086
        if run_stage1 "${name}_gpu" $a; then
            rm -rf "${work:?}/${name:?}_cpu"
            # shellcheck disable=SC2086
            if ! "$bin" stage1 --run-dir "$work/${name}_cpu" $a --cpu-reference > "$work/${name}_cpu.out" 2>&1; then
                echo "gate_stage1: $name: the CPU reference failed; see $work/${name}_cpu.out"
                fail=$((fail + 1))
            elif [ "$(grep -c '^n: ' "$work/${name}_cpu/stage1/hits.ms")" -eq 0 ]; then
                echo "gate_stage1: $name: the CPU reference found no hits, so the comparison tests nothing"
                fail=$((fail + 1))
            elif cmp -s "$work/${name}_gpu/stage1/hits.ms" "$work/${name}_cpu/stage1/hits.ms"; then
                echo "gate_stage1: $name: GPU and CPU reference identical at 3 x 2^32 ($(grep -c '^n: ' "$work/${name}_gpu/stage1/hits.ms") polynomials)"
            else
                echo "gate_stage1: $name: the GPU's hits differ from the CPU reference's"
                fail=$((fail + 1))
            fi
        else
            fail=$((fail + 1))
        fi ;;
    nobound)
        c157=$(json_field fixtures/stage1/c157_420.json n)
        # 10x the formula's 135631423 to 10.7x: about 2.3 million special-q roots, about
        # 40 s on the GPU
        name=nobound_10x lo=1356314230 hi=1456314230
        if run_stage1 "$name" --n "$c157" --min-coeff 420 --max-coeff 420 --qmin "$lo" --qmax "$hi" --no-q-bound; then
            log="$work/$name/logs/stage1.log"
            line=$(grep '^coeff 420: ' "$log")
            admitted=$(echo "$line" | sed -n 's/.* \([0-9]*\) admitted, .*/\1/p')
            coprime=$(echo "$line" | sed -n 's/.* \([0-9]*\) not coprime, .*/\1/p')
            kleinjung=$(echo "$line" | sed -n "s/.* \([0-9]*\) failed Kleinjung's check.*/\1/p")
            range=$(sed -n 's/.*coeff 420 norm .* specialq \([0-9]* - [0-9]*\) other.*/\1/p' "$log")
            count=$(grep -c '^n: ' "$work/$name/stage1/hits.ms")
            if [ "$range" = "$lo - $hi" ] && [ "${admitted:-0}" -gt 0 ] && [ "$coprime" = 0 ] && [ "$kleinjung" = 0 ] &&
               [ "$count" -gt 0 ] && grep -q '"qmax_absolute": '"$hi" "$work/$name/stage1/settings.json"; then
                echo "gate_stage1: $name: special-q $range, $count polynomials, $admitted admitted collisions, none sharing a factor with q or failing Kleinjung's check"
            else
                echo "gate_stage1: $name: special-q '$range' (wanted $lo - $hi), $count polynomials, ${admitted:-?} admitted, ${coprime:-?} not coprime, ${kleinjung:-?} failed Kleinjung's check"
                fail=$((fail + 1))
            fi
        else
            fail=$((fail + 1))
        fi
        # at 10x: about 6,000 special-q roots, about 80 s on the CPU reference (13 ms a root)
        name=nobound_ref
        a="--n $c157 --min-coeff 420 --max-coeff 420 --qmin 1356314230 --qmax 1356554230 --no-q-bound"
        # shellcheck disable=SC2086
        if run_stage1 "${name}_gpu" $a; then
            rm -rf "${work:?}/${name:?}_cpu"
            # shellcheck disable=SC2086
            if ! "$bin" stage1 --run-dir "$work/${name}_cpu" $a --cpu-reference > "$work/${name}_cpu.out" 2>&1; then
                echo "gate_stage1: $name: the CPU reference failed; see $work/${name}_cpu.out"
                fail=$((fail + 1))
            elif [ "$(grep -c '^n: ' "$work/${name}_cpu/stage1/hits.ms")" -eq 0 ]; then
                echo "gate_stage1: $name: the CPU reference found no hits, so the comparison tests nothing"
                fail=$((fail + 1))
            elif cmp -s "$work/${name}_gpu/stage1/hits.ms" "$work/${name}_cpu/stage1/hits.ms"; then
                echo "gate_stage1: $name: GPU and CPU reference identical at 10x the formula's bound ($(grep -c '^n: ' "$work/${name}_gpu/stage1/hits.ms") polynomials)"
            else
                echo "gate_stage1: $name: the GPU's hits differ from the CPU reference's"
                fail=$((fail + 1))
            fi
        else
            fail=$((fail + 1))
        fi ;;
    *)
        echo "gate_stage1: unknown step $step"
        fail=$((fail + 1)) ;;
    esac
done
echo "gate_stage1: $fail failure(s)"
[ "$fail" -eq 0 ]

#!/bin/sh
# M5 gate for stage 1 on the GPU (STANDALONE_PLAN.md, M5):
#
#   golden     the canonical hit set of each stage 1 golden (fixtures/stage1/*.json, made
#              by msieve-s; tools/stage1_golden.sh) against polyselect stage1's, md5
#   caps       the C157 golden again with --test-caps: tiny starting capacities for the
#              found array, candidates, buckets and filter hash, and fewer hash bits a
#              slot, so every replay path runs and the emit sees unequal keys in a run;
#              the hit set must not change, nor (against the golden step's run) msieve's
#              dedup and matched counts.
#
#              Run twice, once an engine. The packed filter has five capacity paths (the
#              bucket table, candidates, the found array, the hash-table word cap and the
#              hash-bit cut) and all five must fire; the cooperative Bloom has no buckets
#              and no per-slot hash budget, so only candidates and found exist there and
#              those two must fire. Testing only the default would leave the packed
#              engine's bucket replay -- still the fallback on a device that cannot launch
#              cooperatively -- with no coverage at all.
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
#   slices     --q-slices: the golden's C157 window with --aprog 1, whole against 8
#              slices, whose hits must be the same set; plus the slices in the log, the
#              count in settings.json, and no key at all in the unsliced run's
#
#   sh tests/gate_stage1.sh [STEP...]  default: golden caps reference lanes wide nobound slices
#
# Each GPU run first checks the GPU is free (tests/gpu_free.sh: never alongside CUDA
# linear algebra). BIN selects the build; WORK (default build/gate_stage1) holds the runs.
cd "$(dirname "$0")/.." || exit 1
bin=${BIN:-build/polyselect}
work=${WORK:-build/gate_stage1}
steps=${*:-golden caps reference lanes wide nobound slices}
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
# lanes that gave up the cooperative filter, summed over a run's log
fallbacks() {
    sed -n 's/.*filter fallbacks \([0-9]*\).*/\1/p' "$1/logs/stage1.log" |
        awk '{ s += $1 } END { print s+0 }'
}
# msieve's dedup and matched counts summed over a run's log
dedup_matched() {
    sed -n 's/.* dedup \([0-9]*\) matched \([0-9]*\),.*/\1 \2/p' "$1/logs/stage1.log" |
        awk '{ d += $1; m += $2 } END { print d+0, m+0 }'
}
# the stage1 arguments of a golden: its a_d and audit window from the msieve command
# Pin msieve's progression range (64 / 2.4) explicitly so golden parity holds even if
# the production defaults change.
golden_args() {
    cmd=$(sed -n 's/^  "command": "\(.*\)",$/\1/p' "$1")
    ad=$(echo "$cmd" | sed -n 's/.*min_coeff=\([0-9]*\).*/\1/p')
    printf -- '--n %s --min-coeff %s --max-coeff %s --p-max-mult 64 --p-scale 2.4' "$(json_field "$1" n)" "$ad" "$ad"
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
        # the packed engine: all five capacity paths
        check_golden fixtures/stage1/c157_420.json c157_420_caps --test-caps --packed-filter
        r=$(replays "$work/c157_420_caps")
        echo "gate_stage1: c157_420_caps: packed replays (bucket candidate found), hash caps, hash cuts: $r"
        for c in $r; do
            [ "$c" -gt 0 ] || { echo "gate_stage1: c157_420_caps: a packed capacity path never ran"; fail=$((fail + 1)); break; }
        done
        # the cooperative Bloom: candidates and found, the only two it has
        check_golden fixtures/stage1/c157_420.json c157_420_caps_bloom --test-caps
        rb=$(replays "$work/c157_420_caps_bloom")
        echo "gate_stage1: c157_420_caps_bloom: bloom replays (bucket candidate found), hash caps, hash cuts: $rb"
        # read into names rather than `set --`, which would overwrite the script's own
        # positional parameters (steps=${*:-...} has already consumed them, but the next
        # step to forward "$@" would silently get these five counts instead)
        read -r b_bucket b_cand b_found b_caps b_cuts <<EOF
$rb
EOF
        if [ "${b_cand:-0}" -gt 0 ] && [ "${b_found:-0}" -gt 0 ]; then
            echo "gate_stage1: c157_420_caps_bloom: both of its capacity paths ran"
        else
            echo "gate_stage1: c157_420_caps_bloom: a capacity path never ran (candidates ${b_cand:-?}, found ${b_found:-?})"
            fail=$((fail + 1))
        fi
        if [ "${b_bucket:-1}" -ne 0 ] || [ "${b_caps:-1}" -ne 0 ] || [ "${b_cuts:-1}" -ne 0 ]; then
            echo "gate_stage1: c157_420_caps_bloom: the Bloom reported a bucket replay or a hash cap/cut, which it has none of: $rb"
            fail=$((fail + 1))
        fi
        # Without this the Bloom arms prove nothing on a box that refuses the cooperative
        # launch: they would quietly run the packed engine and still match the golden.
        # Two signals, because a device refused at open never reaches a launch and so
        # reports no fallback: the GPU line names the engine the run actually opened, and
        # the counter catches a lane that gave the filter up part way through.
        fb=$(fallbacks "$work/c157_420_caps_bloom")
        if ! grep -q "GPU: .*bloom filter" "$work/c157_420_caps_bloom/logs/stage1.log"; then
            echo "gate_stage1: c157_420_caps_bloom: the run opened the packed engine, so this arm measured nothing:"
            sed -n 's/^\(GPU: .*\)$/    \1/p' "$work/c157_420_caps_bloom/logs/stage1.log"
            fail=$((fail + 1))
        elif [ "$fb" -ne 0 ]; then
            echo "gate_stage1: c157_420_caps_bloom: $fb lane(s) gave up the filter part way, so this arm is mixed"
            fail=$((fail + 1))
        else
            echo "gate_stage1: c157_420_caps_bloom: the cooperative filter opened and ran every batch"
        fi
        # A packed baseline at full capacities, for two things: the cross-engine parity
        # check (both engines, same window, same hit set) and a like-for-like partner for
        # the packed caps run's dedup and matched.
        check_golden fixtures/stage1/c157_420.json c157_420_packed --packed-filter
        # and the Bloom's own full-capacity partner, built here rather than borrowed from the
        # golden step: pairing against c157_420 made this step depend on another one, so
        # `STEPS=caps` on a clean tree skipped the comparison and still reported success,
        # and on a dirty one it compared against whatever an older binary had left behind.
        check_golden fixtures/stage1/c157_420.json c157_420_bloom
        # dedup and matched count how the filter's own grouping landed, not a property of
        # the hit set, and the two engines group differently: packed sorts by the slot's
        # truncated hash, so a run can hold unequal keys (and --test-caps cuts its hash
        # bits, widening runs further), while the Bloom sorts by the full 64-bit
        # filter_hash(key, record). So each engine is compared only with itself.
        for pair in "c157_420_caps:c157_420_packed:packed" "c157_420_caps_bloom:c157_420_bloom:bloom"; do
            caps_run=${pair%%:*}; rest=${pair#*:}; base_run=${rest%%:*}; which=${rest##*:}
            if [ -f "$work/$base_run/logs/stage1.log" ]; then
                want=$(dedup_matched "$work/$base_run") have=$(dedup_matched "$work/$caps_run")
                if [ "$have" = "$want" ]; then
                    echo "gate_stage1: $caps_run: dedup and matched as the $which run at full capacities ($have)"
                else
                    echo "gate_stage1: $caps_run: dedup and matched $have, the $which run at full capacities $want"
                    fail=$((fail + 1))
                fi
            else
                # a failure, not a note: this is the comparison the step exists for
                echo "gate_stage1: $caps_run: no $which run at full capacities to compare dedup and matched with"
                fail=$((fail + 1))
            fi
        done ;;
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
        # Pin msieve's 64/2.4 on the five named-kernel slices so changing defaults cannot
        # silently shift c125_pp64/c125_aprog2 below p_max = 65536 or c115_r64 below
        # key_bits = 33, and assert the observed p_max hits the intended kernel. Also run
        # c157_prog48 to exercise the 48/6.0 progression range on pp64 against CPU ref.
        for spec in "c115_r32:$c115:12:120:3000:1:64:2.4:pp32_r32" \
                    "c115_r64:$c115:12:120:3000:3:64:2.4:pp32_r64" \
                    "c115_auto:$c115:12:48:3000:0:64:2.4:pp32" \
                    "c125_pp64:$c125:60:400:5000:1:64:2.4:pp64" \
                    "c125_aprog2:$c125:60:240:5000:2:64:2.4:pp64" \
                    "c157_prog48:$c157:420:420:300:0:48:6.0:pp64"; do
            IFS=: read -r name n lo hi qmax aprog pmult pscale want_path <<EOF
$spec
EOF
            a="--n $n --min-coeff $lo --max-coeff $hi --qmax $qmax --p-max-mult $pmult --p-scale $pscale"
            [ "$aprog" -gt 0 ] && a="$a --aprog $aprog"
            # shellcheck disable=SC2086
            run_stage1 "${name}_gpu" $a || { fail=$((fail + 1)); continue; }
            # Verify the slice actually exercised its named kernel path (no silent drift).
            pmax_list=$(sed -n 's/.* other [0-9]* - \([0-9]*\)$/\1/p' "$work/${name}_gpu/logs/stage1.log")
            path_ok=$(echo "$pmax_list" | awk -v want="$want_path" '
                { n++; p = $1 + 0; if (p >= 65536) ge64++; if (p < 65536) lt64++; if (p * p * 2 > 2147483648) r64++; }
                END {
                    if (n == 0) exit 1;
                    if (want == "pp64") exit !(ge64 == n);
                    if (want == "pp32" || want == "pp32_r32") exit !(lt64 == n);
                    if (want == "pp32_r64") exit !(lt64 == n && r64 > 0);
                    exit 1;
                }' && echo yes || echo no)
            if [ "$path_ok" != "yes" ]; then
                echo "gate_stage1: $name: p_max values ($pmax_list) did not hit expected $want_path path"
                fail=$((fail + 1))
                continue
            fi
            rm -rf "$work/${name}_cpu"
            # shellcheck disable=SC2086
            if ! "$bin" stage1 --run-dir "$work/${name}_cpu" $a --cpu-reference > "$work/${name}_cpu.out" 2>&1; then
                echo "gate_stage1: $name: the CPU reference failed; see $work/${name}_cpu.out"
                fail=$((fail + 1))
                continue
            fi
            count=$(grep -c '^n: ' "$work/${name}_gpu/stage1/hits.ms")
            if cmp -s "$work/${name}_gpu/stage1/hits.ms" "$work/${name}_cpu/stage1/hits.ms"; then
                echo "gate_stage1: $name: GPU and CPU reference identical ($count polynomials, $want_path)"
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
    slices)
        # Sub-coefficient work units (STANDALONE_PLAN.md, M8 Piece 1): cutting a
        # coefficient's special-q window into slices must not change the hits it finds.
        # Compared against an unsliced run of the same window rather than against the
        # golden's md5, because both arms pin --aprog 1 and the golden was made with the
        # automatic offset planes, which find one record more on this window (12,739
        # against 12,738: measurements/20270101_slice_parity/). Pinning is what the guard
        # requires, and is why the parity is exact rather than near.
        # shellcheck disable=SC2046
        if run_stage1 slices_plain $(golden_args fixtures/stage1/c157_420.json) --aprog 1 &&
            run_stage1 slices_8 $(golden_args fixtures/stage1/c157_420.json) --aprog 1 --q-slices 8; then
            plain=$(canonical "$work/slices_plain/stage1/hits.ms" | md5sum | cut -d' ' -f1)
            eight=$(canonical "$work/slices_8/stage1/hits.ms" | md5sum | cut -d' ' -f1)
            n_plain=$(grep -c '^n: ' "$work/slices_plain/stage1/hits.ms")
            n_eight=$(grep -c '^n: ' "$work/slices_8/stage1/hits.ms")
            if [ "$plain" = "$eight" ]; then
                echo "gate_stage1: slices: 8 slices found the same $n_eight polynomials as one ($plain)"
            else
                echo "gate_stage1: slices: 8 slices found $n_eight polynomials ($eight), one found $n_plain ($plain)"
                fail=$((fail + 1))
            fi
            # the slices really ran: 8 units, each named in the log, and recorded in settings
            tagged=$(grep -c 'coeff .* \[./8\]' "$work/slices_8/logs/stage1.log")
            if [ "$tagged" -ne 8 ] || ! grep -q '"q_slices": 8' "$work/slices_8/stage1/settings.json"; then
                echo "gate_stage1: slices: $tagged of 8 slices in the log, or q_slices missing from settings.json"
                fail=$((fail + 1))
            fi
            # and an unsliced run still records nothing, so its settings -- and its
            # checkpoint identity -- are what they were before slicing existed
            if grep -q 'q_slices' "$work/slices_plain/stage1/settings.json"; then
                echo "gate_stage1: slices: an unsliced run wrote a q_slices key"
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

#!/bin/sh
# Stage 1 benchmark for a GPU box (a new rented instance, or this machine after a driver
# or build change): fixed stage 1 workloads, timed, with their hit sets checked against
# the RTX 5070's. Speed is the coefficient's own wall-clock time from logs/stage1.log
# (CUDA start-up isn't in it); "vs 5070" is the 5070's time over this box's on the same
# workload, so 1.50x means 50% more stage 1 work per hour. K is roots/s times the p range
# width, comparable with measurements/20261201_stage1_rate/'s table.
#
#   sh tools/bench_box.sh [WORKLOAD...]     default: c172 c193 c217 (4.3 min on the 5070)
#
#   c172  AS1734's C172, a_d 2520, q 150M-172M: a narrow p range (3.5M wide), 2.49M roots
#   c193  AS1134's C193, a_d 138600, q 4.27e9-4.32e9: 8.5M wide, 1.25M roots, half of
#         them above 2^32 (the 64-bit special-q kernels, as a --qmax 2^33 job runs them)
#   c217  AS4788's C217, a_d 360360, q 4.292e9-4.297e9: 53M wide, 181k roots, 40% above
#         2^32
#
# Build first: make -j, or make -j CUDA=<cc> on a card that isn't Blackwell (89 on Ada; the
# default is 120); the script stops if the build can't run on the card. Every run first
# checks the GPU is free (tests/gpu_free.sh; FORCE_GPU=1 skips the idle check, never the
# linear-algebra one). It runs on device 0 only, the GPU that check reads. BIN selects
# the build, WORK the work directory (default build/bench; each workload's run directory
# is replaced). The summary is also written to $WORK/summary.txt. Exits 1 if a run fails or a hit set differs from
# the 5070's: a box whose hits differ is computing something else, and its runs can't be
# trusted.
cd "$(dirname "$0")/.." || exit 1
bin=${BIN:-build/polyselect}
work=${WORK:-build/bench}
workloads=${*:-c172 c193 c217}

# The workloads: N, a_d, the q window, the 5070's polynomial count and hits.ms sha256,
# and its median time in seconds.
#
# **The seconds are per selection pass, so they move when the engine does.** They were
# 80.8 / 87.8 / 85.1 from three runs on 2026-12-12 (measurements/20261212_bench_box/), all
# with the packed filter. The cooperative Bloom filter became the default on 2026-12-22
# and the same card then ran these windows in 62.9 / 62.0 / 75.6 s, so the stale figures
# made an identical 5070 score 1.28x / 1.42x / 1.13x against itself -- and because the
# polynomial counts and hit hashes still matched, nothing failed loudly. Re-measured
# 2026-12-22 on the user's RTX 5070 under WSL2 with the shipped default
# (measurements/20261222_filter_port/). A box benchmarked before that date is not
# comparable with one after it; the ratios recorded in STANDALONE_PLAN.md's box table are
# against the old seconds.
n_c172=2537426714411686034857566376715260197148388308710484867836978343883278755257886077688827636908016761579826326515714014093904668073600879861905822406269614186070505713945819
n_c193=6009186363354565699728469342672086397522252975173488203657909766679106057309842686475104497052439094414871854092174456757789575014171964652384075755169411721123305869769330239718616591019504599
n_c217=5866658799135980618061310759803276431172969413190288779761403593388741498817060866950693257520074762445520250936470979668122368240702396001452979011576462486092884104304353023901178745160505095911619854177556085916437
# name a_d qmin qmax polys sha256 seconds
table='
c172 2520 150000000 172000000 5217 87566eaaae01fb5c4057a307632f64350ea03e651b9da568de4a64bbba40d848 62.9
c193 138600 4270000000 4320000000 1869 e77541ac467567547613f44160fe1957cc14ae4187cd615e8fd3af380d6a1808 62.0
c217 360360 4292000000 4297000000 197 25dd81897c0417d25ff2abe5a4ff17d428e8bce144b795156be57ef156a1ab1d 75.6
'

[ -x "$bin" ] || { echo "bench_box: no $bin; build first: make -j (CUDA=<cc> for a non-Blackwell card)"; exit 1; }
for w in $workloads; do
    echo "$table" | awk -v w="$w" '$1 == w { f = 1 } END { exit !f }' ||
        { echo "bench_box: unknown workload '$w' (c172, c193 or c217)"; exit 1; }
done
mkdir -p "$work" || exit 1
out=$work/summary.txt
: > "$out" || exit 1
say() { echo "$@" | tee -a "$out"; }

# the build's architecture against the card's: an sm_120 build can't run on sm_89
ver=$("$bin" version 2>&1) || { echo "$ver"; echo "bench_box: $bin version failed"; exit 1; }
build_cc=$(echo "$ver" | sed -n 's/^build CUDA=\([0-9]*\) .*/\1/p')
src=$(echo "$ver" | sed -n 's/^polyselect source \(.\{12\}\).*/\1/p')
devline=$(echo "$ver" | grep "^device 0:" | head -n 1)
dev_cc=$(echo "$devline" | sed -n 's/.*, sm_\([0-9]*\),.*/\1/p')
if [ -z "$devline" ] || [ -z "$dev_cc" ] || [ -z "$build_cc" ]; then
    echo "$ver"
    echo "bench_box: can't read the build's CUDA= or device 0's sm_ from $bin version"
    exit 1
fi
if [ "$dev_cc" -lt "$build_cc" ]; then
    echo "bench_box: this build is for sm_$build_cc, but device 0 is sm_$dev_cc: make -j CUDA=$dev_cc"
    exit 1
fi
[ "$dev_cc" = "$build_cc" ] ||
    echo "bench_box: note: the build is for sm_$build_cc and device 0 is sm_$dev_cc (the driver compiles the PTX; make CUDA=$dev_cc builds for it)"

smi() { nvidia-smi -i 0 "$@" 2> /dev/null; }
gpu=$(smi --query-gpu=name,driver_version,memory.total,power.limit,power.default_limit,power.max_limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max \
    --format=csv,noheader,nounits)
cpu=$(sed -n 's/^model name[[:space:]]*: //p' /proc/cpuinfo | head -n 1)
say "polyselect stage 1 benchmark (tools/bench_box.sh), $(date -u '+%Y-%m-%d %H:%M UTC')"
say "build $src, CUDA=$build_cc; ${devline#device }"
# a rented box's host may cap the power limit below the card's default (an RTX 4070 at
# 150 W of 200, 2026-12-12), which a listing may not show: stage 1 then runs at the cap,
# if it reaches it (a 5070 Ti held at 2595 MHz drew 184-199 W of its 250). A host may also
# hold the SM or memory clock down: the medians below give both, against the maximums here.
echo "$gpu" | awk -F', *' 'NF >= 10 {
    printf "GPU %s, driver %s, %s MiB, power limit %s W (default %s, max %s), clock max SM %s, memory %s MHz, PCIe gen %s x%s\n",
        $1, $2, $3, $4, $5, $6, $7, $8, $9, $10
    if ($4 ~ /^[0-9.]+$/ && $5 ~ /^[0-9.]+$/ && $4 + 0 > 0 && $4 + 0 < 0.97 * $5)
        printf "note: the power limit is %.0f%% of the default: the host has capped it, which slows stage 1 if the card reaches it (the power medians below)\n",
            100 * $4 / $5 }' | tee -a "$out"
say "CPU ${cpu:-unknown}, $(nproc) threads, load $(cut -d' ' -f1-3 /proc/loadavg)"

# the GPU check before each run, retried for up to two minutes: the previous run's
# utilization takes a few seconds to fade from nvidia-smi's reading
gpu_wait() {
    tries=0
    until sh tests/gpu_free.sh > /dev/null; do
        tries=$((tries + 1))
        [ "$tries" -lt 24 ] || { sh tests/gpu_free.sh; return 1; }
        sleep 5
    done
}

# the GPU sampler is stopped however the script ends: Ctrl-C, kill, or a dropped SSH
# session (a signal the script traps waits for the running polyselect, which checkpoints
# and stops on Ctrl-C)
smi_pid=
stop_sampler() {
    [ -n "$smi_pid" ] || return 0
    kill "$smi_pid" 2> /dev/null
    wait "$smi_pid" 2> /dev/null
    smi_pid=
}
trap stop_sampler EXIT
trap 'stop_sampler; exit 130' INT
trap 'stop_sampler; exit 143' TERM
trap 'stop_sampler; exit 129' HUP

fail=0
rows=
for w in $workloads; do
    # shellcheck disable=SC2046 # the row's fields
    set -- $(echo "$table" | awk -v w="$w" '$1 == w')
    ad=$2 qmin=$3 qmax=$4 want_polys=$5 want_sha=$6 ref_secs=$7
    case $w in
        c172) n=$n_c172 ;;
        c193) n=$n_c193 ;;
        c217) n=$n_c217 ;;
    esac
    rd=$work/$w
    rm -rf "${rd:?}" "$rd.out" "$rd.smi"
    echo "$ad" > "$rd.coeffs" || exit 1
    echo "$w: a_d $ad, q $qmin-$qmax ..."
    gpu_wait || { say "$w: the GPU isn't free; stopping"; fail=1; break; }
    # GPU samples every 2 s while it runs: SM clock, power, temperature, utilization,
    # memory clock (stage 1 leans on memory: measurements/20261212_stage1_ncu/)
    nvidia-smi -i 0 --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu,clocks.mem \
        --format=csv,noheader,nounits -lms 2000 > "$rd.smi" 2> /dev/null &
    smi_pid=$!
    # Pin msieve's 64 / 2.4 progression range explicitly: the frozen want_polys / want_sha
    # table above was recorded at 64 / 2.4 (measurements/20261212_bench_box/).
    "$bin" stage1 --run-dir "$rd" --dev 0 --n "$n" --coeff-list "$rd.coeffs" --qmin "$qmin" --qmax "$qmax" \
        --p-max-mult 64 --p-scale 2.4 > "$rd.out" 2>&1
    status=$?
    stop_sampler
    if [ "$status" != 0 ]; then
        say "$w: polyselect stage1 failed (exit $status); see $rd.out"
        tail -n 5 "$rd.out"
        fail=1
        continue
    fi
    log=$rd/logs/stage1.log
    # which selection pass this box got: below 32 MiB of L2 the filter is refused and the
    # box runs the packed engine, which is 1.19-1.32x slower than these reference seconds
    # were measured at -- with the hit hashes still matching, so nothing else would say so
    engine=$(sed -n 's/^GPU: .*, \([a-z]*\) filter.*/\1/p' "$log" | head -n 1)
    [ -n "$engine" ] || engine="?"
    width=$(sed -n 's/.* other \([0-9]*\) - \([0-9]*\)$/\1 \2/p' "$log" | awk '{ print $2 - $1 }')
    # shellcheck disable=SC2046 # the line's four numbers
    set -- $(sed -n 's/^coeff [0-9]*\( \[[0-9]*\/[0-9]*\]\)\{0,1\}: \([0-9]*\) polys in \([0-9.]*\) s; [0-9]* batches, \([0-9]*\) q roots of \([0-9]*\),.*/\2 \3 \4 \5/p' "$log")
    polys=$1 secs=$2 roots=$3 total=$4
    sha=$(sed -n 's/.*"hits_sha256": *"\([0-9a-f]*\)".*/\1/p' "$rd/stage1/summary.json")
    if [ -z "$secs" ] || [ -z "$width" ] || [ "$roots" != "$total" ]; then
        say "$w: can't read the coefficient's lines in $log"
        fail=1
        continue
    fi
    if [ "$polys" = "$want_polys" ] && [ "$sha" = "$want_sha" ]; then
        hits="ok ($polys)"
    else
        hits="DIFFER ($polys, sha256 ${sha%"${sha#????????????}"}; the 5070 has $want_polys)"
        fail=1
    fi
    row=$(awk -v w="$w" -v ad="$ad" -v width="$width" -v roots="$roots" -v secs="$secs" -v ref="$ref_secs" -v hits="$hits" \
        -v eng="$engine" -v smi="$rd.smi" 'BEGIN {
        rate = roots / secs
        vs = ref + 0 > 0 ? sprintf("%.2fx", ref / secs) : "-"
        # medians of the samples taken while the GPU was working (utilization over 50%)
        n = 0
        while ((getline line < smi) > 0) {
            split(line, f, /, */)
            if (f[4] + 0 > 50) { n++; clk[n] = f[1] + 0; pw[n] = f[2] + 0; tc[n] = f[3] + 0; ut[n] = f[4] + 0; mc[n] = f[5] + 0 }
        }
        if (n) {
            gpu = sprintf("SM %d, mem %d MHz, %d W, %d C, %d%%", med(clk, n), med(mc, n), med(pw, n), med(tc, n), med(ut, n))
        } else
            gpu = "no samples"
        printf "%-5s %7s %6.1fM %9d %7.1f %8.0f %8.2e %7s %-6s  %-38s %s\n", w, ad, width / 1e6, roots, secs, rate, rate * width, vs, eng, gpu, hits
    }
    function med(a, n,    i, j, t) {
        for (i = 2; i <= n; i++) { t = a[i]; for (j = i - 1; j >= 1 && a[j] > t; j--) a[j + 1] = a[j]; a[j + 1] = t }
        return n % 2 ? a[(n + 1) / 2] : (a[n / 2] + a[n / 2 + 1]) / 2
    }')
    echo "  $row"
    rows="$rows$row
"
done

say ""
printf "%-5s %7s %7s %9s %7s %8s %8s %7s %-6s  %-38s %s\n" work a_d "p width" roots secs roots/s K "vs 5070" \
    filter "GPU median" "hits (polys)" | tee -a "$out"
printf '%s' "$rows" | tee -a "$out"
[ "$fail" = 0 ] || say "bench_box: FAILED (see above)"
echo "(also in $out)"
exit "$fail"

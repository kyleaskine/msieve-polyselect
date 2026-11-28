#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
experiment=measurements/20261126_lambda_replays
build=build/20261126-overnight
previous=measurements/20261125_as1464_as3270_420
# The idle RTX 5070 desktop stayed at 3,086–3,090 MiB on Nov 26.
export GPU_MEM_MAX=3200
unset FORCE_GPU
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
complete() {
    python3 -c 'import json, sys; sys.exit(json.load(open(sys.argv[1])).get("stage") != "complete")' \
        "$1/status.json" 2>/dev/null
}
gpu_wait() {
    while [[ ! -e "$experiment/STOP" ]]; do
        if sh tests/gpu_free.sh; then return; fi
        sleep 60
    done
    return 1
}
guarded() {
    local name="$1" pid rc interrupted
    shift
    while true; do
        gpu_wait || return 3
        log "starting $name"
        setsid nice -n 19 "$@" >> "runs/$name.out" 2>&1 &
        pid=$! interrupted=0
        while kill -0 "$pid" 2>/dev/null; do
            if [[ -e "$experiment/STOP" ]] || ! FORCE_GPU=1 sh tests/gpu_free.sh >/dev/null 2>&1; then
                log "pausing $name (stop file or CUDA linear algebra), worker $pid"
                interrupted=1
                kill -INT -- "-$pid" 2>/dev/null || true
                sleep 2
                kill -INT -- "-$pid" 2>/dev/null || true
                sleep 8
                kill -TERM -- "-$pid" 2>/dev/null || true
                break
            fi
            sleep 10
        done
        if wait "$pid"; then rc=0; else rc=$?; fi
        log "$name exit $rc"
        tail -n 6 "runs/$name.out"
        if (( !interrupted || !rc )); then return "$rc"; fi
        if [[ -e "$experiment/STOP" ]]; then return 3; fi
    done
}
lambda_trial() {
    local name="$1"
    if complete "runs/$name"; then log "already complete $name"; return; fi
    test -e "runs/$name/replay/ready.json" || return 1
    guarded "$name" "$build/polyselect-lambda" ropt --run-dir "runs/$name" \
        --lambda-replay --allow-other-build --workers 2
}
sieve() {
    if [[ -e runs/c214_lambda_sieve/results.json ]]; then log "already complete C214 sieve"; return; fi
    guarded c214_lambda_sieve python3 "$experiment/sieve_repeat.py"
}
control() {
    local job="$1" name="${1}_control"
    if complete "runs/$name"; then log "already complete $name"; return; fi
    guarded "$name" "$build/polyselect" run --run-dir "runs/$name" \
        --n "$(cat "$previous/${job}_n.txt")" --min-coeff 420 --coeff-mult 420 --num-polys 400000 \
        --params job:29,30,14,10000000 --lattice 14,8192 --qband 10000000,25000000,7
}
as2664() {
    if complete runs/as2664; then log "already complete as2664"; return; fi
    guarded as2664 "$build/polyselect" run --run-dir runs/as2664 \
        --n "$(cat "$experiment/as2664_n.txt")" --min-coeff 27720 --coeff-mult 27720 --num-polys 1200000 \
        --params job:31,32,14.5,35000000 --lattice 15,8192 --qband 35000000,160000000,7
}
case "${1:-all}" in
    launch)
        [[ -s runs/c214_lambda/replay/ready.json && -s runs/as1464_lambda/replay/ready.json ]]
        [[ -s "$experiment/sieve_repeat.py" && -s "$experiment/as2664_n.txt" ]]
        nohup setsid bash "$0" all >> runs/20261126_overnight.log 2>&1 </dev/null &
        log "overnight queue started (launcher PID $!), log runs/20261126_overnight.log"
        ;;
    all)
        exec 9>runs/20261126_overnight.lock
        flock -n 9 || { log "overnight queue already running"; exit 1; }
        failed=0
        record() {
            [[ ! -e "$experiment/STOP" ]] || exit 3
            if "$@"; then return; fi
            log "FAILED $* (continuing with available independent runs)"
            failed=1
        }
        record lambda_trial c214_lambda
        if complete runs/c214_lambda; then record sieve; else log "skipping sieve pending C214 replay"; fi
        record lambda_trial as1464_lambda
        record control as1464
        record control as3270
        record as2664
        du -sh build runs
        log "overnight queue finished with status $failed"
        exit "$failed"
        ;;
    *) exit 2 ;;
esac

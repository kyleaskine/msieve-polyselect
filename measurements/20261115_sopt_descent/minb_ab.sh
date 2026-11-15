#!/bin/sh
# times sopt e0 on 20k C188 polys for each descent launch-bound build (build/minbK: the
# descent's __launch_bounds__ min blocks K), ROUNDS rotating rounds (default 5), each run
# gated by tests/gpu_free.sh and its output checked against the golden
cd "$(dirname "$0")/../.." || exit 1
rounds=${ROUNDS:-5}
set -- 1 12 16 24
date
for r in $(seq "$rounds"); do
    i=0
    for _ in 1 12 16 24; do
        idx=$(( (i + r - 1) % 4 + 1 ))
        eval "m=\${$idx}"
        i=$((i + 1))
        sh build/m7/gpu_wait.sh || { echo "GPU not free"; exit 1; }
        /usr/bin/time -f "%e" -o build/m7/sopt/t.txt build/minb$m/polyselect sopt -sopteffort 0 build/m7/sopt/e0_20k.ms \
            > build/m7/sopt/o.txt 2> build/m7/sopt/o.err
        if tail -n +2 build/m7/sopt/o.txt | cmp -s - build/m7/sopt/want; then same=identical; else same=DIFFERS; fi
        echo "round $r minb $m: wall $(cat build/m7/sopt/t.txt) s; $(grep -o '[0-9]* workers ([0-9.]* GB scratch)' build/m7/sopt/o.err); $(grep -o 'lll [0-9.]* s' build/m7/sopt/o.err); $(grep -o 'descent [0-9.]* s' build/m7/sopt/o.err); load $(cut -d' ' -f1 /proc/loadavg); $same"
    done
done
date

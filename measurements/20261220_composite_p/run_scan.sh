#!/bin/sh
# CPU only. Classifies a uniform sample of each job's raw hits and all 1,000 of its e0
# shortlist. Stride is chosen per job for about 100,000 sampled hits.
cd /home/kylea/msieve-polyselect || exit 1
out=build/composite_p
mkdir -p "$out"
for d in runs/dec17/c159-* runs/dec17/c177-* runs/dec17/c189-* runs/dec17/c193-* runs/dec17/c197-*; do
    [ -d "$d" ] || continue
    job=$(basename "$d" | cut -d- -f1)
    n=$(grep -c "^Y1:" "$d/stage1/hits.ms")
    stride=$((n / 100000)); [ "$stride" -lt 1 ] && stride=1
    echo "$job: $n raw hits, stride $stride"
    nice -n 19 ./build/classify "$d/stage1/hits.ms" "$stride" 100000 \
        > "$out/$job.corpus.txt" 2> "$out/$job.corpus.err"
    nice -n 19 ./build/classify "$d/pipeline/top_input.ms" 1 \
        > "$out/$job.top.txt" 2> "$out/$job.top.err"
    echo "  corpus $(grep -c . "$out/$job.corpus.err") top $(tail -1 "$out/$job.top.err")"
done
echo ALLDONE

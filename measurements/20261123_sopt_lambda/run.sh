#!/bin/sh
# Rebuild everything in README.md here: CPU only (sopt -cpu at effort 0, nice 19), then the
# analyses. The work files (about 37 MB) go in build/sopt_lambda.   sh run.sh   (from the repo root)
set -e
M=measurements/20261123_sopt_lambda
W=build/sopt_lambda
mkdir -p $W
# every 100th hit of the C214 (20,750), and effort 0 on it and on the e0 best 1,000
awk -v RS= -v ORS='\n\n' 'NR % 100 == 1' runs/c214/import/hits.poly > $W/c214_sample.poly
nice -n 19 build/polyselect sopt -cpu -sopteffort 0 -t 4 $W/c214_sample.poly > $W/c214_sample_e0.txt
nice -n 19 build/polyselect sopt -cpu -sopteffort 0 -t 4 runs/c214/pipeline/top_input.ms > $W/c214_top1000_e0.txt
cd runs
J="backups/c156 backups/c166 backups/c170 backups/c188 backups/c207 backups/c210 as3366_c208_union c214"
python3 ../$M/lam.py c214/pipeline/resopt_output.txt as3366_c208_union/pipeline/resopt_output.txt backups/c210/pipeline/resopt_output.txt backups/c188/pipeline/resopt_output.txt > ../$M/lam.txt
python3 ../$M/lam2.py ../$W/c214_top1000_e0.txt c214/pipeline/resopt_output.txt ../$W/c214_sample_e0.txt > ../$M/lam2.txt
nice -n 19 python3 ../$M/lam3.py c214/pipeline/resopt_output.txt ../$W/c214_sample_e0.txt > ../$M/lam3.txt
nice -n 19 python3 ../$M/lam4.py ../$W/c214_sample_e0.txt 8000 > ../$M/lam4.txt
python3 ../$M/lam5.py ../$W/c214_sample_e0.txt c214/pipeline/resopt_output.txt as3366_c208_union/pipeline/resopt_output.txt backups/c210/pipeline/resopt_output.txt backups/c188/pipeline/resopt_output.txt > ../$M/lam5.txt
python3 ../$M/lam6.py ../$W/c214_sample_e0.txt c214/pipeline/resopt_output.txt backups/c156/pipeline/resopt_output.txt backups/c170/pipeline/resopt_output.txt backups/c188/pipeline/resopt_output.txt backups/c207/pipeline/resopt_output.txt as3366_c208_union/pipeline/resopt_output.txt backups/c210/pipeline/resopt_output.txt > ../$M/lam6.txt
python3 ../$M/lam_win.py backups/c156 backups/c166 backups/c170 backups/c188 backups/c207 backups/c210 as3366_c208 as3366_c208_last2 c214 > ../$M/lam_win.txt
python3 ../$M/lam_ropt.py $J > ../$M/lam_ropt.txt
python3 ../$M/lam_sign.py backups/c207 as3366_c208_union backups/c210 c214 > ../$M/lam_sign.txt
python3 ../$M/skewmodel.py c214 backups/c210 as3366_c208_union backups/c207 backups/c188 > ../$M/skewmodel.txt
python3 ../$M/skew2.py c214 backups/c210 as3366_c208_union backups/c207 backups/c188 > ../$M/skew2.txt

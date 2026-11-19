# A C214: stage 2/3 of an msieve-s stage 1 (2026-11-17)

**Input.** `~/msieve-s/msieve.dat.ms` (the user's request; written 2026-11-17 14:38,
1,062,524,751 bytes) with `~/msieve-s/worktodo.ini`.
- N is 214 digits, `2396157892...`, log10 N = 213.38.
- 2,159,081 hits, every one with that N.
- 13 leading coefficients, 360360 × 1..13, 110,148 (1441440) to 244,180 (2162160) hits
  each.
- Read only. msieve-s's outputs are not changed.

**Method.** As for AS3366's C208 (`../20261115_as3366/import.sh`, `ropt.sh`):
- `polyselect import --run-dir runs/c214 --input ~/msieve-s/msieve.dat.ms
  --sopt-threads 8`, after `tests/gpu_free.sh`, started 14:41.
- Then `ropt.sh` here. It waits for the import, two quiet GPU minutes and the GPU
  check, then runs `polyselect ropt` with the C210's job parameters, which the user
  chose for this one: `job:33,34,16.5,95000000`, lattice `17,32768` (I = 17, J = 15),
  q band 95M..555M in 7 points.
- The default funnel, 2 workers. Logs: `runs/c214.import.out`, `runs/c214.ropt.out`,
  `runs/c214.log`.
- The CPU is shared with the user's yafu (8 threads) and three `ecm -pp1` clients.

**Yardstick.** The tracker's records (`../20261115_as3366/tracker_fit.py`) put a
typical best at this size at **8.68e-16** on its scale (skewopt), the line over 150–216
digits. The local fit over the 10 nearest sizes gives 8.18e-16 (sd ×1.12).

**Import:** exit 0 at 15:06:51, after 1,562 s of wall time (`sopt_e0` 1,461 s on the
GPU). 2,074,991 of the 2,159,081 hits are unique.

**Ropt:** exit 0 at 15:38:19, after 1,763 s (started 15:08:56). 2,074,991 inputs, 312
breadth searches. All 336 refinement logs say 0 host fallbacks, and no log line
reports a cell left out.

**Winner:** murphy s0004 (declared). Window **1.769938e9**, MurphyE 1.885562e-9 under
the job's bounds. On the tracker's scale (skewopt) **7.2764e-16**, at skew 1.14e9.
- c5 2162160 (360360 × 6, the coefficient with the most hits); Res(f, g) = N.
- `runs/c214/results/best.poly`.

**Against the yardstick:**
- First pass, placing every record mid-decade: 16% below the line over 150–216 digits
  (8.68e-16) and 11% below the local fit (8.18e-16, sd ×1.12).
- **Refit on the records' own log10 N** (the user: most records are world records, often
  on numbers starting with 1; `../20261115_as3366/` has the refit and its table):
  - 15.0% below the line over 150–216 digits (8.56e-16);
  - **1.9% below the local fit (7.41e-16, 8 records, sd ×1.10), 0.2 sd**.
  - This N starts 2.396…, about twice a 1.0…–1.2… number of the same digits. At −0.063
    a decade, that alone is about 4.5% lower E.
  - The records nearest in size are mostly on high mantissas (C205 4.26…, C206 3.91…,
    C208 5.49…, C210 3.36…).
- The user's read: not bad. By the refit it is on the local line, like the other jobs
  above 200 digits (−3.5% to +8.0%).

**Funnel** (`../20261115_funnel/funnel.py`, `funnel.txt`):
- The winner's hit is e0 rank 3, seed 4, and family 4 is breadth's best.
- Depth and murphy added 1.2% over its breadth score.
- 25 of the 312 breadth searches (8%) kept the size model's full budget under the cell
  cap, and 4 of the 16 depth searches.
- 2 of the 16 deepened families gained 1% or more; the most was +5.0%.
- The 17th family's best breadth score is 0.05% below the 16th's, the last one
  deepened.
- 3 seeds came from e0 ranks 501–1000.

**Each final family's best on both scales** (`skewopt.txt`):

| family | phase | c5 | window | skewopt |
|---|---|---:|---:|---:|
| s0004 | murphy | 2162160 | 1.769938e9 | 7.2764e-16 |
| s0028 | depth | 15855840 | 1.724953e9 | 6.6148e-16 |
| s0005 | depth | 46846800 | 1.724373e9 | 6.5123e-16 |
| s0006 | depth | 45405360 | 1.713839e9 | 6.3186e-16 |
| s0002 | breadth | 125405280 | 1.693857e9 | 6.3186e-16 |
| s0001 | breadth | -54054000 | 1.692054e9 | 6.3401e-16 |
| s0018 | depth | 112432320 | 1.691862e9 | 6.3427e-16 |

- The winner leads on both scales: by 2.6% in the window and 10% on skewopt.
- The c5 column is the final polynomial's. Effort-50 sopt can change it.
- Model ranking only; no test sieving.

**Disk:** `runs/c214/import/e0.txt` (2.5 GB, the effort-0 sopt of every hit) was
deleted at the user's word. `polyselect import` rebuilds it from the kept `hits.poly` in
about 25 min of GPU. `runs/c214` is now 1.2 GB.

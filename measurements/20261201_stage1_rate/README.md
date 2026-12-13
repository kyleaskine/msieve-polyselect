# Stage 1 speed by p range and GPU (2026-12-01)

**Why.** For each job since November 25 I projected stage 1's time before it started:
- the special-q roots per coefficient from `../20261115_as3366/qroots.cpp`;
- a roots-per-second rate taken as K / (p range width), with one K per GPU;
- the hit target divided by an expected yield of polynomials per root.

`STANDALONE_PLAN.md` ("Command-line usability", "Stage 1 time") now quotes those K values for
anyone sizing a job. The code review of December 1 asked for the measurement behind them.
This collects it.

**Method.**
- `krate.py` reads every `runs/*/logs/stage1.log` and writes `krate.tsv`, one row per logged
  coefficient. For each one it records:
  - the p range width (`other` max − min in the coefficient's line);
  - roots per second (the coefficient's q roots over its seconds);
  - K = roots per second × width;
  - polynomials per root.
- It leaves out coefficients under 60 s: startup dominates those.
- All the local rows are the RTX 5070, nice 19, with the GPU otherwise idle.
  - The CPU often carried the user's sievers. AS1632's last coefficient also ran beside an
    msieve matrix build (`-t 12`); its K didn't drop.
  - The C208 band ran on 2026-11-20 to 24, the rest from 2026-11-25 to 30.
- The other GPUs' runs were on rented boxes. Their logs stayed there, so their numbers
  come from what the user pasted. Each source is named below.

**Results, RTX 5070** (`krate.tsv`, 92 coefficients):

| job | p width | K (×1e11), median and range | polys per root |
|---|---:|---:|---:|
| C148 (AS33733380, both runs) | 0.36–0.49M | 0.70 (0.57–0.73) | 3.9–4.4e-3 |
| C151 (AS3373380) | 0.49–0.57M | 0.74 (0.71–0.77) | 3.4–4.1e-3 |
| C157 (AS3270, both arms) | 0.74–0.99M | 0.80 (0.73–0.84) | 3.0–4.0e-3 |
| C158 (AS1464, both arms) | 0.83–1.08M | 0.85 (0.83–0.89) | 2.9–3.4e-3 |
| C167 (AS9336) | 1.70–2.57M | 0.97 (0.92–1.07) | 2.1–2.7e-3 |
| C177 (AS276, `polyselect N`; added 2026-12-03) | 2.57–3.49M | 1.08 (1.01–1.12) | 1.96–2.34e-3 |
| C178 (AS2664) | 2.88–3.86M | 1.10 (1.06–1.15) | 1.9–2.3e-3 |
| C182 (AS1632) | 3.94–5.00M | 1.16 (1.11–1.20) | 1.75–1.9e-3 |
| C185 (AS2484) | 5.35–6.63M | 1.18 (1.15–1.23) | 1.6–1.85e-3 |
| C193 (AS1134, q to 2^33) | 7.09–8.53M | 1.11 (1.09–1.14) | 1.5–1.65e-3 |
| C208 (AS3366, the 2^32–2^33 band) | 20.4–22.3M | 1.05 (0.98–1.07) | 1.14–1.25e-3 |
| C217 (AS4788 at 6126120 = 360360·17, q to 2^33; added 2026-12-03) | 47.6M | 1.09 | 1.05e-3 |
| C217 (AS4788 at 332640, 277200, 554400, q to 2^33; added 2026-12-07) | 52.4–53.9M | 1.01 (0.995–1.08) | 1.02–1.14e-3 |

**Results, other GPUs:**

| GPU | job | p width | K (×1e11) | source |
|---|---|---:|---:|---|
| RTX 5080 | C204, 360360–1081080 to 2^33 | 14.4–15.1M | 1.755–1.764 | the box's stage1.log lines, pasted 2026-11-25 (1.27–1.31e-3 polys per root) |
| RTX 5080 (a second box) | AS1734 C172, all 13 coefficients (2520–35280) to their bounds | 2.46–3.50M | 1.448–1.581 (median 1.52) | the box's stage1.log lines, pasted 2026-12-02 (2.1–2.3e-3 polys per root; stage 1 1.82 h, run 2.24 h) |
| RTX 5080 (the second box) | AS4788 C217, 360360–1801800 to 2^33 | 50.0–53.4M | 1.498–1.588 (median 1.56) | the box's stage1.log, copied 2026-12-07 to `runs/as4788/logs/` (in `krate.tsv`; 1.06–1.16e-3 polys per root; stage 1 119.2 h) |
| RTX 5080 | C214, 2^32–2^33 band | 39M at 360360 | about 1.6–1.7 | 4,165–4,305 roots/s, `../20261117_c214/` (1.16e-3 per root) |
| RTX 4080 SUPER (sm_89) | AS3432 C194, 138600–554400 to 2^33 | 7.39–8.89M | 1.224–1.261 (median 1.24) | the box's stage1.log lines, pasted 2026-12-01 (1.50–1.59e-3 polys per root; stage 1 21.8 h, run 22.8 h) |
| RTX 5070 Ti Laptop GPU (the user's laptop) | AS564 C205, 360360–2162160 to 2^33 (`polyselect N`) | 15.6–16.8M | 0.867–0.916 (median 0.905) | the terminal's lines, pasted 2026-12-07 (the run directory was lost: each coefficient's time from its end-time stamps, its roots from the root counter; 1.23–1.34e-3 polys per root; stage 1 84.1 h, run 85.2 h) |
| RTX 5070 Ti | AS2982 C196, 138600–554400 to 2^33 | 7.96–9.58M | 1.388–1.447 (median 1.43) | the box's stage1.log lines, pasted 2026-12-02 (1.50–1.57e-3 polys per root; stage 1 19.3 h, run 19.9 h) |
| RTX 5070 Ti Laptop GPU (the user's laptop; added 2026-12-11) | C167, 2520–57960 to their bounds | 1.65–2.50M | 0.69–0.82 (median 0.72) | `krate.py` run on the laptop over its `build/runs/` (2.25–2.69e-3 polys per root; stage 1 2.25 h, run 2.81 h) |
| RTX 5070 Ti Laptop GPU | C181, 27720–194040 to their bounds | 3.65–4.73M | 0.80–0.87 (median 0.85) | as above (1.79–1.99e-3; stage 1 9.03 h, run 9.87 h) |
| RTX 5070 Ti Laptop GPU | AS18528 C203, 360360–2882880 to 2^33 | 12.8–13.9M | 0.87–0.91 (median 0.90) | as above (1.28–1.38e-3; stage 1 70.6 h, run 71.8 h) |

**What it means.**
- **K is roughly constant only from about C175 up.**
  - On the 5070 it stays at about 1.05–1.2e11 for p ranges 3M to 48M wide (C177 to the C217),
    and about 1.0–1.08e11 at 52–54M (AS4788's 332640 at 1.08e11, then 277200 and 554400 at
    0.995–1.01e11 over the weekend of 12-05; whether that 8% was the width or the machine
    is not known).
  - Below that it falls: about 1.0e11 at C167, 0.8–0.85e11 at C157–C158 and 0.7e11 at C148.
  - So a root costs a fixed amount on top of its share of the p range, and narrow ranges feel
    the fixed part. On small jobs, project with the K measured at that size, not 1.1e11.
- **Against the 5070 at similar widths:**
  - the RTX 5080 is about 1.6× on wide ranges (1.76e11 at 15M, where the 5070 is near
    1.08e11) and about 1.45–1.5× on narrow ones (a second 5080's 1.52e11 at 2.5–3.5M, where
    the 5070 is about 1.0–1.05e11), and that second 5080 is about 1.5× at 50–54M (1.56e11
    on AS4788, where the 5070 ran 1.0–1.08e11). A faster GPU gains less where the fixed cost per root
    weighs more;
  - the 4080 SUPER 1.12× (1.24e11 against AS1134's 1.11e11 at the same 7–9M widths);
  - the 5070 Ti 1.29× (1.43e11 against AS1134's 1.11e11 at 7–9.6M widths), about 1.15× the
    4080 SUPER at the same widths.
  - the 5070 Ti Laptop GPU about 0.85× on wide ranges (0.905e11 at 15.6–16.8M on AS564 and
    0.90e11 at 12.8–13.9M on AS18528, where the 5070 runs about 1.05–1.1e11) and about 0.75×
    on narrow ones (0.72e11 at C167's 1.7–2.5M against AS9336's 0.97e11, 0.85e11 at C181's
    3.7–4.7M against AS1632's 1.16e11; added 2026-12-11), so about 0.63× the desktop 5070 Ti.
    Its limit is 115 W against the desktop 5070's 250 W (208 W drawn in stage 1,
    2026-11-09), so at those limits it does about 1.6–1.85× the stage 1 work per watt; its
    own draw during these runs wasn't recorded.
  - Those remote figures rest on one job per box, each from its stage1.log lines.
- **Polynomials per root fall with size,** from about 4e-3 at C148 to 1.5–1.65e-3 at C193
  and 1.15–1.3e-3 at C204–C214. Within a job they vary by about ±10% from coefficient to
  coefficient, and the 420-only arms at depth gave the same 3.0e-3 as their controls'
  mean.
- **How good the projections were:**
  - With these K and yields, AS1134's stage 1 was projected at 20.2 h against 19.9 h,
    AS1632's at 6.9 h against 6.6 h, and AS2484's at 10.8 h against 10.0 h. Their root
    counts matched `qroots` exactly.
  - AS9336's projection, 2.4 h against 1.7 h, used the C166 run's 44,000 roots/s instead of
    a K. The table shows why it ran faster: about 52,000 roots/s at its width.
- **A coefficient's first minutes can mislead.** Its small special-q run at another rate, so
  a projection should rest on a whole coefficient's line, as the remote figures above will
  once their logs come back.

**A new box's rate before a job:** `tools/bench_box.sh` (`../20261212_bench_box/`) times
three fixed windows against the 5070. A window runs at its whole coefficient's rate (within
1% on the second 5080 box against AS1734 and AS4788, and 0.7% on the 5070 against AS1734's
whole 2520 run back to back), so a box's window K projects its jobs directly. The 5070's
rows here read about 6% below its windows because they ran at nice 19 beside the user's
sievers: under a load of about 16 a nice-19 window ran 7% slow (2026-12-12). So the ratios
between GPUs above are about 5% high against the 5070 on a free CPU, while its K values
here stay right for local jobs run the same way.

**Files.** `krate.py`, `krate.tsv`, and `remote_stage1_lines.txt` (the rented boxes' lines). The run logs it reads are in git-ignored `runs/`, so the
table keeps their numbers.

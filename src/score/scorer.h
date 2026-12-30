/* The production scorer: msieve-s stage23_bench/tools/cado_murphy.cpp's default mode
 * (MurphyE at its best skew on a fixed grid) and its -lattice mode (expected relations
 * per special-q over the region a lattice siever covers, summed over a q band), with
 * murphy_search.h. The pipeline's score steps (breadth, depth, final skew proposals,
 * final validation) all run one of these two. -trans, -refine and -selftest stay in
 * msieve-s.
 *
 * Rounding: cado_murphy is built with -O2 -ffp-contract=off and no -march=native, so
 * its own code is unfused apart from the explicit fma() of the homogeneous evaluation.
 * Its MurphyE integral is src/score/murphy.h's with Angles::cos_sin. The lattice norm
 * uses its own unfused Horner.
 *
 * Copyright the msieve-s authors; MurphyE's loop and rho from CADO-NFS. LGPL-2.1+.
 */
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <functional>
#include <vector>

#include "core/poly.h"

namespace ps {

struct ScoreContext {
    double Bf = 1e7, Bg = 5e6, area = 1e16; /* CADO's defaults */
    int K = 1000;                           /* sample angles (CADO's MURPHY_K) */
};

struct LatticeModel {
    int logI = 0; /* 0: off */
    long J = 0;
    std::vector<double> q; /* evaluation points, increasing */
    int nlat = 32, npts = 2048, sqside = 1;
    uint64_t seed = 0;
};

struct ScoreOptions {
    ScoreContext C;
    int Keval = -1; /* -1: same as C.K */
    LatticeModel L;
    bool useskew = false;
    int threads = 8;
    /* Completed rows and the leading finite score so far (zero until one exists).
       Serialized across workers. The callback must not throw. */
    std::function<void(size_t, double)> progress;
};

/* MurphyE at skew with alpha given (murphy_search.h's murphy_at) */
double murphy_at(const DPoly &f, const DPoly &g, double skew, double alpha_f, double alpha_g,
                 const ScoreContext &C);

/* best skew on the fixed grid 2^(j/32) around |c0/cd|^(1/d), refined by 2^(k/256)
 * around the best two; returns E and sets skew (NaN if no start skew exists) */
double best_skew(const DPoly &f, const DPoly &g, double alpha_f, double alpha_g,
                 const ScoreContext &C, double &skew);

/* the band score at skew; rel receives rel(q) at each q point */
double lattice_band(const DPoly &f, const DPoly &g, double alpha_f, double alpha_g, double skew,
                    const LatticeModel &L, const ScoreContext &C, std::vector<double> *rel);

struct ScoreResult {
    size_t no_skew = 0;  /* useskew but no valid skew line: the best skew was used */
    size_t nan_rows = 0; /* rows whose score or skew is NaN (no start skew found) */
    /* per-polynomial failures ("index: message"); nothing is printed if any */
    std::vector<std::string> errors;
};

/* Score every polynomial and, when out is non-null, print one line each in input order,
 * exactly as cado_murphy does:
 *   index  MurphyE  skew  0  Y0  c0                 (default)
 *   index  band  skew  MurphyE  rel(q_1) ...        (lattice)
 * If any polynomial fails (for instance not square-free), nothing is printed and the
 * failures are returned. */
ScoreResult score_polys(const std::vector<PolyPair> &polys, const ScoreOptions &o, FILE *out);

} // namespace ps

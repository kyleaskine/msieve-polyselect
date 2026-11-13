/* polyselect score: the production modes of msieve-s's cado_murphy, with its option
 * names, so the reference pipeline's recorded command lines run unchanged:
 *
 *   polyselect score [-Bf X] [-Bg Y] [-area Z] [-K N] [-Keval N] [-t THREADS] [-useskew]
 *                    [-lattice LOGI,J (-qband QMIN,QMAX,NQ | -qpoints Q1,Q2,...)
 *                     [-nlat M] [-npts P] [-sqside 1|0] [-latseed S]] [FILE]
 *
 * Output is cado_murphy's, byte for byte (src/score/scorer.h). */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

#include "driver/commands.h"
#include "driver/score_args.h"
#include "score/scorer.h"

namespace ps {

bool parse_score_args(int argc, char **argv, ScoreOptions &o, const char *&path, std::string &err)
{
    o = ScoreOptions();
    path = nullptr;
    for (int i = 1; i < argc; i++) {
        const bool has = i + 1 < argc;
        if (!strcmp(argv[i], "-Bf") && has)
            o.C.Bf = atof(argv[++i]);
        else if (!strcmp(argv[i], "-Bg") && has)
            o.C.Bg = atof(argv[++i]);
        else if (!strcmp(argv[i], "-area") && has)
            o.C.area = atof(argv[++i]);
        else if (!strcmp(argv[i], "-K") && has)
            o.C.K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-Keval") && has)
            o.Keval = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && has)
            o.threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-useskew"))
            o.useskew = true;
        else if (!strcmp(argv[i], "-latseed") && has)
            o.L.seed = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "-lattice") && has) {
            if (sscanf(argv[++i], "%d,%ld", &o.L.logI, &o.L.J) != 2)
                o.L.logI = -1;
        } else if (!strcmp(argv[i], "-qband") && has) {
            double q0, q1;
            int nq;
            if (sscanf(argv[++i], "%lf,%lf,%d", &q0, &q1, &nq) == 3 && nq >= 2 && q1 > q0)
                for (int k = 0; k < nq; k++)
                    o.L.q.push_back(floor(q0 + (q1 - q0) * k / (nq - 1)));
            else
                o.L.q.assign(1, -1.0);
        } else if (!strcmp(argv[i], "-qpoints") && has) {
            for (char *t = strtok(argv[++i], ","); t; t = strtok(nullptr, ","))
                o.L.q.push_back(floor(atof(t)));
        } else if (!strcmp(argv[i], "-nlat") && has)
            o.L.nlat = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-npts") && has)
            o.L.npts = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-sqside") && has)
            o.L.sqside = atoi(argv[++i]);
        else if (argv[i][0] != '-' && !path)
            path = argv[i];
        else {
            err = std::string("bad argument '") + argv[i] + "'";
            return false;
        }
    }
    if (o.Keval == -1)
        o.Keval = o.C.K;
    if (!std::isfinite(o.C.Bf) || !std::isfinite(o.C.Bg) || !std::isfinite(o.C.area) ||
        o.C.Bf <= 1 || o.C.Bg <= 1 || o.C.area <= 0 || o.threads < 1 || o.C.K < 1 || o.Keval < 1) {
        err = "need Bf, Bg > 1, area > 0, threads >= 1, K and Keval >= 1";
        return false;
    }
    if (o.L.logI != 0) {
        bool ok = o.L.logI >= 2 && o.L.logI <= 30 && o.L.J >= 1 && !o.L.q.empty() &&
                  o.L.nlat >= 1 && o.L.npts >= 1 && (o.L.sqside == 0 || o.L.sqside == 1);
        for (size_t k = 0; k < o.L.q.size(); k++)
            ok = ok && o.L.q[k] >= 3 && o.L.q[k] <= 0x1p52 && (k == 0 || o.L.q[k] > o.L.q[k - 1]);
        if (!ok) {
            err = "-lattice needs LOGI in [2, 30], J >= 1, increasing q points in [3, 2^52] (-qband "
                  "QMIN,QMAX,NQ with NQ >= 2, or -qpoints), -nlat/-npts >= 1 and -sqside 0 or 1";
            return false;
        }
    } else if (!o.L.q.empty()) {
        err = "-qband and -qpoints need -lattice";
        return false;
    }
    return true;
}

int cmd_score(int argc, char **argv)
{
    ScoreOptions o;
    const char *path = nullptr;
    std::string err;
    if (!parse_score_args(argc, argv, o, path, err)) {
        fprintf(stderr,
                "polyselect score: %s\n"
                "usage: polyselect score [-Bf X] [-Bg Y] [-area Z] [-K N] [-Keval N] [-t THREADS]"
                " [-useskew]\n"
                "       [-lattice LOGI,J (-qband QMIN,QMAX,NQ | -qpoints Q1,Q2,...) [-nlat M]"
                " [-npts P] [-sqside 1|0] [-latseed S]] [FILE]\n",
                err.c_str());
        return 2;
    }

    std::ifstream file;
    if (path) {
        file.open(path);
        if (!file) {
            perror(path);
            return 1;
        }
    }
    std::istream &in = path ? static_cast<std::istream &>(file) : std::cin;
    std::vector<PolyPair> polys;
    PolyPair p;
    int r;
    /* cado_murphy reads with CADO's cado_poly_set_plist */
    while ((r = read_poly_block(in, p, err, ReadMode::Cado)) > 0)
        polys.push_back(p);
    if (r < 0) {
        fprintf(stderr, "polyselect score: bad polynomial block after %zu polynomials: %s\n",
                polys.size(), err.c_str());
        return 1;
    }
    const ScoreResult res = score_polys(polys, o, stdout);
    if (!res.errors.empty()) {
        fprintf(stderr, "polyselect score: %zu of %zu polynomials failed, nothing written:\n",
                res.errors.size(), polys.size());
        for (const std::string &e : res.errors)
            fprintf(stderr, "  polynomial %s\n", e.c_str());
        return 1;
    }
    if (res.no_skew)
        fprintf(stderr,
                "polyselect score: -useskew: %zu of %zu polynomials have no valid skew line;"
                " MurphyE's best skew was used for them\n",
                res.no_skew, polys.size());
    if (res.nan_rows)
        fprintf(stderr,
                "polyselect score: %zu of %zu rows are NaN (no start skew found), as cado_murphy"
                " would print them\n",
                res.nan_rows, polys.size());
    return 0;
}

} // namespace ps

/* polyselect sopt: size optimization of a polynomial file in CADO's output format
 * (src/sopt/sopt_output.h). Recovered rotation candidates are enabled by default:
 *
 *   polyselect sopt [-sopteffort E] [-t THREADS] [-batch N] [-rawstats] [--stock-sopt]
 *                   [-exact | -cpu | [-gpu] [-dev N] [-slice SECONDS] [-scratch FRACTION]]
 *                   (-inputpolys FILE | FILE)
 *
 * By default each batch runs the fixed-width port on the GPU (src/sopt/sopt_gpu.h, as
 * msieve-s s23_sopt). If the GPU is unavailable (no device, too little free VRAM) it
 * says so on stderr and uses the CPU port; if the device's log differs from the host's
 * it stops with exit status 2, since that needs fixing (-cpu still works). -cpu runs the
 * port on CPU threads (src/sopt/sopt_batch.h, as s23_sopt -cpu). Every polynomial the
 * port flags or can't take is redone on the exact host path (src/sopt/sopt_exact.h) and
 * reported on stderr; -exact uses the exact path for everything. --stock-sopt selects
 * CADO's rotation candidates on each path. The gates check stock results against CADO
 * and changes from root recovery against GMP (tests/gate_sopt.sh).
 *
 * Input is read with CADO's reader semantics and processed in batches of N (default
 * 4096, fewer if the GPU's memory is short), printed in input order, so memory stays
 * bounded and a later failure keeps everything already written. On the GPU path the
 * stats and printing of one batch (most of the host's work) run on their own thread
 * and -t threads while the GPU optimizes the next. A malformed block, or a polynomial
 * the optimization can't take, stops the run after the polynomials before it, with an
 * error and exit status 1; a CUDA failure during a batch stops it after the batches
 * before it, and a failed write stops it, with exit status 2. The first line records
 * the implementation and candidate mode. The batch loop is src/driver/sopt_run.h,
 * which the pipeline's sopt steps share. */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>

#include "driver/commands.h"
#include "driver/sopt_run.h"

namespace ps {

int cmd_sopt(int argc, char **argv)
{
    SoptRunOptions o;
    const char *path = nullptr;
    for (int i = 1; i < argc; i++) {
        const bool has = i + 1 < argc;
        if (!strcmp(argv[i], "-sopteffort") && has)
            o.effort = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && has)
            o.threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-batch") && has)
            o.batch = (size_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "-rawstats"))
            o.raw_stats = true;
        else if (!strcmp(argv[i], "--stock-sopt"))
            o.recover_roots = false;
        else if (!strcmp(argv[i], "-exact"))
            o.exact = true;
        else if (!strcmp(argv[i], "-cpu"))
            o.cpu = true;
        else if (!strcmp(argv[i], "-gpu"))
            ; /* the default, accepted for scripts written before it was */
        else if (!strcmp(argv[i], "-dev") && has)
            o.gpu.dev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-slice") && has)
            o.gpu.slice = atof(argv[++i]);
        else if (!strcmp(argv[i], "-scratch") && has)
            o.gpu.scratch_frac = atof(argv[++i]);
        else if (!strcmp(argv[i], "-inputpolys") && has && !path)
            path = argv[++i];
        else if (argv[i][0] != '-' && !path)
            path = argv[i];
        else {
            fprintf(stderr,
                    "polyselect sopt: bad argument '%s'\n"
                    "usage: polyselect sopt [-sopteffort E] [-t THREADS] [-batch N] [-rawstats] [--stock-sopt]"
                    "\n                       [-exact | -cpu | [-gpu] [-dev N] [-slice S] [-scratch F]] (-inputpolys FILE | FILE)\n",
                    argv[i]);
            return 2;
        }
    }
    if (o.threads < 1 || o.batch < 1 || o.effort > 1000 || (o.exact && o.cpu) || o.gpu.dev < 0 || o.gpu.slice <= 0 ||
        o.gpu.scratch_frac <= 0 || o.gpu.scratch_frac > 0.9) {
        fprintf(stderr, "polyselect sopt: need threads >= 1, batch >= 1, effort <= 1000, dev >= 0, slice > 0,"
                        " 0 < scratch <= 0.9, and not both -exact and -cpu\n");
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
    return sopt_run(o, in, stdout, stderr);
}

} // namespace ps

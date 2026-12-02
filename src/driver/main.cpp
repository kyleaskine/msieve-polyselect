// polyselect: standalone GPU polynomial selection for GNFS, degree 5.
// See STANDALONE_PLAN.md for the pipeline and the milestones.

#include <cstdio>
#include <cstring>
#include <gmp.h>

#include "driver/build_info.h"
#include "driver/commands.h"
#include "driver/device_info.h"
#include "source_hash.h"

const char *ps::source_hash()
{
    return POLYSELECT_SOURCE_SHA256;
}

namespace {

int cmd_version(int, char **)
{
    printf("polyselect source %s\n", POLYSELECT_SOURCE_SHA256);
    printf("build %s\n", POLYSELECT_BUILD_ID);
    printf("host compiler gcc %s\n", __VERSION__);
    printf("gmp %s\n", gmp_version);
    print_device_info(stdout);
    return 0;
}

struct Command {
    const char *name;
    const char *help;
    int (*run)(int argc, char **argv); // nullptr: not implemented yet
};

const Command commands[] = {
    {"run", "N to best.poly: stage 1, the e0 stream beside it, then root optimization (canonical-v1)", ps::cmd_run},
    {"stage1", "GPU stage 1 (msieve's, with the Gerbicz engine) into a run directory", ps::cmd_stage1},
    {"import", "take an existing .ms or CADO raw file into a run directory and rank it", ps::cmd_import},
    {"ropt", "an imported run through to best.poly", ps::cmd_ropt},
    {"annotate", "write best.poly's msieve-style comment into a run exported before it had one", ps::cmd_annotate},
    {"ropt-search", "root optimization of one seed or a batch (s23_ropt's search mode)", ps::cmd_ropt_search},
    {"sopt", "CADO-compatible size optimization of a polynomial file", ps::cmd_sopt},
    {"score", "MurphyE or lattice band score of a polynomial file (cado_murphy's modes)", ps::cmd_score},
    {"version", "print the source hash, build flags and devices", cmd_version},
};

void usage(FILE *out)
{
    fprintf(out, "usage: polyselect N [--defaults FILE] [--run-dir DIR] [run options]\n"
                 "       polyselect N --show-settings\n"
                 "       polyselect <command> [options]\n\n"
                 "N selects a polynomial and writes it to stdout. Repeat to resume.\n\ncommands:\n");
    for (const Command &c : commands)
        fprintf(out, "  %-8s %s%s\n", c.name, c.help, c.run ? "" : " (not implemented yet)");
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
        usage(argc < 2 ? stderr : stdout);
        return argc < 2 ? 2 : 0;
    }
    if (*argv[1] && argv[1][strspn(argv[1], "0123456789")] == '\0')
        return ps::cmd_number(argc - 1, argv + 1);
    for (const Command &c : commands) {
        if (strcmp(argv[1], c.name))
            continue;
        if (!c.run) {
            fprintf(stderr, "polyselect %s: not implemented yet\n", c.name);
            return 2;
        }
        return c.run(argc - 1, argv + 1);
    }
    fprintf(stderr, "polyselect: unknown command '%s'\n\n", argv[1]);
    usage(stderr);
    return 2;
}

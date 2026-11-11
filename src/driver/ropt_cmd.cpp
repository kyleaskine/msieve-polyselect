/* polyselect ropt-search: root optimization of one seed (src/ropt/ropt.h), msieve-s
 * s23_ropt's search mode, or of many seeds in one process:
 *
 *   polyselect ropt-search -poly FILE [options] [-cpu] [-dev N]
 *   polyselect ropt-search -batch MANIFEST [-cpu] [-dev N]
 *
 * Options as s23_ropt's (-budget, -maxcells, -aw, -rerank, -top, -refine, -maxlines,
 * -umax, -launch, -k, -seg, -t, -out, -pool-out, -pool-in, -murphy with -Bf -Bg -area
 * -murphy-points -murphy-eval-points -maxeval, -murphy-check); -search, -refine-gpu and
 * -murphy-gpu are accepted and ignored. Everything runs on the GPU unless -cpu is given
 * or the GPU is unavailable (then on the CPU, said on stderr); a device whose log differs
 * from the host's stops the run (exit 2). The sieve and refinement give the same results
 * on either; MurphyE differs in the last bits.
 *
 * A manifest is a line "POLYSELECT_ROPT_BATCH 1", then one job per line: its arguments,
 * tab-separated (blank lines and lines starting with '#' are skipped; an empty argument
 * or a NUL byte is an error). Every job is checked before the first one runs: each needs
 * -out, no output may be an input or another job's output, and -murphy-check needs the
 * GPU. The jobs then run in order on one GPU session, each as a fresh process would. The
 * batch stops at the first job that fails, keeping what earlier jobs wrote. Exit status:
 * the failed job's (1 or 2, see ropt.h), else 0. */
#include <sys/stat.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "driver/commands.h"
#include "ropt/ropt.h"
#include "ropt/ropt_gpu.h"

namespace ps {

namespace {

struct Job {
    std::vector<std::string> args;
    ropt::RoptOptions o;
};

/* the arguments of a manifest line, split at tabs */
bool split_tabs(const std::string &line, std::vector<std::string> &args)
{
    size_t begin = 0;
    for (;;) {
        const size_t end = line.find('\t', begin);
        std::string arg = line.substr(begin, end == std::string::npos ? end : end - begin);
        if (arg.empty() || arg.find('\0') != std::string::npos)
            return false;
        args.push_back(std::move(arg));
        if (end == std::string::npos)
            return true;
        begin = end + 1;
    }
}

bool parse_job(std::vector<std::string> &args, ropt::RoptOptions &o, bool &cpu, int &dev, std::string &err)
{
    std::vector<char *> argv;
    for (auto &s : args)
        argv.push_back(&s[0]);
    argv.push_back(nullptr);
    return ropt::parse_ropt_args((int)args.size(), argv.data(), o, cpu, dev, err);
}

/* no output is an input or another output (paths resolved, hard links compared) */
bool check_paths(const std::vector<Job> &jobs, const std::string &manifest, std::string &err)
{
    using FileId = std::pair<dev_t, ino_t>;
    std::set<std::string> reads, writes;
    std::set<FileId> read_ids, write_ids;
    auto name = [](const std::string &p) { return std::filesystem::weakly_canonical(p).string(); };
    auto add_read = [&](const std::string &p) {
        reads.insert(name(p));
        struct stat s;
        if (!stat(p.c_str(), &s))
            read_ids.emplace(s.st_dev, s.st_ino);
    };
    try {
        if (!manifest.empty())
            add_read(manifest);
        for (const Job &j : jobs) {
            add_read(j.o.poly);
            if (!j.o.pool_in.empty())
                add_read(j.o.pool_in);
        }
        for (const Job &j : jobs)
            for (const std::string *f : {&j.o.out, &j.o.pool_out}) {
                if (f->empty())
                    continue;
                const std::string path = name(*f);
                struct stat s;
                const bool exists = !stat(f->c_str(), &s);
                const FileId id = exists ? FileId{s.st_dev, s.st_ino} : FileId{};
                if (reads.count(path) || !writes.insert(path).second ||
                    (exists && (S_ISDIR(s.st_mode) || read_ids.count(id) || !write_ids.insert(id).second))) {
                    err = "output aliases an input or another output: " + *f;
                    return false;
                }
            }
    } catch (const std::filesystem::filesystem_error &e) {
        err = std::string("invalid path: ") + e.what();
        return false;
    }
    return true;
}

} // namespace

int cmd_ropt_search(int argc, char **argv)
{
    bool cpu = false;
    int dev = 0;
    std::string manifest, err;
    std::vector<Job> jobs;
    if (argc >= 3 && !strcmp(argv[1], "-batch")) {
        manifest = argv[2];
        for (int i = 3; i < argc; i++) {
            if (!strcmp(argv[i], "-cpu"))
                cpu = true;
            else if (!strcmp(argv[i], "-dev") && i + 1 < argc)
                dev = atoi(argv[++i]);
            else {
                fprintf(stderr, "polyselect ropt-search: after -batch MANIFEST only -cpu and -dev N\n");
                return 2;
            }
        }
        std::ifstream in(manifest);
        std::string line;
        if (!std::getline(in, line) || line != "POLYSELECT_ROPT_BATCH 1") {
            fprintf(stderr, "polyselect ropt-search: %s: need a manifest starting \"POLYSELECT_ROPT_BATCH 1\"\n",
                    manifest.c_str());
            return 2;
        }
        size_t lineno = 1;
        while (std::getline(in, line)) {
            ++lineno;
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            if (line.empty() || line[0] == '#')
                continue;
            Job j;
            j.args.push_back("ropt-search");
            bool job_cpu = cpu;
            int job_dev = dev;
            if (!split_tabs(line, j.args))
                err = "empty argument or NUL byte";
            else if (!parse_job(j.args, j.o, job_cpu, job_dev, err))
                ; /* err says why */
            else if (job_cpu != cpu || job_dev != dev)
                err = "-cpu or -dev unlike the batch's";
            else if (j.o.out.empty())
                err = "each batch job needs -out";
            if (!err.empty()) {
                fprintf(stderr, "polyselect ropt-search: %s line %zu: %s; no jobs started\n", manifest.c_str(), lineno,
                        err.c_str());
                return 2;
            }
            jobs.push_back(std::move(j));
        }
        if (in.bad() || jobs.empty()) {
            fprintf(stderr, "polyselect ropt-search: %s: no jobs\n", manifest.c_str());
            return 2;
        }
    } else {
        Job j;
        for (int i = 0; i < argc; i++)
            j.args.push_back(argv[i]);
        if (!parse_job(j.args, j.o, cpu, dev, err)) {
            fprintf(stderr, "polyselect ropt-search: %s\nusage: see src/driver/ropt_cmd.cpp and src/ropt/ropt.h\n",
                    err.c_str());
            return 2;
        }
        jobs.push_back(std::move(j));
    }
    if (!check_paths(jobs, manifest, err)) {
        fprintf(stderr, "polyselect ropt-search: %s; no jobs started\n", err.c_str());
        return 2;
    }
    std::unique_ptr<ropt::RoptGpu> gpu;
    if (!cpu) {
        ropt::RoptGpuOpen opened = ropt::RoptGpu::open(dev);
        if (opened.broken) {
            fprintf(stderr, "polyselect ropt-search: %s; a toolkit or driver problem (-cpu runs on the CPU)\n",
                    opened.why.c_str());
            return 2;
        }
        gpu = std::move(opened.gpu);
        if (gpu)
            printf("# polyselect ropt-search: %s, device log verified\n", gpu->name().c_str());
        else
            fprintf(stderr, "# polyselect ropt-search: GPU unusable (%s); using the CPU\n", opened.why.c_str());
    }
    if (!gpu)
        for (const Job &j : jobs)
            if (j.o.murphy_check) {
                fprintf(stderr, "polyselect ropt-search: %s: -murphy-check audits the GPU's MurphyE, and %s; no jobs "
                                "started\n",
                        j.o.poly.c_str(), cpu ? "-cpu was given" : "the GPU is unusable");
                return 2;
            }
    const bool batch = !manifest.empty();
    const auto start = std::chrono::system_clock::now();
    for (size_t j = 0; j < jobs.size(); ++j) {
        if (batch)
            printf("# batch job %zu/%zu begin\n", j + 1, jobs.size());
        fflush(stdout);
        const auto before = std::chrono::system_clock::now();
        int status;
        try {
            status = ropt::ropt_job(jobs[j].o, gpu.get(), stdout);
        } catch (const std::exception &e) {
            fprintf(stderr, "polyselect ropt-search: %s: %s\n", jobs[j].o.poly.c_str(), e.what());
            status = 2;
        }
        fflush(stdout);
        if (batch)
            printf("# batch job %zu status %d, %.3f s wall\n", j + 1, status,
                   std::chrono::duration<double>(std::chrono::system_clock::now() - before).count());
        if (status) {
            if (batch)
                fprintf(stderr, "polyselect ropt-search: batch stopped at job %zu; earlier outputs kept\n", j + 1);
            return status;
        }
    }
    if (batch)
        printf("# batch: %zu jobs, %.3f s wall\n", jobs.size(),
               std::chrono::duration<double>(std::chrono::system_clock::now() - start).count());
    return 0;
}

} // namespace ps

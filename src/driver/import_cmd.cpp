/* polyselect import: take stage 1's raw polynomials into a run directory and rank them,
 * the reference driver's `preprocess` (msieve-s scripts/gpu_pipeline.py), under the
 * legacy-v1 ordering policy unless --policy canonical-v1 (or the run's own) says
 * otherwise:
 *
 *   polyselect import --run-dir DIR [--input FILE] [--policy P] [--sopt-threads N] [--dev N]
 *                     [--slice SECONDS] [--cpu] [--stock-sopt] [--allow-other-build]
 *
 * Steps, each checkpointed (src/driver/rundir.h):
 *   raw       FILE (msieve -nps output or CADO raw polynomials) read up to its size when
 *             first opened, hashed as read; every polynomial validated (complete degree
 *             5, one n, n | Res(f, g)), duplicates dropped by their CADO text, the first
 *             kept, in input order: import/hits.poly, import/raw.json. The texts are
 *             told apart by their SHA-256 (32 bytes each, where the reference kept them
 *             in sqlite), so memory stays near 100 MB per million unique polynomials.
 *             The input's identity (path, size, sha256) is import/source.json; a resume
 *             rereads that many bytes and stops if they changed.
 *   sopt_e0   size optimization at effort 0 of every polynomial, on the GPU (--cpu: the
 *             CPU port): import/e0.txt, the pairs in s23_sopt's format
 *   index_e0  every pair checked, then ranked by exp_E as printed (%.2f), ties in input
 *             order (canonical-v1: by the raw polynomial's CADO text, bytewise):
 *             import/e0_rank.txt (one input number per line, best first), import/e0.json
 * Rerunning the command resumes; --input is needed only the first time. Exit status 0,
 * 1 for a problem with the input or the run, 2 for a GPU or I/O failure. */
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/sha256.h"
#include "driver/build_info.h"
#include "driver/commands.h"
#include "driver/pyformats.h"
#include "driver/rundir.h"
#include "driver/steps.h"

namespace ps {

namespace {

struct ImportOptions {
    std::string run_dir, input, policy;
    int sopt_threads = 8, dev = 0;
    double slice = 10;
    bool cpu = false, allow_other_build = false, stock_sopt = false;
};

void usage(FILE *f)
{
    fprintf(f, "usage: polyselect import --run-dir DIR [--input FILE] [--policy legacy-v1|canonical-v1]\n"
               "                         [--sopt-threads N] [--dev N] [--slice S] [--cpu]\n"
               "                         [--stock-sopt] [--allow-other-build]\n"
               "  --stock-sopt fixes the original rotation solver for import and ropt before size optimization.\n");
}

/* the source's identity: its absolute path, the bytes read and their sha256 */
Json identity(const std::string &source, unsigned long long bytes, const std::string &sha)
{
    Json id = Json::object();
    id.set("source", Json::string(source));
    id.set("bytes", Json::integer((long long)bytes));
    id.set("sha256", Json::string(sha));
    return id;
}

/* raw: reads, hashes and deduplicates the input in one pass */
void step_raw(RunDir &run, const ImportOptions &o)
{
    const std::string id_file = "import/source.json";
    Json known; /* the recorded identity, if any */
    struct stat st;
    if (!stat(run.path(id_file).c_str(), &st))
        known = Json::parse(read_file(run.path(id_file)));
    std::string source;
    if (!o.input.empty()) {
        std::error_code ec;
        source = std::filesystem::absolute(o.input, ec).lexically_normal().string();
        if (ec)
            throw RunError(o.input + ": " + ec.message());
        if (!known.is_null() && known.at("source").as_string() != source)
            throw RunError("this run imported " + known.at("source").as_string() + ", not " + source +
                           "; use a new run directory");
    } else if (known.is_null())
        throw RunError("--input FILE is needed to start an import");
    else
        source = known.at("source").as_string();

    const std::vector<std::string> outputs = {"import/hits.poly", "import/raw.json"};
    if (!known.is_null() && run.done("raw", known, outputs))
        return;
    run.make_dirs("import");
    run.status("import raw");
    printf("reading %s\n", source.c_str());
    fflush(stdout);
    const double start = wall_now();

    FILE *in = fopen(source.c_str(), "rb");
    if (!in)
        throw RunError(source + ": " + strerror(errno));
    struct stat sst;
    if (fstat(fileno(in), &sst)) {
        fclose(in);
        throw RunError(source + ": " + strerror(errno));
    }
    unsigned long long bytes = (unsigned long long)sst.st_size;
    if (!known.is_null()) {
        bytes = (unsigned long long)known.at("bytes").as_int();
        if ((unsigned long long)sst.st_size < bytes) {
            fclose(in);
            throw RunError(source + " is shorter than when this run first read it; use a new run directory");
        }
    }
    const std::string tmp = run.path(RunDir::partial("import/hits.poly"));
    FILE *out = fopen(tmp.c_str(), "wb");
    if (!out) {
        fclose(in);
        throw std::runtime_error(tmp + ": " + strerror(errno));
    }
    std::unordered_set<std::array<unsigned char, 32>, DigestHash> seen;
    Mpz n;
    bool have_n = false;
    unsigned long long count = 0, kept = 0;
    bool write_failed = false;
    RawPolyReader reader(source, [&](Json &&p) {
        const Mpz pn = p.at("n").as_mpz();
        if (!have_n) {
            n = pn;
            have_n = true;
        } else if (mpz_cmp(pn.get(), n.get()) != 0)
            throw RunError("raw input contains multiple n values");
        count++;
        std::string text = cado_poly_text(p);
        Sha256 key;
        key.update(text);
        if (seen.insert(key.digest()).second) {
            text += "\n";
            write_failed = write_failed || fwrite(text.data(), 1, text.size(), out) != text.size();
            kept++;
        }
    });
    Sha256 hash;
    std::vector<char> buf(1 << 20);
    try {
        for (unsigned long long left = bytes; left;) {
            const size_t want = (size_t)std::min<unsigned long long>(left, buf.size());
            const size_t got = fread(buf.data(), 1, want, in);
            if (!got)
                throw RunError(source + ": truncated or unreadable while importing; retry with a stable input");
            hash.update(buf.data(), got);
            reader.feed(buf.data(), got);
            left -= got;
        }
        reader.finish();
    } catch (...) {
        fclose(in);
        fclose(out);
        throw;
    }
    fclose(in);
    if (fclose(out) || write_failed)
        throw std::runtime_error(tmp + ": write error");
    if (!kept)
        throw RunError("raw input contains no polynomials");
    const Json id = identity(source, bytes, hash.hex());
    if (!known.is_null() && known != id)
        throw RunError(source + " changed since this run first read it; use a new run directory");
    if (known.is_null())
        run.write_atomic(id_file, id.dump() + "\n");
    Json info = Json::object();
    info.set("n", Json::integer(n));
    info.set("input_count", Json::integer((long long)count));
    info.set("unique_count", Json::integer((long long)kept));
    run.write_partial("import/raw.json", info.dump() + "\n");
    printf("raw: %llu polynomials, %llu unique (%.1f s)\n", count, kept, wall_seconds_since(start));
    run.commit("raw", id, outputs, wall_seconds_since(start));
}

void step_sopt_e0(RunDir &run, const ImportOptions &o)
{
    Json sig = Json::object();
    sig.set("input", Json::string(run.output_digest("raw", "import/hits.poly")));
    sig.set("effort", Json::integer(0));
    SoptStepExec x;
    x.threads = o.sopt_threads;
    x.cpu = o.cpu;
    x.dev = o.dev;
    x.slice = o.slice;
    run_sopt_step(run, "sopt_e0", sig, "import/hits.poly", "import/e0.txt", 0, x);
}

void step_index_e0(RunDir &run, const std::string &policy)
{
    const Json raw_info = Json::parse(read_file(run.path("import/raw.json")));
    const long long expected = raw_info.at("unique_count").as_int();
    const bool canonical = policy == kCanonicalV1;
    Json sig = Json::object();
    sig.set("input", Json::string(run.output_digest("sopt_e0", "import/e0.txt")));
    sig.set("expected", Json::integer(expected));
    if (canonical) /* legacy-v1's signature stays the reference's */
        sig.set("policy", Json::string(policy));
    const std::vector<std::string> outputs = {"import/e0_rank.txt", "import/e0.json"};
    if (run.done("index_e0", sig, outputs))
        return;
    run.status("import index_e0");
    printf("ranking the e0 results\n");
    fflush(stdout);
    const double start = wall_now();
    /* index_sopt: every pair checked against the first one's n, stats finite */
    std::vector<E0Key> keys;
    keys.reserve((size_t)expected);
    Mpz n;
    const size_t count = check_sopt_output(run.path("import/e0.txt"), n, false, expected, [&](SoptPair &&pair) {
        keys.push_back(e0_key(pair, (long long)keys.size() + 1, canonical));
    });
    /* legacy-v1: sqlite's ORDER BY expe, id; canonical-v1: expe, then the raw text */
    std::sort(keys.begin(), keys.end());
    std::string rank;
    rank.reserve(count * 9);
    for (const E0Key &k : keys)
        rank += std::to_string(k.id) + "\n";
    run.write_partial("import/e0_rank.txt", rank);
    Json info = Json::object();
    info.set("n", Json::integer(n));
    info.set("count", Json::integer((long long)count));
    run.write_partial("import/e0.json", info.dump() + "\n");
    printf("index_e0: %zu pairs (%.1f s)\n", count, wall_seconds_since(start));
    run.commit("index_e0", sig, outputs, wall_seconds_since(start));
}

} // namespace

int cmd_import(int argc, char **argv)
{
    ImportOptions o;
    for (int i = 1; i < argc; i++) {
        const bool has = i + 1 < argc;
        const std::string a = argv[i];
        if (a == "--run-dir" && has)
            o.run_dir = argv[++i];
        else if (a == "--input" && has)
            o.input = argv[++i];
        else if (a == "--policy" && has)
            o.policy = argv[++i];
        else if (a == "--sopt-threads" && has)
            o.sopt_threads = atoi(argv[++i]);
        else if (a == "--dev" && has)
            o.dev = atoi(argv[++i]);
        else if (a == "--slice" && has)
            o.slice = atof(argv[++i]);
        else if (a == "--cpu")
            o.cpu = true;
        else if (a == "--stock-sopt")
            o.stock_sopt = true;
        else if (a == "--allow-other-build")
            o.allow_other_build = true;
        else if (a == "-h" || a == "--help") {
            usage(stdout);
            return 0;
        } else {
            fprintf(stderr, "polyselect import: bad argument '%s'\n", argv[i]);
            usage(stderr);
            return 2;
        }
    }
    if (o.run_dir.empty() || o.sopt_threads < 1 || o.dev < 0 || !(o.slice > 0)) {
        fprintf(stderr, "polyselect import: need --run-dir, --sopt-threads >= 1, --dev >= 0, --slice > 0\n");
        usage(stderr);
        return 2;
    }
    try {
        RunDir run(o.run_dir);
        try {
            const std::string policy = check_run_config(run, o.policy, source_hash(), o.allow_other_build, o.stock_sopt);
            step_raw(run, o);
            step_sopt_e0(run, o);
            step_index_e0(run, policy);
            const Json info = Json::parse(read_file(run.path("import/e0.json")));
            Json extra = Json::object();
            extra.set("polynomials", info.at("count"));
            run.status("import complete", extra);
            printf("import complete: %s polynomials ranked in %s\n", info.at("count").number_text().c_str(),
                   run.dir().c_str());
            return 0;
        } catch (const std::exception &e) {
            Json extra = Json::object();
            extra.set("error", Json::string(e.what()));
            try {
                run.status("failed", extra);
            } catch (const std::exception &) {
            }
            throw;
        }
    } catch (const RunError &e) {
        fprintf(stderr, "polyselect import: %s\n", e.what());
        return 1;
    } catch (const std::exception &e) {
        fprintf(stderr, "polyselect import: %s\n", e.what());
        return 2;
    }
}

} // namespace ps

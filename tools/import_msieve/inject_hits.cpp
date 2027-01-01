/* One-off: seed a run's stage1/hits.log from an msieve .ms file, so a stage 1 that was
 * run by msieve can be continued by this project's stage 1 instead of redone.
 *
 * It groups the .ms records by c5 (the leading coefficient) and commits each named
 * coefficient as a finished unit through HitLog::commit_unit, which is the same writer
 * stage 1 itself uses -- so the frames, their order, the record sort and the digests are
 * the real ones and not a replica. Units must be named in the run's own sequence order
 * and start at index 0; a rerun of `polyselect stage1` then continues with the units the
 * log does not have.
 *
 * Deliberately refuses to guess which coefficients are complete: --units lists them, and
 * the caller is responsible for leaving out any coefficient whose search was interrupted
 * (its partial hits are dropped and the coefficient is searched again).
 *
 * Build: see tools/import_msieve/README.md. Not on the build or test path.
 *
 * usage: inject_hits <run-dir> <msieve.ms> --units a_d[,a_d...] */
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "stage1/hitlog.h"

int main(int argc, char **argv)
{
    if (argc < 5 || std::strcmp(argv[3], "--units") != 0) {
        fprintf(stderr, "usage: inject_hits <run-dir> <msieve.ms> --units a_d[,a_d...]\n");
        return 1;
    }
    const std::string run_dir = argv[1], ms = argv[2];
    std::vector<std::string> want;
    {
        std::stringstream ss(argv[4]);
        std::string tok;
        while (std::getline(ss, tok, ','))
            if (!tok.empty())
                want.push_back(tok);
    }

    /* Read the .ms: blocks separated by blank lines, each "n:" then c5..c0, Y1, Y0. The
       record this project logs is the block without its "n:" line (src/stage1/coeff.cpp's
       record_text), so that is what is kept. */
    std::map<std::string, std::vector<std::string>> by_ad;
    std::ifstream in(ms);
    if (!in) {
        fprintf(stderr, "inject_hits: cannot read %s\n", ms.c_str());
        return 1;
    }
    std::string line, rec, ad;
    size_t blocks = 0;
    auto flush = [&]() {
        if (rec.empty())
            return;
        if (ad.empty()) {
            fprintf(stderr, "inject_hits: a block with no c5 line\n");
            exit(1);
        }
        by_ad[ad].push_back(rec);
        blocks++;
        rec.clear();
        ad.clear();
    };
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty()) {
            flush();
            continue;
        }
        if (line.compare(0, 3, "n: ") == 0)
            continue; /* hits.ms carries n: per record; the logged record does not */
        if (line.compare(0, 4, "c5: ") == 0)
            ad = line.substr(4);
        rec += line + "\n";
    }
    flush();
    printf("inject_hits: read %zu records over %zu coefficients\n", blocks, by_ad.size());

    ps::s1::HitLog log(run_dir + "/stage1/hits.log");
    if (!log.units().empty()) {
        fprintf(stderr, "inject_hits: stage1/hits.log already holds %zu unit(s); refusing\n",
                log.units().size());
        return 1;
    }
    uint64_t idx = 0, total = 0;
    for (const std::string &a : want) {
        auto it = by_ad.find(a);
        if (it == by_ad.end()) {
            fprintf(stderr, "inject_hits: no records for a_d %s\n", a.c_str());
            return 1;
        }
        log.commit_unit(idx, a, it->second);
        printf("  unit %2llu  a_d %-10s %7zu records\n", (unsigned long long)idx, a.c_str(),
               it->second.size());
        total += it->second.size();
        idx++;
    }
    printf("inject_hits: committed %llu units, %llu records; published %llu unit(s), %llu poly(s)\n",
           (unsigned long long)idx, (unsigned long long)total,
           (unsigned long long)log.published(), (unsigned long long)log.published_polys());
    return 0;
}

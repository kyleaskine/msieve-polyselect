/* The reference driver's readers and text rules, for legacy-v1 (msieve-s
 * scripts/gpu_pipeline.py, stage23_bench/tools/polyfmt.py and final_scoring.py at the
 * hashes in fixtures/large/c188/checkpoints). A polynomial is a Python dict here, a
 * Json object with keys n, Y0, Y1, c<i>, skew and sometimes stats, in insertion order,
 * because the order and the presence of keys reach the outputs (cado_poly_text, the
 * dedupe keys, summary.json). Integers are exact; floats are the values Python parsed
 * from text, so every ranking sees the reference's quantization. Host only. */
#pragma once

#include <cstdint>
#include <functional>
#include <istream>
#include <string>
#include <utility>
#include <vector>

#include "core/poly.h"
#include "driver/json.h"

namespace ps {

/* gpu_pipeline.raw_polys over text arriving in pieces (feed(), then finish()): lines
 * stripped; blank and '#' lines skipped; "n|Y0|Y1|c<k> : <int>" (spaces allowed around
 * the colon) sets a key, an "n" key starts a new polynomial once one has keys; a key
 * repeated in one polynomial is an error; "skew:", "type:" and "m:" lines are ignored,
 * anything else is an error. Each polynomial passes validate_poly (without n) before
 * `emit` gets it. Errors throw RunError("<name>:<line>: ..."). */
class RawPolyReader {
  public:
    RawPolyReader(std::string name, std::function<void(Json &&)> emit);
    void feed(const char *data, size_t len);
    void finish();

  private:
    void line(std::string s);
    std::string name_, pending_;
    std::function<void(Json &&)> emit_;
    Json p_;
    uint64_t lineno_ = 0;
};

/* gpu_pipeline.validate_poly(p, n): keys n, Y0, Y1, c0..c5 present and no c<k> with
 * k > 5; n > 1, Y1 and c5 nonzero, n equal to *n if given; Res(f, g) nonzero and
 * divisible by n. Throws RunError with the reference's messages. */
void validate_poly(const Json &p, const Mpz *n = nullptr);

/* polyfmt.degree: the largest k of the c<k> keys (k[1:] all digits) */
int py_degree(const Json &p);

/* polyfmt.cado_poly_text(p): "n: ", "Y0: ", "Y1: ", "c0: " .. "c<degree>: ", and
 * "skew: <repr>" if p has a skew; each line ends in '\n' (legacy_v1's cado_poly_text
 * of poly_pair(p)) */
std::string cado_poly_text(const Json &p);

/* polyfmt.msieve_ms_line(p): "c<d> .. c0 Y1 Y0 <proj %.2f> <exp_E %.2f> 0" (legacy_v1's) */
std::string msieve_ms_line(const Json &p);

/* Res(f, g) up to sign, polyfmt.resultant */
Mpz py_resultant(const Json &p);

/* the dict's polynomial pair (n, f, g; skew if it has one) */
PolyPair poly_pair(const Json &p);

/* one size optimization's (raw, opt) as polyfmt.iter_sopt yields them: raw has the
 * input's coefficients (and exp_E if its stats were printed), opt the output's, its
 * skew, lognorm, exp_E, alpha, proj and rroots */
struct SoptPair {
    Json raw, opt;
};
struct SoptHeaders {
    size_t raw = 0, opt = 0; /* "### Input raw polynomial" and "### Size-optimized" lines */
};
/* polyfmt.iter_sopt over a stream; throws RunError on a value Python can't parse. If
 * `want` is given, a pair whose raw header is the k-th (from 1) is parsed and emitted
 * only if want(k); the others are skipped unread but still counted in headers. */
void iter_sopt(std::istream &in, const std::function<void(SoptPair &&)> &emit, SoptHeaders &headers,
               const std::function<bool(size_t)> &want = nullptr);

/* polyfmt.read_cado_blocks(path): (label, poly) for each block with a c0 key, label the
 * text of the last '#' line before it */
std::vector<std::pair<std::string, Json>> read_cado_blocks(const std::string &path);

/* final_scoring.normalize_row(row): the row with poly rebuilt as {n, Y0, Y1, c0..cd
 * divided by their content, skew if it had one} and source_content multiplied by the
 * content. Throws RunError on a missing n, a zero content or one sharing a factor with
 * n. */
Json normalize_row(const Json &row);

/* gpu_pipeline.unique_rows: the first row of each cado_poly_text(row.poly) */
std::vector<Json> unique_rows(const std::vector<Json> &rows);

/* rows sorted by -score, Python's stable sort (equal scores keep their order) */
std::vector<Json> sorted_by_score(std::vector<Json> rows);

/* an e0 result's place in the ranking (index_e0, and the e0 stream's pool): exp_E as
 * printed, then under canonical-v1 the raw polynomial's CADO text (cado_poly_text of
 * the pair's raw, bytewise), then the input number from 1. Under legacy-v1 text is
 * empty, which leaves sqlite's ORDER BY expe, id. */
struct E0Key {
    double exp_E = 0;
    std::string text;
    long long id = 0;
    bool operator<(const E0Key &o) const
    {
        if (exp_E != o.exp_E)
            return exp_E < o.exp_E;
        if (text != o.text)
            return text < o.text;
        return id < o.id;
    }
};
E0Key e0_key(const SoptPair &pair, long long id, bool canonical);

/* score_polys.score_bounds("job:lpbr,lpba,I,qmin"): Bf = 2^lpba, Bg = 2^lpbr,
 * area = 2^(2I-1) qmin (rescore.derived); false if `params` is "default"; throws
 * RunError if it isn't valid */
struct ScoreBounds {
    double Bf, Bg, area;
};
bool score_bounds(const std::string &params, ScoreBounds &b);

/* Python's str(float) of a parsed number, for argument lists: repr */
std::string py_str(double x);

} // namespace ps

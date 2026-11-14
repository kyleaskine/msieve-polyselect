#include "driver/pyformats.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_set>

#include "driver/rundir.h"
#include "policy/legacy_v1.h"

namespace ps {

namespace {

bool is_space(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

std::string strip(const std::string &s)
{
    size_t a = 0, b = s.size();
    while (a < b && is_space(s[a]))
        a++;
    while (b > a && is_space(s[b - 1]))
        b--;
    return s.substr(a, b - a);
}

bool all_digits(const std::string &s, size_t from, size_t to)
{
    if (from >= to)
        return false;
    for (size_t i = from; i < to; i++)
        if (!isdigit((unsigned char)s[i]))
            return false;
    return true;
}

/* the key alternatives (n|Y0|Y1|c\d+) at s[i]; returns the end, or npos */
size_t coeff_key(const std::string &s, size_t i)
{
    if (i < s.size() && s[i] == 'n')
        return i + 1;
    if (i + 1 < s.size() && s[i] == 'Y' && (s[i + 1] == '0' || s[i + 1] == '1'))
        return i + 2;
    if (i < s.size() && s[i] == 'c') {
        size_t j = i + 1;
        while (j < s.size() && isdigit((unsigned char)s[j]))
            j++;
        return j > i + 1 ? j : std::string::npos;
    }
    return std::string::npos;
}

/* -?\d+ at s[i]; returns the end, or npos */
size_t signed_int(const std::string &s, size_t i)
{
    size_t j = i;
    if (j < s.size() && s[j] == '-')
        j++;
    const size_t d = j;
    while (j < s.size() && isdigit((unsigned char)s[j]))
        j++;
    return j > d ? j : std::string::npos;
}

/* polyfmt._COEFF.match(s[from:]): (n|Y0|Y1|c\d+): (-?\d+)\s*$ */
bool match_coeff(const std::string &s, size_t from, std::string &key, std::string &value)
{
    const size_t k = coeff_key(s, from);
    if (k == std::string::npos || s.compare(k, 2, ": ") != 0)
        return false;
    const size_t v = signed_int(s, k + 2);
    if (v == std::string::npos)
        return false;
    for (size_t i = v; i < s.size(); i++)
        if (!is_space(s[i]))
            return false;
    key = s.substr(from, k - from);
    value = s.substr(k + 2, v - k - 2);
    return true;
}

Json int_json(const std::string &text)
{
    Mpz v;
    if (!v.set_str(text))
        throw RunError("not an integer: " + text);
    return Json::integer(v);
}

/* Python's float(token), which also takes nan and inf */
double py_float(const std::string &token)
{
    const char *s = token.c_str();
    char *end;
    const double v = strtod(s, &end);
    if (end == s || *end)
        throw RunError("could not convert string to float: '" + token + "'");
    return v;
}

/* the floats of _SOPT_STATS.search(s): lognorm ([-\d.]+), exp_E ([-\d.]+), alpha
 * ([-\d.]+) \(proj ([-\d.]+)\), (\d+) real */
bool search_stats(const std::string &s, std::string out[5])
{
    static const char *const lit[6] = {"lognorm ", ", exp_E ", ", alpha ", " (proj ", "), ", " real"};
    for (size_t at = s.find(lit[0]); at != std::string::npos; at = s.find(lit[0], at + 1)) {
        size_t i = at;
        bool ok = true;
        for (int k = 0; k < 5 && ok; k++) {
            const size_t len = strlen(lit[k]);
            if (s.compare(i, len, lit[k]) != 0) {
                ok = false;
                break;
            }
            i += len;
            const size_t start = i;
            while (i < s.size() && (k == 4 ? isdigit((unsigned char)s[i]) != 0
                                           : (s[i] == '-' || s[i] == '.' || isdigit((unsigned char)s[i]))))
                i++;
            if (i == start)
                ok = false;
            else
                out[k] = s.substr(start, i - start);
        }
        if (ok && s.compare(i, 5, lit[5]) == 0)
            return true;
    }
    return false;
}

const Mpz &key_mpz(const Json &p, const std::string &key, Mpz &tmp)
{
    tmp = p.at(key).as_mpz();
    return tmp;
}

} // namespace

/* ---- raw polynomials ---- */

RawPolyReader::RawPolyReader(std::string name, std::function<void(Json &&)> emit)
    : name_(std::move(name)), emit_(std::move(emit)), p_(Json::object())
{
}

void RawPolyReader::feed(const char *data, size_t len)
{
    size_t start = 0;
    for (size_t i = 0; i < len; i++)
        if (data[i] == '\n') {
            pending_.append(data + start, i - start);
            line(std::move(pending_));
            pending_.clear();
            start = i + 1;
        }
    pending_.append(data + start, len - start);
}

void RawPolyReader::finish()
{
    if (!pending_.empty()) {
        line(std::move(pending_));
        pending_.clear();
    }
    if (!p_.members().empty()) {
        validate_poly(p_);
        emit_(std::move(p_));
        p_ = Json::object();
    }
}

void RawPolyReader::line(std::string raw)
{
    ++lineno_;
    const std::string s = strip(raw);
    if (s.empty() || s[0] == '#')
        return;
    auto where = [&] { return name_ + ":" + std::to_string(lineno_) + ": "; };
    /* re.fullmatch(r'(n|Y[01]|c\d+)\s*:\s*(-?\d+)', line) */
    const size_t k = coeff_key(s, 0);
    if (k != std::string::npos) {
        size_t i = k;
        while (i < s.size() && is_space(s[i]))
            i++;
        if (i < s.size() && s[i] == ':') {
            i++;
            while (i < s.size() && is_space(s[i]))
                i++;
            const size_t v = signed_int(s, i);
            if (v == s.size()) {
                const std::string key = s.substr(0, k);
                if (key == "n" && !p_.members().empty()) {
                    try {
                        validate_poly(p_);
                    } catch (const RunError &e) {
                        throw RunError(where() + e.what());
                    }
                    emit_(std::move(p_));
                    p_ = Json::object();
                }
                if (p_.has(key))
                    throw RunError(where() + "duplicate field " + key);
                p_.set(key, int_json(s.substr(i)));
                return;
            }
        }
    }
    /* re.match(r'(skew|type|m)\s*:', line) */
    for (const char *w : {"skew", "type", "m"}) {
        const size_t n = strlen(w);
        if (s.compare(0, n, w) != 0)
            continue;
        size_t i = n;
        while (i < s.size() && is_space(s[i]))
            i++;
        if (i < s.size() && s[i] == ':')
            return;
    }
    throw RunError(where() + "unrecognized polynomial line");
}

int py_degree(const Json &p)
{
    int d = -1;
    for (const auto &m : p.members())
        if (m.first.size() > 1 && m.first[0] == 'c' && all_digits(m.first, 1, m.first.size()))
            d = std::max(d, atoi(m.first.c_str() + 1));
    return d;
}

Mpz py_resultant(const Json &p)
{
    const int d = py_degree(p);
    Mpz r, term, y0, y1, minus_y0, a, b, tmp;
    y0 = p.at("Y0").as_mpz();
    y1 = p.at("Y1").as_mpz();
    mpz_neg(minus_y0, y0);
    for (int i = 0; i <= d; i++) {
        mpz_pow_ui(a, minus_y0, (unsigned long)i);
        mpz_pow_ui(b, y1, (unsigned long)(d - i));
        mpz_mul(term, a, b);
        mpz_mul(term, term, key_mpz(p, "c" + std::to_string(i), tmp));
        mpz_add(r, r, term);
    }
    return r;
}

void validate_poly(const Json &p, const Mpz *n)
{
    static const char *const required[] = {"n", "Y0", "Y1", "c0", "c1", "c2", "c3", "c4", "c5"};
    bool complete = true;
    for (const char *k : required)
        complete = complete && p.has(k);
    for (const auto &m : p.members())
        if (m.first.size() > 1 && m.first[0] == 'c' && all_digits(m.first, 1, m.first.size()) &&
            atol(m.first.c_str() + 1) > 5)
            complete = false;
    if (!complete)
        throw RunError("GPU pipeline requires complete degree-5 polynomial blocks");
    const Mpz pn = p.at("n").as_mpz();
    if (mpz_cmp_ui(pn.get(), 1) <= 0 || p.at("Y1").as_mpz().sign() == 0 || p.at("c5").as_mpz().sign() == 0 ||
        (n && mpz_cmp(pn.get(), n->get()) != 0))
        throw RunError("invalid polynomial or mixed input n");
    const Mpz r = py_resultant(p);
    if (r.sign() == 0 || !mpz_divisible_p(r.get(), pn.get()))
        throw RunError("polynomial resultant is zero or not divisible by n");
}

/* the text rules are legacy_v1's (one implementation), on the dict's pair */
std::string cado_poly_text(const Json &p)
{
    return ps::cado_poly_text(poly_pair(p), p.has("skew"));
}

std::string msieve_ms_line(const Json &p)
{
    return ps::msieve_ms_line(poly_pair(p), p.at("proj").as_double(), p.at("exp_E").as_double());
}

PolyPair poly_pair(const Json &p)
{
    PolyPair out;
    if (const Json *n = p.find("n")) {
        out.n = n->as_mpz();
        out.has_n = true;
    }
    out.g.c.resize(2);
    out.g.c[0] = p.at("Y0").as_mpz();
    out.g.c[1] = p.at("Y1").as_mpz();
    const int d = py_degree(p);
    out.f.c.resize((size_t)(d + 1));
    for (int i = 0; i <= d; i++)
        out.f.c[(size_t)i] = p.at("c" + std::to_string(i)).as_mpz();
    out.declared_deg = d;
    out.f.normalize();
    if (const Json *s = p.find("skew")) {
        out.skew = s->as_double();
        out.has_skew = true;
    }
    return out;
}

/* ---- sopt output ---- */

void iter_sopt(std::istream &in, const std::function<void(SoptPair &&)> &emit, SoptHeaders &headers,
               const std::function<bool(size_t)> &want)
{
    enum { none, raw_mode, opt_mode } mode = none;
    bool skipping = false;
    SoptPair cur;
    std::string line, key, value, stats[5];
    while (std::getline(in, line)) {
        if (line.compare(0, 24, "### Input raw polynomial") == 0) {
            headers.raw++;
            skipping = want && !want(headers.raw);
            cur.raw = Json::object();
            mode = skipping ? none : raw_mode;
            continue;
        }
        if (line.compare(0, 29, "### Size-optimized polynomial") == 0) {
            headers.opt++;
            cur.opt = Json::object();
            mode = skipping ? none : opt_mode;
            continue;
        }
        if (mode == raw_mode) {
            if (line.compare(0, 2, "# ") == 0 && match_coeff(line, 2, key, value))
                cur.raw.set(key, int_json(value));
            if (search_stats(line, stats))
                cur.raw.set("exp_E", Json::number(py_float(stats[1])));
        } else if (mode == opt_mode) {
            if (match_coeff(line, 0, key, value))
                cur.opt.set(key, int_json(value));
            else if (line.compare(0, 5, "skew:") == 0) {
                /* float(line.split()[1]) */
                size_t a = 5;
                while (a < line.size() && is_space(line[a]))
                    a++;
                size_t b = a;
                while (b < line.size() && !is_space(line[b]))
                    b++;
                if (a == b)
                    throw RunError("sopt output: skew line without a value");
                const double s = py_float(line.substr(a, b - a));
                if (!std::isfinite(s))
                    throw RunError("sopt output: nonfinite skew");
                cur.opt.set("skew", Json::number(s));
            }
            if (search_stats(line, stats) && line.compare(0, 3, "# #") != 0) {
                double v[4];
                for (int k = 0; k < 4; k++) {
                    v[k] = py_float(stats[k]);
                    if (!std::isfinite(v[k]))
                        throw RunError("nonfinite size-optimization statistics");
                }
                cur.opt.set("lognorm", Json::number(v[0]));
                cur.opt.set("exp_E", Json::number(v[1]));
                cur.opt.set("alpha", Json::number(v[2]));
                cur.opt.set("proj", Json::number(v[3]));
                cur.opt.set("rroots", int_json(stats[4]));
                emit(std::move(cur));
                cur = SoptPair();
                mode = none;
            }
        }
    }
    if (in.bad())
        throw RunError("read error in sopt output");
}

/* ---- CADO blocks ---- */

std::vector<std::pair<std::string, Json>> read_cado_blocks(const std::string &path)
{
    std::ifstream in(path);
    if (!in)
        throw RunError(path + ": can't open");
    std::vector<std::pair<std::string, Json>> out;
    Json cur = Json::object();
    std::string label, line, key, value;
    while (std::getline(in, line)) {
        line = strip(line);
        if (!line.empty() && line[0] == '#') {
            label = strip(line.substr(1));
            continue;
        }
        if (line.empty()) {
            if (cur.has("c0")) {
                out.emplace_back(label, std::move(cur));
                label.clear();
            }
            cur = Json::object();
            continue;
        }
        if (match_coeff(line, 0, key, value))
            cur.set(key, int_json(value));
        else if (line.compare(0, 5, "skew:") == 0) {
            size_t a = 5;
            while (a < line.size() && is_space(line[a]))
                a++;
            size_t b = a;
            while (b < line.size() && !is_space(line[b]))
                b++;
            const double s = py_float(line.substr(a, b - a));
            if (!std::isfinite(s))
                throw RunError(path + ": nonfinite skew");
            cur.set("skew", Json::number(s));
        }
    }
    if (in.bad())
        throw RunError(path + ": read error");
    if (cur.has("c0"))
        out.emplace_back(label, std::move(cur));
    return out;
}

/* ---- rows ---- */

Json normalize_row(const Json &row)
{
    const Json &original = row.at("poly");
    const Json *nj = original.find("n");
    if (!nj)
        throw RunError("invalid polynomial or mixed input n");
    const Mpz n = nj->as_mpz();
    if (mpz_cmp_ui(n.get(), 1) <= 0)
        throw RunError("invalid polynomial or mixed input n");
    const int d = py_degree(original);
    std::vector<Mpz> cs((size_t)(d + 1));
    Mpz content;
    for (int i = 0; i <= d; i++) {
        cs[(size_t)i] = original.at("c" + std::to_string(i)).as_mpz();
        mpz_gcd(content, content, cs[(size_t)i]);
    }
    Mpz g;
    mpz_gcd(g, content, n);
    if (content.sign() == 0 || mpz_cmp_ui(g.get(), 1) != 0)
        throw RunError("polynomial content is zero or shares a factor with N");
    Json poly = Json::object();
    poly.set("n", Json::integer(n));
    poly.set("Y0", original.at("Y0"));
    poly.set("Y1", original.at("Y1"));
    for (int i = 0; i <= d; i++) {
        mpz_divexact(cs[(size_t)i], cs[(size_t)i], content);
        poly.set("c" + std::to_string(i), Json::integer(cs[(size_t)i]));
    }
    if (const Json *s = original.find("skew"))
        poly.set("skew", *s);
    Mpz sc(1L);
    if (const Json *old = row.find("source_content"))
        sc = old->as_mpz();
    mpz_mul(sc, sc, content);
    Json out = row;
    out.set("poly", poly);
    out.set("source_content", Json::integer(sc));
    return out;
}

std::vector<Json> unique_rows(const std::vector<Json> &rows)
{
    std::unordered_set<std::string> seen;
    std::vector<Json> out;
    for (const Json &r : rows)
        if (seen.insert(cado_poly_text(r.at("poly"))).second)
            out.push_back(r);
    return out;
}

std::vector<Json> sorted_by_score(std::vector<Json> rows)
{
    std::vector<std::pair<double, size_t>> keys;
    for (size_t i = 0; i < rows.size(); i++)
        keys.emplace_back(rows[i].at("score").as_double(), i);
    std::stable_sort(keys.begin(), keys.end(), [](const auto &a, const auto &b) { return -a.first < -b.first; });
    std::vector<Json> out;
    out.reserve(rows.size());
    for (const auto &k : keys)
        out.push_back(std::move(rows[k.second]));
    return out;
}

bool score_bounds(const std::string &params, ScoreBounds &b)
{
    if (params == "default")
        return false;
    const auto bad = [] {
        return RunError("--params needs default or job:lpbr,lpba,I,qmin with finite Bf/Bg > 1 and area > 0");
    };
    const size_t colon = params.find(':');
    if (colon == std::string::npos || params.substr(0, colon) != "job")
        throw bad();
    std::vector<double> v;
    std::string rest = params.substr(colon + 1);
    size_t start = 0;
    for (;;) {
        const size_t comma = rest.find(',', start);
        std::string tok = strip(rest.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        char *end;
        const double x = strtod(tok.c_str(), &end);
        if (tok.empty() || *end || !std::isfinite(x))
            throw bad();
        v.push_back(x);
        if (comma == std::string::npos)
            break;
        start = comma + 1;
    }
    if (v.size() != 4)
        throw bad();
    const double lpbr = v[0], lpba = v[1], logI = v[2], qmin = v[3];
    b.Bf = pow(2.0, lpba);
    b.Bg = pow(2.0, lpbr);
    b.area = pow(2.0, 2 * logI - 1) * qmin;
    if (!std::isfinite(b.Bf) || !std::isfinite(b.Bg) || !std::isfinite(b.area) || std::min(b.Bf, b.Bg) <= 1 ||
        b.area <= 0)
        throw bad();
    return true;
}

std::string py_str(double x)
{
    return py_float_repr(x);
}

E0Key e0_key(const SoptPair &pair, long long id, bool canonical)
{
    E0Key k;
    k.exp_E = pair.opt.at("exp_E").as_double();
    if (canonical)
        k.text = cado_poly_text(pair.raw);
    k.id = id;
    return k;
}

} // namespace ps

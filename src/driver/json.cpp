#include "driver/json.h"

#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "policy/legacy_v1.h"

namespace ps {

Json Json::boolean(bool b)
{
    Json j;
    j.type_ = Bool;
    j.b_ = b;
    return j;
}

Json Json::integer(long long v)
{
    Json j;
    j.type_ = Number;
    j.s_ = std::to_string(v);
    return j;
}

Json Json::integer(const Mpz &v)
{
    Json j;
    j.type_ = Number;
    j.s_ = v.str();
    return j;
}

Json Json::number(double v)
{
    if (!std::isfinite(v))
        throw std::invalid_argument("JSON can't hold NaN or an infinity");
    Json j;
    j.type_ = Number;
    j.s_ = py_float_repr(v);
    return j;
}

Json Json::string(std::string s)
{
    Json j;
    j.type_ = String;
    j.s_ = std::move(s);
    return j;
}

Json Json::array()
{
    Json j;
    j.type_ = Array;
    return j;
}

Json Json::object()
{
    Json j;
    j.type_ = Object;
    return j;
}

bool Json::is_int() const
{
    return type_ == Number && s_.find_first_of(".eE") == std::string::npos;
}

bool Json::as_bool() const
{
    if (type_ != Bool)
        throw std::runtime_error("JSON: expected a boolean");
    return b_;
}

double Json::as_double() const
{
    if (type_ != Number)
        throw std::runtime_error("JSON: expected a number");
    return strtod(s_.c_str(), nullptr);
}

long long Json::as_int() const
{
    if (!is_int())
        throw std::runtime_error("JSON: expected an integer");
    errno = 0;
    char *end;
    const long long v = strtoll(s_.c_str(), &end, 10);
    if (errno || *end)
        throw std::runtime_error("JSON: integer out of range: " + s_);
    return v;
}

Mpz Json::as_mpz() const
{
    Mpz v;
    if (!is_int() || !v.set_str(s_))
        throw std::runtime_error("JSON: expected an integer");
    return v;
}

const std::string &Json::as_string() const
{
    if (type_ != String)
        throw std::runtime_error("JSON: expected a string");
    return s_;
}

const std::string &Json::number_text() const
{
    if (type_ != Number)
        throw std::runtime_error("JSON: expected a number");
    return s_;
}

std::vector<Json> &Json::items()
{
    if (type_ != Array)
        throw std::runtime_error("JSON: expected an array");
    return a_;
}

const std::vector<Json> &Json::items() const
{
    if (type_ != Array)
        throw std::runtime_error("JSON: expected an array");
    return a_;
}

std::vector<std::pair<std::string, Json>> &Json::members()
{
    if (type_ != Object)
        throw std::runtime_error("JSON: expected an object");
    return o_;
}

const std::vector<std::pair<std::string, Json>> &Json::members() const
{
    if (type_ != Object)
        throw std::runtime_error("JSON: expected an object");
    return o_;
}

const Json *Json::find(const std::string &key) const
{
    for (const auto &m : members())
        if (m.first == key)
            return &m.second;
    return nullptr;
}

Json *Json::find(const std::string &key)
{
    for (auto &m : members())
        if (m.first == key)
            return &m.second;
    return nullptr;
}

const Json &Json::at(const std::string &key) const
{
    const Json *v = find(key);
    if (!v)
        throw std::out_of_range("JSON: no key '" + key + "'");
    return *v;
}

Json &Json::set(const std::string &key, Json v)
{
    if (Json *old = find(key))
        *old = std::move(v);
    else
        o_.emplace_back(key, std::move(v));
    return *this;
}

void Json::erase(const std::string &key)
{
    auto &m = members();
    for (size_t i = 0; i < m.size(); i++)
        if (m[i].first == key) {
            m.erase(m.begin() + (long)i);
            return;
        }
}

namespace {

/* the next code point of UTF-8 text at s[i], advancing i */
unsigned next_code_point(const std::string &s, size_t &i)
{
    const unsigned char c = (unsigned char)s[i++];
    if (c < 0x80)
        return c;
    int more;
    unsigned cp;
    if ((c & 0xe0) == 0xc0) {
        more = 1;
        cp = c & 0x1f;
    } else if ((c & 0xf0) == 0xe0) {
        more = 2;
        cp = c & 0x0f;
    } else if ((c & 0xf8) == 0xf0) {
        more = 3;
        cp = c & 0x07;
    } else
        throw std::invalid_argument("JSON: invalid UTF-8");
    for (int k = 0; k < more; k++) {
        if (i >= s.size() || ((unsigned char)s[i] & 0xc0) != 0x80)
            throw std::invalid_argument("JSON: invalid UTF-8");
        cp = cp << 6 | ((unsigned char)s[i++] & 0x3f);
    }
    static const unsigned least[4] = {0, 0x80, 0x800, 0x10000};
    if (cp < least[more] || cp > 0x10ffff || (cp >= 0xd800 && cp < 0xe000))
        throw std::invalid_argument("JSON: invalid UTF-8");
    return cp;
}

void put_utf8(std::string &out, unsigned cp)
{
    if (cp < 0x80)
        out += (char)cp;
    else if (cp < 0x800) {
        out += (char)(0xc0 | cp >> 6);
        out += (char)(0x80 | (cp & 0x3f));
    } else if (cp < 0x10000) {
        out += (char)(0xe0 | cp >> 12);
        out += (char)(0x80 | (cp >> 6 & 0x3f));
        out += (char)(0x80 | (cp & 0x3f));
    } else {
        out += (char)(0xf0 | cp >> 18);
        out += (char)(0x80 | (cp >> 12 & 0x3f));
        out += (char)(0x80 | (cp >> 6 & 0x3f));
        out += (char)(0x80 | (cp & 0x3f));
    }
}

} // namespace

std::string json_quote(const std::string &s)
{
    /* json.encoder.py_encode_basestring_ascii: everything outside ' '..'~', and '"'
     * and '\\', is escaped; \uXXXX in lowercase hex, surrogate pairs above U+FFFF */
    std::string out = "\"";
    char buf[16];
    for (size_t i = 0; i < s.size();) {
        const unsigned cp = next_code_point(s, i);
        switch (cp) {
        case '"': out += "\\\""; continue;
        case '\\': out += "\\\\"; continue;
        case '\b': out += "\\b"; continue;
        case '\f': out += "\\f"; continue;
        case '\n': out += "\\n"; continue;
        case '\r': out += "\\r"; continue;
        case '\t': out += "\\t"; continue;
        default: break;
        }
        if (cp >= ' ' && cp <= '~')
            out += (char)cp;
        else if (cp < 0x10000) {
            snprintf(buf, sizeof buf, "\\u%04x", cp);
            out += buf;
        } else {
            const unsigned v = cp - 0x10000;
            snprintf(buf, sizeof buf, "\\u%04x\\u%04x", 0xd800 | (v >> 10), 0xdc00 | (v & 0x3ff));
            out += buf;
        }
    }
    return out + "\"";
}

void Json::dump_to(std::string &out, int level) const
{
    switch (type_) {
    case Null: out += "null"; return;
    case Bool: out += b_ ? "true" : "false"; return;
    case Number: out += s_; return;
    case String: out += json_quote(s_); return;
    case Array:
        if (a_.empty()) {
            out += "[]";
            return;
        }
        out += "[";
        for (size_t i = 0; i < a_.size(); i++) {
            out += i ? ",\n" : "\n";
            out.append(2 * (level + 1), ' ');
            a_[i].dump_to(out, level + 1);
        }
        out += "\n";
        out.append(2 * level, ' ');
        out += "]";
        return;
    case Object:
        if (o_.empty()) {
            out += "{}";
            return;
        }
        out += "{";
        for (size_t i = 0; i < o_.size(); i++) {
            out += i ? ",\n" : "\n";
            out.append(2 * (level + 1), ' ');
            out += json_quote(o_[i].first);
            out += ": ";
            o_[i].second.dump_to(out, level + 1);
        }
        out += "\n";
        out.append(2 * level, ' ');
        out += "}";
        return;
    }
}

std::string Json::dump() const
{
    std::string out;
    dump_to(out, 0);
    return out;
}

namespace {

class Parser {
  public:
    explicit Parser(const std::string &t) : t_(t) {}
    Json document()
    {
        Json v = value(0);
        ws();
        if (i_ != t_.size())
            fail("trailing text");
        return v;
    }

  private:
    [[noreturn]] void fail(const char *what) const
    {
        throw std::runtime_error(std::string("JSON: ") + what + " at offset " + std::to_string(i_));
    }
    void ws()
    {
        while (i_ < t_.size() && (t_[i_] == ' ' || t_[i_] == '\t' || t_[i_] == '\n' || t_[i_] == '\r'))
            i_++;
    }
    bool literal(const char *w)
    {
        const size_t n = strlen(w);
        if (t_.compare(i_, n, w) != 0)
            return false;
        i_ += n;
        return true;
    }
    unsigned hex4()
    {
        if (i_ + 4 > t_.size())
            fail("bad \\u escape");
        unsigned v = 0;
        for (int k = 0; k < 4; k++) {
            const char c = t_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9')
                v |= (unsigned)(c - '0');
            else if (c >= 'a' && c <= 'f')
                v |= (unsigned)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F')
                v |= (unsigned)(c - 'A' + 10);
            else
                fail("bad \\u escape");
        }
        return v;
    }
    std::string str()
    {
        i_++; /* the quote */
        std::string out;
        for (;;) {
            if (i_ >= t_.size())
                fail("unterminated string");
            const char c = t_[i_++];
            if (c == '"')
                return out;
            if ((unsigned char)c < 0x20)
                fail("control character in a string");
            if (c != '\\') {
                out += c;
                continue;
            }
            if (i_ >= t_.size())
                fail("unterminated string");
            switch (t_[i_++]) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                unsigned cp = hex4();
                if (cp >= 0xd800 && cp < 0xdc00 && t_.compare(i_, 2, "\\u") == 0) {
                    const size_t save = i_;
                    i_ += 2;
                    const unsigned lo = hex4();
                    if (lo >= 0xdc00 && lo < 0xe000)
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                    else
                        i_ = save;
                }
                if (cp >= 0xd800 && cp < 0xe000)
                    fail("lone surrogate");
                put_utf8(out, cp);
                break;
            }
            default: fail("bad escape");
            }
        }
    }
    Json number()
    {
        const size_t start = i_;
        if (t_[i_] == '-')
            i_++;
        if (i_ >= t_.size() || !isdigit((unsigned char)t_[i_]))
            fail("bad number");
        if (t_[i_] == '0')
            i_++;
        else
            while (i_ < t_.size() && isdigit((unsigned char)t_[i_]))
                i_++;
        bool is_float = false;
        if (i_ < t_.size() && t_[i_] == '.') {
            is_float = true;
            i_++;
            if (i_ >= t_.size() || !isdigit((unsigned char)t_[i_]))
                fail("bad number");
            while (i_ < t_.size() && isdigit((unsigned char)t_[i_]))
                i_++;
        }
        if (i_ < t_.size() && (t_[i_] == 'e' || t_[i_] == 'E')) {
            is_float = true;
            i_++;
            if (i_ < t_.size() && (t_[i_] == '+' || t_[i_] == '-'))
                i_++;
            if (i_ >= t_.size() || !isdigit((unsigned char)t_[i_]))
                fail("bad number");
            while (i_ < t_.size() && isdigit((unsigned char)t_[i_]))
                i_++;
        }
        const std::string text = t_.substr(start, i_ - start);
        if (!is_float) {
            Mpz v;
            v.set_str(text);
            return Json::integer(v); /* "-0" becomes "0", as Python's int */
        }
        const double d = strtod(text.c_str(), nullptr);
        if (!std::isfinite(d))
            fail("number out of range");
        return Json::number(d);
    }
    Json value(int depth)
    {
        if (depth > 200)
            fail("nested too deeply");
        ws();
        if (i_ >= t_.size())
            fail("unexpected end");
        const char c = t_[i_];
        if (c == '{') {
            i_++;
            Json o = Json::object();
            ws();
            if (i_ < t_.size() && t_[i_] == '}') {
                i_++;
                return o;
            }
            for (;;) {
                ws();
                if (i_ >= t_.size() || t_[i_] != '"')
                    fail("expected a key");
                std::string key = str();
                ws();
                if (i_ >= t_.size() || t_[i_++] != ':')
                    fail("expected ':'");
                o.set(key, value(depth + 1)); /* a repeated key: the last wins, as in Python */
                ws();
                if (i_ < t_.size() && t_[i_] == ',') {
                    i_++;
                    continue;
                }
                if (i_ < t_.size() && t_[i_] == '}') {
                    i_++;
                    return o;
                }
                fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            i_++;
            Json a = Json::array();
            ws();
            if (i_ < t_.size() && t_[i_] == ']') {
                i_++;
                return a;
            }
            for (;;) {
                a.push(value(depth + 1));
                ws();
                if (i_ < t_.size() && t_[i_] == ',') {
                    i_++;
                    continue;
                }
                if (i_ < t_.size() && t_[i_] == ']') {
                    i_++;
                    return a;
                }
                fail("expected ',' or ']'");
            }
        }
        if (c == '"')
            return Json::string(str());
        if (literal("true"))
            return Json::boolean(true);
        if (literal("false"))
            return Json::boolean(false);
        if (literal("null"))
            return Json();
        return number();
    }

    const std::string &t_;
    size_t i_ = 0;
};

} // namespace

Json Json::parse(const std::string &text)
{
    return Parser(text).document();
}

std::string read_file(const std::string &path)
{
    FILE *f = fopen(path.c_str(), "rb");
    if (!f)
        throw std::runtime_error(path + ": " + strerror(errno));
    std::string out;
    char buf[65536];
    size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0)
        out.append(buf, got);
    const bool bad = ferror(f);
    fclose(f);
    if (bad)
        throw std::runtime_error(path + ": read error");
    return out;
}

} // namespace ps

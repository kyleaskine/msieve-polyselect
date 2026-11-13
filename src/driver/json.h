/* JSON values for the run directory: checkpoints, settings, the score steps' ranked rows
 * and summary.json. The legacy-v1 outputs must be the reference driver's bytes, so this
 * is Python's json module, not a general one:
 *
 *   - objects keep insertion order, and setting a key that exists keeps its place
 *     (a Python dict; dict(row, k=v) is a copy and a set)
 *   - dump() is json.dumps(value, indent=2, allow_nan=False): ", " / ": " separators,
 *     ensure_ascii escapes, "[]" and "{}" when empty
 *   - numbers keep their text: an int's decimal digits (any size), a float's repr
 *     (py_float_repr), so a float that parses back dumps as it came
 *
 * Host only. */
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "core/mpz.h"

namespace ps {

class Json {
  public:
    enum Type { Null, Bool, Number, String, Array, Object };

    Json() = default; /* null */
    static Json boolean(bool b);
    static Json integer(long long v);
    static Json integer(const Mpz &v);
    /* throws std::invalid_argument on NaN or an infinity (allow_nan=False) */
    static Json number(double v);
    static Json string(std::string s);
    static Json array();
    static Json object();

    Type type() const { return type_; }
    bool is_null() const { return type_ == Null; }
    /* a Number written without '.', 'e' or 'E' (a Python int) */
    bool is_int() const;

    bool as_bool() const;
    double as_double() const;
    long long as_int() const; /* throws if not an int or out of range */
    Mpz as_mpz() const;       /* throws if not an int */
    const std::string &as_string() const;
    /* a Number's text */
    const std::string &number_text() const;

    /* arrays */
    std::vector<Json> &items();
    const std::vector<Json> &items() const;
    void push(Json v) { items().push_back(std::move(v)); }

    /* objects */
    std::vector<std::pair<std::string, Json>> &members();
    const std::vector<std::pair<std::string, Json>> &members() const;
    bool has(const std::string &key) const { return find(key) != nullptr; }
    const Json *find(const std::string &key) const;
    Json *find(const std::string &key);
    /* the member's value; throws std::out_of_range if absent */
    const Json &at(const std::string &key) const;
    /* sets key, keeping its place if present, else appending; returns *this */
    Json &set(const std::string &key, Json v);
    void erase(const std::string &key);

    /* json.dumps(*this, indent=2) */
    std::string dump() const;
    /* parses one value; throws std::runtime_error on bad input. Floats are re-printed
     * as Python would (json.loads, then repr) */
    static Json parse(const std::string &text);

    bool operator==(const Json &o) const { return dump() == o.dump(); }
    bool operator!=(const Json &o) const { return !(*this == o); }

  private:
    void dump_to(std::string &out, int level) const;
    Type type_ = Null;
    bool b_ = false;
    std::string s_; /* String's value or Number's text */
    std::vector<Json> a_;
    std::vector<std::pair<std::string, Json>> o_;
};

/* Python's json string encoding with ensure_ascii, quotes included; throws
 * std::invalid_argument on invalid UTF-8 */
std::string json_quote(const std::string &s);

/* reads a whole file; throws std::runtime_error */
std::string read_file(const std::string &path);

} // namespace ps

// The M4 driver's building blocks: SHA-256 (FIPS 180-4 vectors), JSON against Python's
// json.dumps(indent=2) bytes (generated with Python 3.12 and pasted here), the reference
// driver's readers and row rules (gpu_pipeline.py, polyfmt.py, final_scoring.py),
// content-derived seeds against two of the C188 run's (seeds/s0021_d2, s0045_d3), and a
// run directory's checkpoints.

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "core/sha256.h"
#include "driver/content_seeds.h"
#include "driver/json.h"
#include "driver/pipeline.h"
#include "driver/pyformats.h"
#include "driver/rundir.h"

using namespace ps;

namespace {

std::string OUT = ".";

void check_sha256()
{
    CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    /* a million 'a's fed in uneven pieces, across block boundaries */
    Sha256 h;
    const std::string chunk(997, 'a');
    size_t left = 1000000;
    while (left) {
        const size_t n = std::min(left, chunk.size());
        h.update(chunk.data(), n);
        left -= n;
    }
    CHECK(h.hex() == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    Sha256 b;
    b.update("abc");
    const auto bytes = b.digest();
    CHECK(bytes[0] == 0xba && bytes[1] == 0x78 && bytes[31] == 0xad);
    for (size_t len : {55, 56, 63, 64, 65, 119, 120})
        CHECK(sha256_hex(std::string(len, 'x')).size() == 64);
    CHECK(sha256_hex(std::string(55, 'a')) == "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318");
    CHECK(sha256_hex(std::string(56, 'a')) == "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
    CHECK(sha256_hex(std::string(64, 'a')) == "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
    printf("sha256: FIPS 180-4 vectors\n");
}

void check_json()
{
    /* json.dumps(v, indent=2) of the value built below, from Python */
    const std::string python =
        "{\n  \"search\": \"s0006\",\n  \"parent\": 6,\n  \"rank\": 0,\n  \"label\": \"u -22 v -284051694 \\\"q\\\" "
        "\\\\ tab\\there \\u00e9 \\ud83d\\ude00 \\u007f\",\n  \"poly\": {\n    \"n\": "
        "10853022400234339628541630780419541874592072864346207074696886454553515207304572996059929771889969774298549"
        "799299273829405433805547976775299577722236678081255850553085143475951798036515427,\n    \"c5\": -693000,\n "
        "   \"skew\": 60958671.45447454\n  },\n  \"score\": 1062503000.0,\n  \"murphy\": 2.28188e-08,\n  \"tiny\": "
        "1e-05,\n  \"big\": 1e+16,\n  \"bigger\": 1.5e+17,\n  \"neg\": -0.0,\n  \"flag\": true,\n  \"none\": null,\n  "
        "\"empty\": [],\n  \"emptyd\": {},\n  \"list\": [\n    1,\n    2.5,\n    [\n      3\n    ]\n  ]\n}";
    Json v = Json::object();
    v.set("search", Json::string("s0006"));
    v.set("parent", Json::integer(6));
    v.set("rank", Json::integer(0));
    v.set("label", Json::string("u -22 v -284051694 \"q\" \\ tab\there \xc3\xa9 \xf0\x9f\x98\x80 \x7f"));
    Json poly = Json::object();
    Mpz n;
    n.set_str("1085302240023433962854163078041954187459207286434620707469688645455351520730457299605992977188996977"
              "4298549799299273829405433805547976775299577722236678081255850553085143475951798036515427");
    poly.set("n", Json::integer(n));
    poly.set("c5", Json::integer(-693000));
    poly.set("skew", Json::number(60958671.45447454));
    v.set("poly", poly);
    v.set("score", Json::number(1062503000.0));
    v.set("murphy", Json::number(2.28188e-08));
    v.set("tiny", Json::number(1e-05));
    v.set("big", Json::number(1e16));
    v.set("bigger", Json::number(1.5e17));
    v.set("neg", Json::number(-0.0));
    v.set("flag", Json::boolean(true));
    v.set("none", Json());
    v.set("empty", Json::array());
    v.set("emptyd", Json::object());
    Json list = Json::array();
    list.push(Json::integer(1));
    list.push(Json::number(2.5));
    Json inner = Json::array();
    inner.push(Json::integer(3));
    list.push(inner);
    v.set("list", list);
    CHECK(v.dump() == python);
    /* parse and dump again: the same bytes */
    const Json back = Json::parse(python);
    CHECK(back.dump() == python);
    CHECK(back.at("label").as_string() == v.at("label").as_string());
    CHECK(back.at("poly").at("n").as_mpz().str() == n.str());
    CHECK(back.at("murphy").as_double() == 2.28188e-08);
    /* json.loads then dumps: floats re-printed by repr, "-0" an int */
    CHECK(Json::parse("{\"a\": 1e5, \"b\": 1.0, \"c\": -0, \"d\": 0.1, \"e\": 12345678901234567890123}").dump() ==
          "{\n  \"a\": 100000.0,\n  \"b\": 1.0,\n  \"c\": 0,\n  \"d\": 0.1,\n  \"e\": 12345678901234567890123\n}");
    /* a dict keeps a key's place when it is set again */
    Json d = Json::object();
    d.set("a", Json::integer(1)).set("b", Json::integer(2)).set("a", Json::integer(3));
    CHECK(d.dump() == "{\n  \"a\": 3,\n  \"b\": 2\n}");
    d.erase("a");
    CHECK(d.dump() == "{\n  \"b\": 2\n}");
    bool threw = false;
    try {
        Json::number(NAN);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw);
    for (const char *bad : {"{", "[1,]", "{\"a\" 1}", "\"\\x\"", "01", "1.", "nan", "[1] x"}) {
        threw = false;
        try {
            Json::parse(bad);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw);
    }
    printf("json: Python's json.dumps bytes, parse round trip, dict order\n");
}

std::vector<Json> read_raw(const std::string &text, std::string *error = nullptr)
{
    std::vector<Json> out;
    try {
        RawPolyReader r("test", [&](Json &&p) { out.push_back(std::move(p)); });
        r.feed(text.data(), text.size());
        r.finish();
    } catch (const RunError &e) {
        if (error)
            *error = e.what();
        else
            fprintf(stderr, "unexpected: %s\n", e.what());
    }
    return out;
}

/* a C188 polynomial (fixtures/large/c188 seeds/s0045.poly) */
const char *const S0045 =
    "n: 108530224002343396285416307804195418745920728643462070746968864545535152073045729960599297718899697742985497"
    "99299273829405433805547976775299577722236678081255850553085143475951798036515427\n"
    "Y0: -2082350320519865275828495511885914346\n"
    "Y1: 233620022430598752704779\n"
    "c0: 42480763441087086415212511969051039931960\n"
    "c1: -200878377759943165623699005753976048\n"
    "c2: -85347161360516467588620468290\n"
    "c3: -2399882534973438010929\n"
    "c4: 10988542081221264\n"
    "c5: -46569600\n"
    "skew: 3107378.891\n";

void check_readers()
{
    /* the reference's raw rules: comments, blank lines, skew/type/m lines ignored, spaces
       around ':' accepted, an n key starts the next polynomial, keys in any order */
    std::string text = std::string("# a comment\n") + S0045 + "type: gnfs\nm : 5\n\n";
    std::string shuffled = S0045;
    shuffled.replace(shuffled.find("Y0: "), 4, "Y0 :  ");
    text += shuffled;
    std::vector<Json> got = read_raw(text);
    CHECK(got.size() == 2);
    if (got.size() == 2) {
        CHECK(cado_poly_text(got[0]) == cado_poly_text(got[1]));
        CHECK(!got[0].has("skew"));
        /* the dedupe key: n, Y0, Y1, c0..c5, no skew */
        CHECK(cado_poly_text(got[0]) == std::string(S0045).substr(0, std::string(S0045).find("skew:")));
    }
    std::string err;
    CHECK(read_raw(std::string(S0045) + "c3: 1\n", &err).empty() && err.find("duplicate field c3") != std::string::npos);
    err.clear();
    CHECK(read_raw(std::string(S0045) + "foo: 1\n", &err).empty() &&
          err.find("test:11: unrecognized polynomial line") != std::string::npos);
    err.clear();
    std::string no_c5 = S0045;
    no_c5.erase(no_c5.find("c5:"), no_c5.find("skew:") - no_c5.find("c5:"));
    CHECK(read_raw(no_c5, &err).empty() && err.find("complete degree-5") != std::string::npos);
    err.clear();
    std::string bad_y0 = S0045;
    bad_y0.replace(bad_y0.find("-2082350320519865275828495511885914346"), 1, "");
    CHECK(read_raw(bad_y0, &err).empty() && err.find("not divisible by n") != std::string::npos);
    /* -0 and leading zeros print as Python's int */
    std::string zero = S0045;
    zero.replace(zero.find("c5: -46569600"), 13, "c5: -046569600");
    got = read_raw(zero);
    CHECK(got.size() == 1 && got[0].at("c5").number_text() == "-46569600");

    /* iter_sopt over the committed C188 e0 sample (1,001 pairs) */
    std::ifstream in("fixtures/numeric/c188_e0_sample.txt");
    CHECK(in.good());
    std::vector<SoptPair> pairs;
    SoptHeaders h;
    iter_sopt(in, [&](SoptPair &&p) { pairs.push_back(std::move(p)); }, h);
    CHECK(pairs.size() == 1001 && h.raw == 1001 && h.opt == 1001);
    if (!pairs.empty()) {
        const Json &opt = pairs[0].opt;
        CHECK(opt.at("exp_E").as_double() == 53.79 && opt.at("skew").as_double() == 2349630.826);
        CHECK(opt.at("rroots").as_int() == 5 && opt.at("proj").number_text() == "-2.71");
        CHECK(msieve_ms_line(opt) == "1213443000 591355348479774290 -13454045394303539850729 "
                                     "-5799713499590552088393904637737 59000088860792821590302781089153346 "
                                     "2420275783442219526954817205740569607431565 117992331918409951951 "
                                     "-2391979711703538643772858667408511391 -2.71 53.79 0");
        CHECK(!pairs[0].raw.has("skew") && pairs[0].raw.at("c4").as_int() == -142642);
        /* the opt dict's keys, in the order the reference's seeds.json has them */
        std::string keys;
        for (const auto &m : opt.members())
            keys += m.first + " ";
        CHECK(keys == "n Y0 Y1 c0 c1 c2 c3 c4 c5 skew lognorm exp_E alpha proj rroots ");
        for (const SoptPair &p : pairs) {
            validate_poly(p.raw);
            validate_poly(p.opt);
        }
        /* only the wanted pairs parsed, every header still counted */
        std::ifstream again("fixtures/numeric/c188_e0_sample.txt");
        std::vector<SoptPair> some;
        SoptHeaders h2;
        iter_sopt(again, [&](SoptPair &&p) { some.push_back(std::move(p)); }, h2,
                  [](size_t k) { return k == 2 || k == 1001; });
        CHECK(some.size() == 2 && h2.raw == 1001 && h2.opt == 1001);
        if (some.size() == 2 && pairs.size() == 1001) {
            CHECK(some[0].opt.dump() == pairs[1].opt.dump() && some[0].raw.dump() == pairs[1].raw.dump());
            CHECK(some[1].opt.dump() == pairs[1000].opt.dump());
        }
    }

    /* read_cado_blocks: labels from the last '#' line, blocks need c0 */
    const std::string path = OUT + "/test_driver.blocks";
    {
        std::ofstream f(path);
        f << "# first label\n# second label\n" << S0045 << "\n# orphan\n\n" << S0045;
    }
    const auto blocks = read_cado_blocks(path);
    CHECK(blocks.size() == 2);
    if (blocks.size() == 2) {
        CHECK(blocks[0].first == "second label" && blocks[1].first == "orphan");
        CHECK(blocks[0].second.at("skew").as_double() == 3107378.891);
        CHECK(cado_poly_text(blocks[0].second) == S0045);
    }
    unlink(path.c_str());
    printf("readers: raw rules, iter_sopt on 1,001 C188 pairs, read_cado_blocks\n");
}

void check_rows()
{
    std::vector<Json> polys = read_raw(S0045);
    CHECK(polys.size() == 1);
    if (polys.empty())
        return;
    /* content 6 in f: normalize_row divides it out and multiplies source_content */
    Json p = polys[0];
    for (int i = 0; i <= 5; i++) {
        const std::string k = "c" + std::to_string(i);
        Mpz c = p.at(k).as_mpz();
        mpz_mul_ui(c, c, 6);
        p.set(k, Json::integer(c));
    }
    p.set("skew", Json::number(1234.5));
    Json row = Json::object();
    row.set("search", Json::string("s0001"));
    row.set("poly", p);
    row.set("source_content", Json::integer(5));
    const Json norm = normalize_row(row);
    CHECK(norm.at("source_content").as_int() == 30);
    CHECK(cado_poly_text(norm.at("poly")) == std::string(S0045).replace(std::string(S0045).find("3107378.891"), 11,
                                                                         "1234.5"));
    std::string keys;
    for (const auto &m : norm.members())
        keys += m.first + " ";
    CHECK(keys == "search poly source_content ");
    /* unique_rows keeps the first of each text; sorted_by_score is stable */
    std::vector<Json> rows;
    for (int i = 0; i < 5; i++) {
        Json r = norm;
        r.set("rank", Json::integer(i));
        r.set("score", Json::number(i == 1 || i == 3 ? 2.0 : 1.0));
        if (i >= 3) {
            Json q = r.at("poly");
            q.set("skew", Json::number(99.0));
            r.set("poly", q);
        }
        rows.push_back(r);
    }
    const std::vector<Json> u = unique_rows(rows);
    CHECK(u.size() == 2 && u[0].at("rank").as_int() == 0 && u[1].at("rank").as_int() == 3);
    const std::vector<Json> s = sorted_by_score(rows);
    CHECK(s.size() == 5);
    if (s.size() == 5) {
        const int want[5] = {1, 3, 0, 2, 4};
        for (int i = 0; i < 5; i++)
            CHECK(s[i].at("rank").as_int() == want[i]);
    }
    ScoreBounds b;
    CHECK(score_bounds("job:32,33,15,50000000", b));
    CHECK(b.Bf == 0x1p33 && b.Bg == 0x1p32 && b.area == 0x1p29 * 5e7);
    CHECK(py_str(b.Bf) == "8589934592.0" && py_str(b.area) == "2.68435456e+16");
    CHECK(!score_bounds("default", b));
    for (const char *bad : {"job:32,33,15", "lp:32,33,15,1", "job:32,33,x,1", "job:0,0,15,1", "job:3000,33,15,1"}) {
        bool threw = false;
        try {
            score_bounds(bad, b);
        } catch (const RunError &) {
            threw = true;
        }
        CHECK(threw);
    }
    printf("rows: normalize_row, unique_rows, stable score order, score bounds\n");
}

void check_content_seeds()
{
    /* the C188 run's seeds s0021 and s0045 and their derived seeds */
    const std::string s0021 =
        std::string("n: 10853022400234339628541630780419541874592072864346207074696886454553515207304572996059929771889969"
                    "774298549799299273829405433805547976775299577722236678081255850553085143475951798036515427\n") +
        "Y0: -2391950626493070597762719433449331857\nY1: 340469813747404858474301\n"
        "c0: -12848621331312697616597763195863785850700966\nc1: -940120331381808785298872807377206525\n"
        "c2: 802388146523331865776306737009\nc3: 10869949625017641720202\nc4: -2132121265517808\n"
        "c5: -4989600\nskew: 14559080.493\n";
    const std::string d2 =
        std::string("n: 10853022400234339628541630780419541874592072864346207074696886454553515207304572996059929771889969"
                    "774298549799299273829405433805547976775299577722236678081255850553085143475951798036515427\n") +
        "Y0: -2391950626493070597762719433449331857\nY1: 340469813747404858474301\n"
        "c0: -6424310665656348808298881597931892925350483\nc1: -1666035478937439691530796120413269191\n"
        "c2: 401194243496572806590582605655\nc3: 5434974812508820860101\nc4: -1066060632758904\nc5: -2494800\n";
    const std::string d3 =
        std::string("n: 10853022400234339628541630780419541874592072864346207074696886454553515207304572996059929771889969"
                    "774298549799299273829405433805547976775299577722236678081255850553085143475951798036515427\n") +
        "Y0: -2082350320519865275828495511885914346\nY1: 233620022430598752704779\n"
        "c0: 14159560363588855516645561157846384672538\nc1: 627157314253385243409075701628214359\n"
        "c2: -28449131660179632729124391023\nc3: -799960844991146003643\nc4: 3662847360407088\nc5: -15523200\n";
    struct Case {
        std::string parent, derived;
        long d, u, v;
    } cases[] = {{s0021, d2, 2, 1, 0}, {S0045, d3, 3, -1, 1}};
    for (const Case &c : cases) {
        const std::vector<Json> p = read_raw(c.parent);
        CHECK(p.size() == 1);
        if (p.empty())
            continue;
        Json parent = p[0];
        const std::vector<ContentSeed> seeds = content_seeds(parent, parent.at("n").as_mpz());
        CHECK(seeds.size() == 1);
        if (seeds.size() != 1)
            continue;
        CHECK(mpz_cmp_si(seeds[0].d.get(), c.d) == 0 && mpz_cmp_si(seeds[0].u0.get(), c.u) == 0 &&
              mpz_cmp_si(seeds[0].v0.get(), c.v) == 0);
        CHECK(cado_poly_text(seeds[0].poly) == c.derived);
        validate_poly(seeds[0].poly);
    }
    printf("content seeds: the C188 run's s0021_d2 and s0045_d3\n");
}

bool file_exists(const std::string &p)
{
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}

void check_rundir()
{
    const std::string dir = OUT + "/test_driver.run";
    if (system(("rm -rf '" + dir + "'").c_str()) != 0)
        CHECK(false);
    {
        RunDir run(dir);
        bool locked = false;
        try {
            RunDir again(dir);
        } catch (const RunError &e) {
            locked = std::string(e.what()).find("another polyselect") != std::string::npos;
        }
        CHECK(locked);
        Json sig = Json::object();
        sig.set("input", Json::string("abc"));
        FILE *null_out = fopen("/dev/null", "w");
        CHECK(!run.done("step", sig, {"a.txt", "b.txt"}, null_out));
        run.write_partial("a.txt", "alpha\n");
        run.write_partial("b.txt", "beta\n");
        run.commit("step", sig, {"a.txt", "b.txt"}, 1.5);
        CHECK(file_exists(dir + "/a.txt") && !file_exists(dir + "/a.txt.partial"));
        CHECK(run.output_digest("step", "b.txt") == sha256_hex("beta\n"));
        CHECK(run.done("step", sig, {"a.txt", "b.txt"}, null_out));
        /* another signature, a changed output, a missing output: the step reruns */
        Json other = sig;
        other.set("input", Json::string("abd"));
        CHECK(!run.done("step", other, {"a.txt", "b.txt"}, null_out) && !file_exists(dir + "/checkpoints/step.json"));
        run.write_partial("a.txt", "alpha\n");
        run.write_partial("b.txt", "beta\n");
        run.commit("step", sig, {"a.txt", "b.txt"}, 1.5);
        run.write_atomic("b.txt", "BETA\n");
        CHECK(!run.done("step", sig, {"a.txt", "b.txt"}, null_out));
        fclose(null_out);
        check_run_config(run, "legacy-v1", "build-1", false);
        check_run_config(run, "legacy-v1", "build-1", false);
        bool refused = false;
        try {
            check_run_config(run, "legacy-v1", "build-2", false);
        } catch (const RunError &) {
            refused = true;
        }
        CHECK(refused);
        /* allowed, another build is recorded once */
        FILE *saved = stderr;
        stderr = fopen("/dev/null", "w");
        check_run_config(run, "legacy-v1", "build-2", true);
        check_run_config(run, "legacy-v1", "build-2", true);
        fclose(stderr);
        stderr = saved;
        const Json config = Json::parse(read_file(dir + "/config.json"));
        CHECK(config.at("build").as_string() == "build-1" && config.at("continued_by").items().size() == 1 &&
              config.at("continued_by").items()[0].as_string() == "build-2");
        refused = false;
        try {
            check_run_config(run, "canonical-v1", "build-1", true);
        } catch (const RunError &) {
            refused = true;
        }
        CHECK(refused);
    }
    RunDir reopened(dir); /* the lock went with the first */
    if (system(("rm -rf '" + dir + "'").c_str()) != 0)
        CHECK(false);
    printf("run directory: lock, commit, done, config\n");
}

/* the e0 ranking's key under both policies, and the policy a command picks for a run */
void check_policies()
{
    std::ifstream in("fixtures/numeric/c188_e0_sample.txt");
    CHECK(bool(in));
    std::vector<SoptPair> pairs;
    SoptHeaders headers;
    iter_sopt(
        in,
        [&](SoptPair &&p) {
            if (pairs.size() < 50)
                pairs.push_back(std::move(p));
        },
        headers);
    CHECK(pairs.size() == 50);
    /* legacy-v1: exp_E as printed, then the input number; canonical-v1: exp_E, then the
       raw text, whatever the numbers */
    std::vector<E0Key> legacy, canonical;
    for (size_t i = 0; i < pairs.size(); i++) {
        legacy.push_back(e0_key(pairs[i], (long long)i + 1, false));
        canonical.push_back(e0_key(pairs[i], (long long)(pairs.size() - i), true));
        CHECK(legacy.back().text.empty() && canonical.back().text == cado_poly_text(pairs[i].raw));
    }
    std::sort(legacy.begin(), legacy.end());
    std::sort(canonical.begin(), canonical.end());
    for (size_t i = 1; i < legacy.size(); i++) {
        CHECK(legacy[i - 1].exp_E < legacy[i].exp_E ||
              (legacy[i - 1].exp_E == legacy[i].exp_E && legacy[i - 1].id < legacy[i].id));
        CHECK(canonical[i - 1].exp_E < canonical[i].exp_E ||
              (canonical[i - 1].exp_E == canonical[i].exp_E && canonical[i - 1].text < canonical[i].text));
    }
    E0Key a, b;
    a.exp_E = b.exp_E = 50.25;
    a.text = "n: 1\nY0: 2\n";
    b.text = "n: 1\nY0: 1\n";
    a.id = 1;
    b.id = 2;
    CHECK(b < a && !(a < b));

    const std::string dir = OUT + "/test_driver.policy";
    if (system(("rm -rf '" + dir + "'").c_str()) != 0)
        CHECK(false);
    {
        RunDir run(dir);
        bool unknown = false;
        try {
            check_run_config(run, "legacy-v2", "build-1", false);
        } catch (const RunError &) {
            unknown = true;
        }
        CHECK(unknown && !file_exists(dir + "/config.json"));
        CHECK(check_run_config(run, "canonical-v1", "build-1", false) == "canonical-v1");
        CHECK(check_run_config(run, "", "build-1", false) == "canonical-v1" &&
              check_run_config(run, "canonical-v1", "build-1", false) == "canonical-v1");
        CHECK(!run_uses_stock_sopt(run));
        bool other_sopt = false;
        try {
            check_run_config(run, "", "build-1", false, true);
        } catch (const RunError &) {
            other_sopt = true;
        }
        CHECK(other_sopt && !run_uses_stock_sopt(run));
        bool other = false;
        try {
            check_run_config(run, "legacy-v1", "build-1", false);
        } catch (const RunError &) {
            other = true;
        }
        CHECK(other);
    }
    if (system(("rm -rf '" + dir + "'").c_str()) != 0)
        CHECK(false);
    {
        RunDir run(dir);
        CHECK(check_run_config(run, "", "build-1", false, true) == "legacy-v1");
        CHECK(run_uses_stock_sopt(run));
        CHECK(check_run_config(run, "", "build-1", false) == "legacy-v1");
        CHECK(run_uses_stock_sopt(run));
    }
    if (system(("rm -rf '" + dir + "'").c_str()) != 0)
        CHECK(false);
    printf("policies: the e0 key's two orders; a run keeps the policy it started with\n");
}

// report.txt's realizable-skew line (src/driver/skew_note.cpp). The lattice reaches a skew
// of only about (2^logI/J)q, so the line says whether the winner is inside that and, if not,
// how far it leads the best finalist that is. It is advisory and changes no ranking, so the
// point of this check is all six branches and the exact text: within the ceiling, within the
// measured flat region, below the skew floor, a lead over the best finalist under the ceiling,
// only the winner's own rows under it, and nothing under it at all.
void check_skew_note()
{
    // one finalist: its score, its skew, and the Y1 that tells its polynomial from another's.
    // validated holds the same polynomial once per skew configuration, so rows that share Y1
    // are one polynomial and must not be compared against each other.
    auto row = [](const char *score, const char *skew, const char *y1) {
        return std::string("{\"score\": ") + score + ", \"poly\": {\"skew\": " + skew +
               ", \"Y0\": 1, \"Y1\": " + y1 + ", \"c0\": 1, \"c1\": 1, \"c2\": 1, \"c3\": 1," +
               " \"c4\": 1, \"c5\": 1}}";
    };
    auto pool = [](const std::vector<std::string> &rows) {
        std::string text = "[";
        for (size_t i = 0; i < rows.size(); i++)
            text += (i ? ", " : "") + rows[i];
        return Json::parse(text + "]").items();
    };
    // lattice 16,32768 at qmin 8e7: 2^16/32768 * 8e7 = 1.6e8, as3366_c208's geometry
    const std::string lat = "16,32768", qb = "80000000,500000000,7";
    const std::string head = "Realizable skew at qmin ((2^logI/J)q): 1.6e+08; winner skew ";

    // a winner the lattice can realize: the line says so and stops
    CHECK(realizable_skew_note(pool({row("100.0", "100000000.0", "7"), row("99.5", "99110000.0", "9")}), lat,
                               qb) == head + "1e+08, 0.625x it (within it)");

    // above the ceiling: the lead is over the best-scoring row under it, not the first
    CHECK(realizable_skew_note(pool({row("100.0", "551600000.0", "7"), row("98.0", "99110000.0", "9"),
                                     row("99.5", "99110000.0", "11")}),
                               lat, qb) ==
          head + "5.516e+08, 3.447x it; lead over the best finalist under it (skew 9.911e+07): 0.503%");

    // the winner's own lower-skew configuration (same Y1) is the winner, not a rival
    CHECK(realizable_skew_note(pool({row("100.0", "551600000.0", "7"), row("99.5", "100000000.0", "7")}), lat,
                               qb) == head + "5.516e+08, 3.447x it (above it; only the winner's own lower-skew rows are under it)");

    // the other absent-flat case: nothing at all under the ceiling, not even the winner
    CHECK(realizable_skew_note(pool({row("100.0", "551600000.0", "7"), row("99.5", "400000000.0", "9")}), lat,
                               qb) == head + "5.516e+08, 3.447x it (above it; nothing in the pool is under it)");

    // just above the ceiling but inside the measured flat region: no lead, no alarm
    CHECK(realizable_skew_note(pool({row("100.0", "240000000.0", "7"), row("99.5", "99110000.0", "9")}), lat,
                               qb) == head + "2.4e+08, 1.5x it (above it, but within the measured flat region, which reaches about 2x)");

    // The two quiet verdicts overlap on the small tiers, whose ceilings (0.8e6-1.6e6 in
    // polyselect-defaults.json) sit entirely below the 2e6 floor, so a winner can be inside the
    // flat region AND under the floor at once. The flat region must win, being the calibrated
    // statement: ceiling 1.2e6, winner 1.9e6, 1.583x it, both branches eligible.
    CHECK(realizable_skew_note(pool({row("100.0", "1900000.0", "7"), row("99.5", "1100000.0", "9")}), lat,
                               "600000,500000000,7") ==
          "Realizable skew at qmin ((2^logI/J)q): 1.2e+06; winner skew 1.9e+06, 1.583x it"
          " (above it, but within the measured flat region, which reaches about 2x)");

    // far above a tiny ceiling, but a skew this low never binds (cuda-sieve --auto's 2e6)
    CHECK(realizable_skew_note(pool({row("100.0", "1000000.0", "7"), row("99.5", "900.0", "9")}), lat,
                               "1000,500000000,7") ==
          "Realizable skew at qmin ((2^logI/J)q): 2000; winner skew 1e+06, 500x it"
          " (above it, but a skew this low does not bind)");

    // nothing to say without a lattice, with an unusable band, or with no finalists
    const std::vector<Json> one = pool({row("100.0", "551600000.0", "7")});
    CHECK(realizable_skew_note(one, "", qb).empty());
    CHECK(realizable_skew_note(one, lat, "").empty());
    CHECK(realizable_skew_note(one, lat, "500000000,80000000,7").empty());
    CHECK(realizable_skew_note({}, lat, qb).empty());
    printf("realizable skew: report.txt's line, its six branches and the winner's own rows\n");
}

} // namespace


int main(int, char **argv)
{
    const std::string self = argv[0];
    const size_t slash = self.rfind('/');
    if (slash != std::string::npos)
        OUT = self.substr(0, slash);
    check_sha256();
    check_json();
    check_readers();
    check_rows();
    check_content_seeds();
    check_rundir();
    check_policies();
    check_skew_note();
    return check_done("test_driver");
}

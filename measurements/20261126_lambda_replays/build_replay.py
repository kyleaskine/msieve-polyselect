"""Compile a measurement-only pipeline overlay against the existing driver objects."""
import hashlib
from pathlib import Path
import shlex
import subprocess

build = Path("build/20261126-overnight")
source = Path("src/driver/pipeline_cmd.cpp").read_text()


def change(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}")
    source = source.replace(old, new)


change("using Exec = PipelineExec;", """using Exec = PipelineExec;

/* These switches are only exposed by the separate measurement binary. */
bool lambda_replay = false;
bool prepare_lambda = false;
bool allow_saved_breadth_scores = false;""")

change("""    for (size_t i = 0; i < pairs.size(); i++)
        keys.push_back({{pairs[i].opt.at("exp_E").as_double(), msieve_ms_line(pairs[i].opt)}, i});""",
"""    for (size_t i = 0; i < pairs.size(); i++) {
        double value = pairs[i].opt.at("exp_E").as_double();
        if (lambda_replay) {
            const Mpz raw = pairs[i].raw.at("c5").as_mpz();
            const Mpz opt = pairs[i].opt.at("c5").as_mpz();
            if (!raw.sign() || !opt.sign() || !mpz_divisible_p(opt, raw))
                throw RunError("effort-50 leading coefficients have no nonzero integer multiplier");
            Mpz multiplier;
            mpz_divexact(multiplier, opt, raw);
            value += 0.1 * std::log2(std::abs(mpz_get_d(multiplier)));
        }
        keys.push_back({{value, msieve_ms_line(pairs[i].opt)}, i});
    }""")
change('    sig.set("count", Json::integer(S.seeds));',
       '''    sig.set("count", Json::integer(S.seeds));
    if (lambda_replay)
        sig.set("seed_log2_abs_lambda_weight", Json::number(0.1));''')
change('    for (const Seed &seed : seeds) {\n        Job j;',
       '''    std::set<std::string> saved_breadth;
    if (allow_saved_breadth_scores && phase == "breadth") {
        for (const Json &row : Json::parse(read_file(run_.path("replay/saved_breadth_scores.json"))).items())
            saved_breadth.insert(row.at("search").as_string());
    }
    for (const Seed &seed : seeds) {
        if (saved_breadth.count(seed.search))
            continue;
        Job j;'''.replace('        for (const Json &row : Json::parse(read_file(run_.path("replay/saved_breadth_scores.json"))).items())', '        const Json list = Json::parse(read_file(run_.path("replay/saved_breadth_scores.json")));\n        for (const Json &row : list.items())'))
change('    size_t completed = 0;\n    for (const Job &j : jobs)',
       '    size_t completed = saved_breadth.size();\n    for (const Job &j : jobs)')
change('        extra.set("searches", Json::integer((long long)jobs.size()));',
       '        extra.set("searches", Json::integer((long long)(jobs.size() + saved_breadth.size())));')
change('    for (const Seed &seed : seeds) {\n        const auto blocks =',
       '    for (const Seed &seed : seeds) {\n        if (saved_breadth.count(seed.search))\n            continue;\n        const auto blocks =')
change('''    const std::vector<Seed> seeds = make_seeds();
    std::vector<Json> rows = search(seeds, "breadth", S.maxcells, false, true, "");
    std::vector<Json> ranked = score("breadth", rows, false, S.params, !S.lattice.empty());''',
'''    const std::vector<Seed> seeds = make_seeds();
    if (prepare_lambda)
        return;
    struct stat cached_stat;
    allow_saved_breadth_scores = lambda_replay &&
        stat(run_.path("replay/saved_breadth_scores.json").c_str(), &cached_stat) == 0;
    std::vector<Json> rows = search(seeds, "breadth", S.maxcells, false, true, "");
    std::vector<Json> ranked = score("breadth", rows, false, S.params, !S.lattice.empty());
    if (allow_saved_breadth_scores) {
        const Json saved = Json::parse(read_file(run_.path("replay/saved_breadth_scores.json")));
        for (const Json &row : saved.items())
            ranked.push_back(row);
        Json combined = Json::array();
        for (const Json &row : sorted_by_score(ranked))
            combined.push(row);
        run_.write_atomic("scores/breadth_combined.json", combined.dump() + "\\n");
        allow_saved_breadth_scores = false;
    }''')
change('''        if (selected.empty())
            continue;
        for (Json &r : search(selected, "murphy",''',
'''        if (selected.empty())
            continue;
        if (lambda_replay && !from_depth) {
            std::vector<Seed> missing;
            for (const Seed &s : selected) {
                struct stat st;
                if (stat(run_.path("breadth/" + s.search + ".pool").c_str(), &st))
                    missing.push_back(s);
            }
            if (!missing.empty())
                search(missing, "breadth", S.maxcells, false, true, "");
        }
        for (Json &r : search(selected, "murphy",''')
change('''        const int r = parse_pipeline_arg(argc, argv, i, s, x, given, "polyselect ropt");''',
'''        if (a == "--lambda-replay" || a == "--prepare-lambda") {
            lambda_replay = true;
            prepare_lambda = a == "--prepare-lambda";
            continue;
        }
        const int r = parse_pipeline_arg(argc, argv, i, s, x, given, "polyselect ropt");''')
change('run_pipeline(run, s, x, policy, PipelineInput::Import);',
       'run_pipeline(run, s, x, policy, lambda_replay ? PipelineInput::Stream : PipelineInput::Import);')

overlay = build / "pipeline_cmd.cpp"
overlay.write_text(source)
commands = subprocess.check_output(
    ["make", "-n", "-W", "src/driver/pipeline_cmd.cpp"], text=True).splitlines()
compile_args = shlex.split(next(line for line in commands if " -c src/driver/pipeline_cmd.cpp " in line))
link_args = shlex.split(next(line for line in commands if " -o build/polyselect " in line))
object_path = "build/src/driver/pipeline_cmd.o"
target = build / "polyselect-lambda"
for args in (compile_args, link_args):
    args[args.index(object_path)] = str(build / "pipeline_cmd.o")
compile_args[compile_args.index("src/driver/pipeline_cmd.cpp")] = str(overlay)
link_args[link_args.index("build/polyselect")] = str(target)
subprocess.run(compile_args, check=True)
subprocess.run(link_args, check=True)
for path in (build / "polyselect", overlay, target):
    print(hashlib.file_digest(path.open("rb"), "sha256").hexdigest(), path)

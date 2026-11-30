#include "driver/steps.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "driver/sopt_run.h"
#include "driver/progress.h"

namespace ps {

void run_sopt_step(RunDir &run, const std::string &step, const Json &input_sig, const std::string &input_rel,
                   const std::string &output_rel, unsigned effort, const SoptStepExec &x, size_t total)
{
    const bool stock_sopt = run_uses_stock_sopt(run);
    Json sig = input_sig;
    sig.set("stock_sopt", Json::boolean(stock_sopt));
    RunProgress *ui = run.progress();
    const char *label = "Stage 2 size optimization";
    if (run.done(step, sig, {output_rel})) {
        if (ui && total) {
            ui->update(RunProgress::pipeline, label, true, "effort %u, %zu/%zu inputs (reused)", effort, total, total);
            ui->finish(RunProgress::pipeline);
        }
        return;
    }
    run.status(step);
    const std::string log_path = run.path("logs/" + step + ".log");
    run.say("running %s (log: %s)\n", step.c_str(), log_path.c_str());
    const double start = wall_now();
    std::ifstream in(run.path(input_rel));
    if (!in)
        throw std::runtime_error(run.path(input_rel) + ": can't open");
    const std::string tmp = run.path(RunDir::partial(output_rel));
    FILE *out = fopen(tmp.c_str(), "wb");
    if (!out)
        throw std::runtime_error(tmp + ": " + strerror(errno));
    FILE *log = nullptr;
    try {
        log = run.open_log(step);
    } catch (...) {
        fclose(out);
        throw;
    }
    SoptRunOptions so;
    so.effort = effort;
    so.threads = x.threads;
    so.cpu = x.cpu;
    so.require_gpu = !x.cpu;
    so.recover_roots = !stock_sopt;
    so.header = false;
    so.gpu.dev = x.dev;
    so.gpu.slice = x.slice;
    if (ui && total) {
        ui->update(RunProgress::pipeline, label, true, "effort %u, 0/%zu inputs", effort, total);
        so.progress = [&](size_t done, const char *phase, size_t items, size_t count) {
            if (phase)
                ui->update(RunProgress::pipeline, label, false, "effort %u, %zu/%zu inputs, %s %zu/%zu",
                           effort, done, total, phase, items, count);
            else
                ui->update(RunProgress::pipeline, label, false, "effort %u, %zu/%zu inputs", effort, done, total);
        };
    }
    const int status = sopt_run(so, in, out, log);
    const bool closed = fclose(out) == 0;
    const bool log_closed = fclose(log) == 0;
    if (status == 2 || !closed || !log_closed)
        throw std::runtime_error(step + " failed on the GPU or writing its output; see " + log_path);
    if (status)
        throw RunError(step + " failed; see " + log_path);
    run.say("%s: %.1f s\n", step.c_str(), wall_seconds_since(start));
    run.commit(step, sig, {output_rel}, wall_seconds_since(start));
    if (ui && total) {
        ui->update(RunProgress::pipeline, label, true, "effort %u, %zu/%zu inputs", effort, total, total);
        ui->finish(RunProgress::pipeline);
    }
}

size_t check_sopt_output(const std::string &path, Mpz &n, bool have_n, long long expected,
                         const std::function<void(SoptPair &&)> &emit)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error(path + ": can't open");
    size_t count = 0;
    SoptHeaders headers;
    iter_sopt(
        in,
        [&](SoptPair &&p) {
            if (!have_n) {
                if (const Json *pn = p.opt.find("n")) {
                    n = pn->as_mpz();
                    have_n = true;
                }
            }
            validate_poly(p.raw, have_n ? &n : nullptr);
            validate_poly(p.opt, have_n ? &n : nullptr);
            if (!p.opt.has("skew"))
                throw RunError(path + ": a pair without a skew");
            count++;
            emit(std::move(p));
        },
        headers);
    if (!count || count != headers.opt || count != headers.raw || (expected >= 0 && (long long)count != expected))
        throw RunError(path + ": incomplete sopt output: " + std::to_string(count) + " pairs, " +
                       std::to_string(headers.raw) + "/" + std::to_string(headers.opt) + " headers, expected " +
                       std::to_string(expected));
    return count;
}

} // namespace ps

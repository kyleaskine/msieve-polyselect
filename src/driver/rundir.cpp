#include "driver/rundir.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#include "core/diagnostic.h"
#include "core/sha256.h"
#include "driver/progress.h"

namespace ps {

namespace {

std::string parent_of(const std::string &path)
{
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? "." : slash == 0 ? "/" : path.substr(0, slash);
}

void rename_synced(const std::string &from, const std::string &to)
{
    if (rename(from.c_str(), to.c_str()))
        throw std::runtime_error("rename " + from + " to " + to + ": " + strerror(errno));
    sync_path(parent_of(to), true);
}

} // namespace

void sync_path(const std::string &path, bool directory)
{
    const int fd = open(path.c_str(), directory ? O_RDONLY | O_DIRECTORY : O_RDONLY);
    if (fd < 0)
        throw std::runtime_error(path + ": " + strerror(errno));
    const int r = fsync(fd);
    const int e = errno;
    close(fd);
    if (r)
        throw std::runtime_error("fsync " + path + ": " + strerror(e));
}

double wall_now()
{
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

double wall_seconds_since(double start)
{
    return wall_now() - start;
}

void crash_point(const std::string &step, const char *point)
{
    static const char *const interrupt = getenv("POLYSELECT_INTERRUPT_AT");
    if (interrupt && step + ":" + point == interrupt) {
        diagnostic("polyselect: Ctrl-C injected at %s:%s\n", step.c_str(), point);
        raise(SIGINT);
    }
    static const char *const want = getenv("POLYSELECT_CRASH_AT");
    if (!want || step + ":" + point != want)
        return;
    diagnostic("polyselect: crash injected at %s:%s\n", step.c_str(), point);
    fflush(nullptr);
    raise(SIGKILL);
}

RunDir::RunDir(const std::string &dir, RunProgress *progress, FILE *messages, Lock mode)
    : dir_(dir), progress_(progress), messages_(messages)
{
    while (dir_.size() > 1 && dir_.back() == '/')
        dir_.pop_back();
    if (mode == Lock::Acquire)
        lock();
}

void RunDir::lock()
{
    if (locked())
        return;
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    if (ec)
        throw RunError(dir_ + ": " + ec.message());
    lock_fd_ = open(path(".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (lock_fd_ < 0)
        throw RunError(path(".lock") + ": " + strerror(errno));
    if (flock(lock_fd_, LOCK_EX | LOCK_NB)) {
        const int e = errno;
        close(lock_fd_);
        lock_fd_ = -1;
        throw RunError(e == EWOULDBLOCK ? "another polyselect is using " + dir_ : path(".lock") + ": " + strerror(e));
    }
}

RunDir::~RunDir()
{
    if (lock_fd_ >= 0)
        close(lock_fd_); /* releases the lock */
}

void RunDir::make_dirs(const std::string &rel)
{
    std::error_code ec;
    std::filesystem::create_directories(path(rel), ec);
    if (ec)
        throw std::runtime_error(path(rel) + ": " + ec.message());
}

void RunDir::write_atomic(const std::string &rel, const std::string &content)
{
    const std::string final_path = path(rel), tmp = final_path + ".tmp";
    make_dirs(parent_of(rel));
    FILE *f = fopen(tmp.c_str(), "wb");
    if (!f)
        throw std::runtime_error(tmp + ": " + strerror(errno));
    const bool wrote = fwrite(content.data(), 1, content.size(), f) == content.size();
    const bool flushed = fflush(f) == 0 && fsync(fileno(f)) == 0;
    const int e = errno;
    if (fclose(f) || !wrote || !flushed)
        throw std::runtime_error(tmp + ": " + strerror(e));
    rename_synced(tmp, final_path);
}

void RunDir::write_partial(const std::string &rel, const std::string &content)
{
    make_dirs(parent_of(rel));
    const std::string p = path(partial(rel));
    FILE *f = fopen(p.c_str(), "wb");
    if (!f)
        throw std::runtime_error(p + ": " + strerror(errno));
    const bool wrote = fwrite(content.data(), 1, content.size(), f) == content.size();
    if (fclose(f) || !wrote)
        throw std::runtime_error(p + ": write error");
}

void RunDir::status(const std::string &stage, const Json &extra)
{
    Json s = Json::object();
    s.set("stage", Json::string(stage));
    s.set("updated", Json::number(wall_now()));
    for (const auto &m : extra.members())
        s.set(m.first, m.second);
    std::lock_guard<std::mutex> lock(status_mutex_);
    write_atomic("status.json", s.dump() + "\n");
}

void RunDir::say(const char *format, ...)
{
    va_list args;
    va_start(args, format);
    if (progress_)
        progress_->message(messages_, format, args);
    else {
        vfprintf(messages_, format, args);
        fflush(messages_);
    }
    va_end(args);
}

FILE *RunDir::open_log(const std::string &step)
{
    const std::string rel = "logs/" + step + ".log";
    make_dirs(parent_of(rel));
    FILE *f = fopen(path(rel).c_str(), "w");
    if (!f)
        throw std::runtime_error(path(rel) + ": " + strerror(errno));
    return f;
}

bool RunDir::done(const std::string &step, const Json &signature, const std::vector<std::string> &outputs, FILE *out)
{
    const std::string marker = path("checkpoints/" + step + ".json");
    struct stat st;
    if (stat(marker.c_str(), &st))
        return false;
    bool same = false;
    try {
        const Json rec = Json::parse(read_file(marker));
        same = rec.at("signature") == signature;
        const Json &digests = rec.at("outputs");
        same = same && digests.members().size() == outputs.size();
        for (size_t i = 0; same && i < outputs.size(); i++) {
            const Json *d = digests.find(outputs[i]);
            same = d && d->type() == Json::String && stat(path(outputs[i]).c_str(), &st) == 0 &&
                   S_ISREG(st.st_mode) && sha256_file(path(outputs[i])) == d->as_string();
        }
    } catch (const std::exception &) {
        same = false; /* an unreadable record: the step reruns */
    }
    const char *message = same ? "reusing %s\n" : "rebuilding %s: its inputs, settings or outputs changed\n";
    if (out)
        fprintf(out, message, step.c_str());
    else
        say(message, step.c_str());
    if (same)
        return true;
    if (unlink(marker.c_str()) && errno != ENOENT)
        throw std::runtime_error(marker + ": " + strerror(errno));
    return false;
}

void RunDir::commit(const std::string &step, const Json &signature, const std::vector<std::string> &outputs,
                    double seconds)
{
    Json digests = Json::object();
    for (const std::string &rel : outputs) {
        const std::string tmp = path(partial(rel));
        sync_path(tmp, false);
        digests.set(rel, Json::string(sha256_file(tmp)));
    }
    crash_point(step, "before-rename");
    for (size_t i = 0; i < outputs.size(); i++) {
        rename_synced(path(partial(outputs[i])), path(outputs[i]));
        if (i == 0 && outputs.size() > 1)
            crash_point(step, "mid-rename");
    }
    crash_point(step, "before-checkpoint");
    Json rec = Json::object();
    rec.set("signature", signature);
    rec.set("outputs", digests);
    rec.set("seconds", Json::number(seconds));
    write_atomic("checkpoints/" + step + ".json", rec.dump() + "\n");
    crash_point(step, "after-checkpoint");
}

std::string RunDir::output_digest(const std::string &step, const std::string &rel) const
{
    const Json rec = Json::parse(read_file(path("checkpoints/" + step + ".json")));
    return rec.at("outputs").at(rel).as_string();
}

const char *const kLegacyV1 = "legacy-v1";
const char *const kCanonicalV1 = "canonical-v1";

static bool uses_stock_sopt(const Json &config)
{
    const Json *stock = config.find("stock_sopt");
    return stock && stock->as_bool();
}

bool run_uses_stock_sopt(const RunDir &run)
{
    return uses_stock_sopt(Json::parse(read_file(run.path("config.json"))));
}

void require_run_policy(const std::string &saved, const std::string &requested)
{
    if (!requested.empty() && requested != saved)
        throw RunError("the run uses ordering policy " + saved + ", not " + requested + "; use a new run directory");
}

std::string check_run_config(RunDir &run, const std::string &requested, const std::string &build,
                             bool allow_other_build, bool stock_sopt)
{
    if (!requested.empty() && requested != kLegacyV1 && requested != kCanonicalV1)
        throw RunError("unknown ordering policy " + requested + " (legacy-v1 or canonical-v1)");
    const std::string file = run.path("config.json");
    struct stat st;
    if (stat(file.c_str(), &st)) {
        const std::string policy = requested.empty() ? kLegacyV1 : requested;
        Json c = Json::object();
        c.set("policy", Json::string(policy));
        c.set("build", Json::string(build));
        if (stock_sopt)
            c.set("stock_sopt", Json::boolean(true));
        if (run.locked())
            run.write_atomic("config.json", c.dump() + "\n");
        return policy;
    }
    Json c;
    bool configured_stock;
    try {
        c = Json::parse(read_file(file));
        c.at("policy").as_string();
        c.at("build").as_string();
        configured_stock = uses_stock_sopt(c);
    } catch (const std::exception &e) {
        throw RunError(file + ": " + e.what());
    }
    const std::string policy = c.at("policy").as_string();
    const bool set_stock = stock_sopt && !configured_stock;
    /* A standalone stage 1 fixes the policy, then import may choose the sopt mode.
       An import may have produced e0.txt before committing its checkpoint. The
       integrated run fixes pipeline settings before doing any size optimization. */
    if (set_stock &&
        (!std::filesystem::exists(run.path("stage1/settings.json")) ||
         std::filesystem::exists(run.path("import/e0.txt")) ||
         std::filesystem::exists(run.path("checkpoints/sopt_e0.json")) ||
         std::filesystem::exists(run.path("settings.json"))))
        throw RunError("--stock-sopt requires a new run or a stage 1 directory before size optimization");
    require_run_policy(policy, requested);
    bool changed = set_stock;
    if (set_stock)
        c.set("stock_sopt", Json::boolean(true));
    if (c.at("build").as_string() != build) {
        if (!allow_other_build)
            throw RunError("the run was made by polyselect source " + c.at("build").as_string() +
                           ", and this is " + build +
                           "; a run from two builds isn't reproducible. Use a new run directory, or "
                           "--allow-other-build to continue it anyway");
        if (run.locked())
            diagnostic("polyselect: continuing a run made by source %s with source %s (--allow-other-build)\n",
                       c.at("build").as_string().c_str(), build.c_str());
        Json *later = c.find("continued_by");
        if (!later) {
            c.set("continued_by", Json::array());
            later = c.find("continued_by");
        }
        bool listed = false;
        for (const Json &b : later->items())
            listed = listed || b.as_string() == build;
        if (!listed) {
            later->push(Json::string(build));
            changed = true;
        }
    }
    if (changed && run.locked())
        run.write_atomic("config.json", c.dump() + "\n");
    return policy;
}

} // namespace ps

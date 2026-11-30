#include "driver/stream_e0.h"

#include <omp.h>
#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "core/sha256.h"
#include "driver/progress.h"
#include "driver/pyformats.h"
#include "driver/stage1_run.h"
#include "sopt/sopt_batch.h"
#include "sopt/sopt_gpu.h"
#include "sopt/sopt_output.h"

namespace ps {

namespace {

void crash_at(const char *point, unsigned unit_no)
{
    crash_at_unit("e0", point, unit_no);
}

/* reads bytes in place: a block's pairs without a copy into an istringstream */
struct MemBuf : std::streambuf {
    MemBuf(const char *p, size_t n)
    {
        char *b = const_cast<char *>(p);
        setg(b, b, b + n);
    }
};

/* where a block's pairs start: after its first line */
size_t body_at(const std::string &payload)
{
    const size_t nl = payload.find('\n');
    return nl == std::string::npos ? payload.size() : nl + 1;
}

} // namespace

E0Stream::E0Stream(RunDir &run, const Mpz &n, const s1::HitLog &hits, const std::vector<std::string> &ads,
                   long long extract, const StreamOptions &o)
    : run_(run), n_(n), hits_(hits), ads_(ads), extract_(extract), o_(o)
{
    run_.make_dirs("stream");
    run_.make_dirs("logs");
    const std::string path = run_.path("stream/e0.log");
    bool have_e = false;
    Unit pending;
    log_ = std::make_unique<FramedLog>(path, [&](const LogFrame &f) {
        auto corrupt = [&](const std::string &why) { FramedLog::corrupt(path, f.at, why); };
        const std::vector<std::string> w = split_words(f.head);
        if (f.type == 'E') {
            uint64_t idx, count, first;
            if (have_e)
                corrupt("two blocks in a row");
            if (w.size() == 5 && w[0] == "E")
                throw RunError(path + " has unmarked rotation candidates; finish with the original build or "
                                      "import the exported stage 1 hits into a new run");
            if (w.size() != 6 || w[0] != "E" || !parse_u64(w[1], idx) || !parse_u64(w[3], count) ||
                !parse_u64(w[4], first) || w[5] != "recovered")
                corrupt("a bad block header");
            if (idx != units_.size())
                corrupt("unit " + w[1] + " where unit " + std::to_string(units_.size()) + " was due");
            if (first != uniques_)
                corrupt("a block numbered from " + w[4] + " after " + std::to_string(uniques_) + " polynomials");
            pending = Unit();
            pending.idx = idx;
            pending.ad = w[2];
            pending.count = count;
            pending.first = first;
            pending.payload_at = f.payload_at;
            pending.payload_len = f.payload_len;
            pending.digest = f.sha256;
            have_e = true;
            return false;
        }
        if (f.type == 'F') {
            uint64_t idx, count;
            if (!have_e || w.size() != 5 || w[0] != "F" || !parse_u64(w[1], idx) || !parse_u64(w[3], count) ||
                idx != pending.idx || w[2] != pending.ad || count != pending.count || w[4] != pending.digest)
                corrupt("a done record that doesn't match its block");
            units_.push_back(pending);
            uniques_ += pending.count;
            have_e = false;
            return true;
        }
        corrupt("an unknown frame type");
        return false;
    });
    /* a prefix of stage 1's published units */
    if (units_.size() > hits.published())
        throw RunError(path + " has " + std::to_string(units_.size()) + " units, more than stage 1 published (" +
                       std::to_string(hits.published()) + "); it belongs to another run");
    for (const Unit &u : units_)
        if (u.ad != ads_.at(u.idx) || u.ad != hits.units().at(u.idx).ad)
            throw RunError(path + " has unit " + std::to_string(u.idx) + " with a_d " + u.ad + ", not stage 1's " +
                           ads_.at(u.idx) + "; it belongs to another run");
    for (uint64_t i = 0; i < units_.size(); i++)
        records_ += hits.units().at(i).count;
    slog_ = fopen(run_.path("logs/stream.log").c_str(), "a");
    if (!slog_)
        throw std::runtime_error(run_.path("logs/stream.log") + ": " + strerror(errno));
    if (log_->truncated())
        fprintf(slog_, "e0.log: dropped a torn tail of %llu bytes\n", (unsigned long long)log_->truncated());
    fprintf(slog_, "e0 stream: %zu units committed, %llu unique polynomials\n", units_.size(),
            (unsigned long long)uniques_);
    fflush(slog_);
}

E0Stream::~E0Stream()
{
    {
        std::lock_guard<std::mutex> lock(m_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable())
        thread_.join();
    if (slog_)
        fclose(slog_);
}

uint64_t E0Stream::units() const
{
    std::lock_guard<std::mutex> lock(m_);
    return units_.size();
}


void E0Stream::start()
{
    const bool left = units_.size() < ads_.size() && !(hits_.stopped() && units_.size() > hits_.stop_idx());
    if (!o_.cpu && left)
        open_gpu();
    if (!thread_.joinable())
        thread_ = std::thread([this] { loop(); });
}

void E0Stream::open_gpu()
{
    if (gpu_)
        return;
    SoptGpuOptions go;
    go.dev = o_.dev;
    go.slice = o_.slice;
    go.scratch_frac = o_.scratch_frac;
    SoptGpuOpen opened = SoptGpu::open(0, o_.batch, go);
    fputs(opened.report.c_str(), slog_);
    if (opened.broken)
        throw std::runtime_error("e0 stream: " + opened.why + "; a toolkit or driver problem");
    if (!opened.gpu)
        throw std::runtime_error("e0 stream: the GPU is unusable for size optimization (" + opened.why +
                                 "); --stream-cpu runs it on the CPU");
    gpu_ = std::move(opened.gpu);
    fprintf(slog_, "e0 stream: %s\n", gpu_->describe().c_str());
    fflush(slog_);
}

void E0Stream::publish(const s1::HitLog &hits)
{
    std::lock_guard<std::mutex> lock(m_);
    if (failure_)
        std::rethrow_exception(failure_);
    for (uint64_t i = published_.size(); i < hits.published(); i++)
        published_.push_back(hits.units().at(i));
    published_records_ = hits.published_polys();
    if (thread_.joinable() && published_records_)
        report_progress(records_, uniques_);
    cv_.notify_all();
}

void E0Stream::report_progress(uint64_t records, uint64_t uniques, bool force)
{
    RunProgress *ui = run_.progress();
    if (!ui || !published_records_)
        return;
    reported_records_ = std::max(reported_records_, records);
    reported_uniques_ = std::max(reported_uniques_, uniques);
    const char *label = "Stage 2 effort 0";
    if (input_complete_)
        ui->update(RunProgress::pipeline, label, force, "%llu/%llu hits, %llu unique optimized",
                   (unsigned long long)reported_records_, (unsigned long long)published_records_,
                   (unsigned long long)reported_uniques_);
    else
        ui->update(RunProgress::pipeline, label, force, "%llu queued, %llu/%llu published hits, %llu unique optimized",
                   (unsigned long long)(published_records_ - reported_records_),
                   (unsigned long long)reported_records_, (unsigned long long)published_records_,
                   (unsigned long long)reported_uniques_);
}

bool E0Stream::stopping() const
{
    std::lock_guard<std::mutex> lock(m_);
    return quit_ || g_stage1_hard_stop.load();
}

bool E0Stream::finish(bool input_complete)
{
    {
        std::lock_guard<std::mutex> lock(m_);
        final_ = true;
        input_complete_ = input_complete;
        if (units_.size() < published_.size())
            report_progress(records_, uniques_, true);
    }
    cv_.notify_all();
    if (thread_.joinable())
        thread_.join();
    else
        loop(); /* never started (--no-stream): the work happens here */
    std::lock_guard<std::mutex> lock(m_);
    const bool complete = units_.size() == published_.size();
    if (RunProgress *ui = run_.progress()) {
        if (complete)
            report_progress(records_, uniques_, true);
        ui->finish(RunProgress::pipeline);
    }
    if (failure_)
        std::rethrow_exception(failure_);
    return complete;
}

void E0Stream::loop()
{
    try {
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [&] { return quit_ || final_ || published_.size() > units_.size(); });
                if (quit_ || g_stage1_interrupts.load())
                    break;
                if (published_.size() <= units_.size()) {
                    if (final_)
                        break;
                    continue;
                }
            }
            round();
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock(m_);
        failure_ = std::current_exception();
        g_stage1_hard_stop = true; /* stage 1 stops at its next batch; finish() says why */
    }
    gpu_.reset(); /* sopt's VRAM and stack limit go back now */
}

std::vector<std::string> E0Stream::new_polys(const s1::LogUnit &u, uint64_t &records)
{
    /* the unit's records as stage1/hits.ms has them, read as polyselect import reads it */
    const std::vector<std::string> recs = hits_.read_unit(u);
    const std::string n_line = "n: " + n_.str() + "\n";
    std::string text;
    for (const std::string &r : recs)
        text += n_line + r + "\n";
    std::vector<std::string> out;
    RawPolyReader reader("stage1/hits.log unit " + std::to_string(u.idx), [&](Json &&p) {
        if (mpz_cmp(p.at("n").as_mpz().get(), n_.get()) != 0)
            throw RunError("stage1/hits.log unit " + std::to_string(u.idx) + " has a polynomial for another n");
        std::string t = cado_poly_text(p);
        Sha256 key;
        key.update(t);
        if (seen_.insert(key.digest()).second)
            out.push_back(std::move(t));
    });
    reader.feed(text.data(), text.size());
    reader.finish();
    records += recs.size();
    return out;
}

void E0Stream::add_to_pool(const std::string &payload, uint64_t first, uint64_t count, const std::string &where)
{
    /* index_e0's reading and checks (check_sopt_output), over this block's pairs */
    const size_t at = body_at(payload);
    MemBuf buf(payload.data() + at, payload.size() - at);
    std::istream in(&buf);
    SoptHeaders headers;
    uint64_t k = 0;
    iter_sopt(
        in,
        [&](SoptPair &&p) {
            validate_poly(p.raw, &n_);
            validate_poly(p.opt, &n_);
            if (!p.opt.has("skew"))
                throw RunError(where + ": a pair without a skew");
            E0Key key = e0_key(p, (long long)(first + k + 1), true);
            k++;
            if ((long long)pool_.size() < extract_ || key < *pool_.rbegin()) {
                pool_.insert(std::move(key));
                if ((long long)pool_.size() > extract_)
                    pool_.erase(std::prev(pool_.end()));
            }
        },
        headers);
    if (k != count || headers.raw != count || headers.opt != count)
        throw RunError(where + ": " + std::to_string(k) + " pairs, " + std::to_string(headers.raw) + "/" +
                       std::to_string(headers.opt) + " headers, " + std::to_string(count) + " expected");
}

void E0Stream::rebuild()
{
    if (rebuilt_)
        return;
    std::vector<s1::LogUnit> pub;
    {
        std::lock_guard<std::mutex> lock(m_);
        pub = published_;
    }
    if (pub.size() < units_.size())
        throw std::logic_error("e0 stream: rebuilt before its units were published");
    const double start = wall_now();
    uint64_t records = 0;
    for (const Unit &u : units_) {
        const std::vector<std::string> fresh = new_polys(pub[u.idx], records);
        if (fresh.size() != u.count)
            throw RunError("stream/e0.log unit " + std::to_string(u.idx) + " has " + std::to_string(u.count) +
                           " polynomials, but stage 1's unit gives " + std::to_string(fresh.size()) +
                           " new ones; it belongs to another run");
        const std::string payload = log_->read(u.payload_at, u.payload_len);
        if (sha256_hex(payload) != u.digest)
            throw RunError("stream/e0.log unit " + std::to_string(u.idx) + " changed since it was checked");
        add_to_pool(payload, u.first, u.count, "stream/e0.log unit " + std::to_string(u.idx));
    }
    rebuilt_ = true;
    if (!units_.empty()) {
        fprintf(slog_, "e0 stream: rebuilt the dedupe set and the pool from %zu units in %.1f s\n", units_.size(),
                wall_seconds_since(start));
        fflush(slog_);
    }
}

bool E0Stream::round()
{
    std::vector<s1::LogUnit> todo;
    {
        std::lock_guard<std::mutex> lock(m_);
        for (size_t i = units_.size(); i < published_.size(); i++)
            todo.push_back(published_[i]);
    }
    if (todo.empty())
        return false;
    rebuild();
    const double start = wall_now();

    /* the units this round takes: at least one, then while the new polynomials are few */
    struct Pending {
        s1::LogUnit u;
        std::vector<std::string> texts;
        uint64_t records = 0;
    };
    std::vector<Pending> take;
    size_t total = 0;
    for (const s1::LogUnit &u : todo) {
        if (!take.empty() && total >= o_.take)
            break;
        Pending p;
        p.u = u;
        p.texts = new_polys(u, p.records);
        total += p.texts.size();
        take.push_back(std::move(p));
    }

    /* the raw polynomials as sopt_e0 reads import/hits.poly */
    std::vector<PolyPair> raws, opts;
    raws.reserve(total);
    for (const Pending &p : take)
        for (const std::string &t : p.texts) {
            std::istringstream in(t + "\n");
            PolyPair pp;
            std::string err;
            if (read_poly_block(in, pp, err, ReadMode::Cado) <= 0)
                throw RunError("stage1/hits.log unit " + std::to_string(p.u.idx) + ": " + err);
            raws.push_back(std::move(pp));
        }
    if (stopping())
        return false;

    /* sopt e0, and s23_sopt's text numbered from the run's unique count. On the GPU each
       batch's text (CADO's expected stats, most of the host's work) is made while the
       next batch runs, as polyselect sopt's printer does; the CPU port keeps the threads
       busy itself. */
    const uint64_t first = uniques_;
    const uint64_t preceding_records = records_;
    uint64_t duplicate_records = 0;
    for (const Pending &p : take)
        duplicate_records += p.records - p.texts.size();
    auto progress = [&](size_t done) {
        if (run_.progress()) {
            std::lock_guard<std::mutex> lock(m_);
            report_progress(preceding_records + duplicate_records + done, first + done);
        }
    };
    progress(0);
    std::vector<std::string> errors(raws.size()), text(raws.size());
    opts.resize(raws.size());
    auto format = [&](size_t from, size_t to) {
#pragma omp parallel for schedule(dynamic, 8) num_threads(o_.threads)
        for (size_t i = from; i < to; i++) {
            if (!errors[i].empty())
                continue;
            try {
                text[i] = format_sopt_pair((unsigned long)(first + i), raws[i], opts[i], false);
            } catch (const std::exception &e) {
                errors[i] = e.what();
            }
        }
    };
    SoptBatchStats stats;
    double sopt_s = 0;
    if (o_.cpu) {
        std::function<void(size_t)> on_poly;
        if (run_.progress())
            on_poly = progress;
        if (!raws.empty())
            sopt_batch_cpu(raws, opts, errors, 0, o_.threads, stats, true, on_poly);
        sopt_s = wall_seconds_since(start);
        if (stopping())
            return false;
        format(0, raws.size());
    } else if (!raws.empty()) {
        open_gpu();
        const size_t step = gpu_->batch();
        std::thread printer; /* the previous batch's text */
        auto join = [&] {
            if (printer.joinable())
                printer.join();
        };
        try {
            for (size_t from = 0; from < raws.size(); from += step) {
                const size_t to = std::min(raws.size(), from + step);
                const std::vector<PolyPair> part(raws.begin() + from, raws.begin() + to);
                std::vector<PolyPair> out;
                std::vector<std::string> err;
                SoptBatchStats st;
                gpu_->run(part, out, err, o_.threads, st);
                progress(to);
                join();
                for (size_t i = 0; i < part.size(); i++) {
                    opts[from + i] = std::move(out[i]);
                    errors[from + i] = std::move(err[i]);
                }
                for (SoptFallback f : st.fallbacks) {
                    f.index += from;
                    stats.fallbacks.push_back(f);
                }
                if (stopping())
                    return false;
                printer = std::thread(format, from, to);
            }
        } catch (...) {
            join();
            throw;
        }
        sopt_s = wall_seconds_since(start);
        join();
    }
    for (const SoptFallback &f : stats.fallbacks)
        fprintf(slog_, "# polyselect sopt: poly %llu redone on the exact path (%s)\n",
                (unsigned long long)(first + f.index), sopt_redo_reason(f.why));
    for (size_t i = 0; i < errors.size(); i++)
        if (!errors[i].empty())
            throw RunError("e0 stream: polynomial " + std::to_string(first + i) + ": " + errors[i]);
    if (stopping())
        return false;

    /* each unit committed in order */
    size_t at = 0;
    for (const Pending &p : take) {
        Unit u;
        u.idx = p.u.idx;
        u.ad = p.u.ad;
        u.count = p.texts.size();
        u.first = uniques_;
        std::string payload = "E " + std::to_string(u.idx) + " " + u.ad + " " + std::to_string(u.count) + " " +
                              std::to_string(u.first) + " recovered\n";
        size_t bytes = payload.size();
        for (size_t i = 0; i < u.count; i++)
            bytes += text[at + i].size();
        payload.reserve(bytes);
        for (size_t i = 0; i < u.count; i++) {
            payload += text[at + i];
            std::string().swap(text[at + i]);
        }
        at += u.count;
        add_to_pool(payload, u.first, u.count, "stream/e0.log unit " + std::to_string(u.idx));
        u.digest = sha256_hex(payload);
        const unsigned unit_no = ++written_;
        u.payload_at = log_->commit('E', payload, 'F',
                                    "F " + std::to_string(u.idx) + " " + u.ad + " " + std::to_string(u.count) +
                                        " " + u.digest + "\n",
                                    [&](const char *point) { crash_at(point, unit_no); });
        u.payload_len = payload.size();
        {
            std::lock_guard<std::mutex> lock(m_);
            units_.push_back(u);
            uniques_ += u.count;
            records_ += p.records;
        }
        fprintf(slog_, "unit %llu a_d %s: %llu records, %llu new; %llu unique in all\n", (unsigned long long)u.idx,
                u.ad.c_str(), (unsigned long long)p.records, (unsigned long long)u.count,
                (unsigned long long)uniques_);
    }
    fprintf(slog_, "e0 stream: %zu units, %zu polynomials in %.1f s (sopt %.1f s); %zu redone on the exact path\n",
            take.size(), raws.size(), wall_seconds_since(start), sopt_s, stats.fallbacks.size());
    fflush(slog_);
    return true;
}

std::string E0Stream::chain_digest() const
{
    Sha256 h;
    for (const Unit &u : units_)
        h.update(u.digest + "\n");
    return h.hex();
}

void E0Stream::rank(const s1::HitLog &hits)
{
    if (units_.size() != hits.published())
        throw std::logic_error("e0 stream: ranked before every published unit was committed");
    Json sig = Json::object();
    sig.set("e0", Json::string(chain_digest()));
    sig.set("units", Json::integer((long long)units_.size()));
    sig.set("count", Json::integer((long long)uniques_));
    sig.set("extract", Json::integer(extract_));
    const std::vector<std::string> outputs = {"pipeline/top_input.ms", "stream/e0.json"};
    if (run_.done("rank", sig, outputs))
        return;
    if (!uniques_)
        throw RunError("stage 1 published no polynomials");
    RunProgress *ui = run_.progress();
    if (ui)
        ui->update(RunProgress::pipeline, "Stage 2 ranking", true, "%llu unique polynomials",
                   (unsigned long long)uniques_);
    publish(hits);
    rebuild();
    run_.status("rank");
    const double start = wall_now();
    run_.make_dirs("pipeline");
    /* select_inputs' text: the raw polynomial of each, best first */
    std::string top;
    for (const E0Key &k : pool_)
        top += k.text + "\n";
    run_.write_partial(outputs[0], top);
    Json info = Json::object();
    info.set("n", Json::integer(n_));
    info.set("count", Json::integer((long long)uniques_));
    info.set("units", Json::integer((long long)units_.size()));
    info.set("input_count", Json::integer((long long)records_));
    run_.write_partial(outputs[1], info.dump() + "\n");
    if (ui)
        ui->finish(RunProgress::pipeline);
    run_.say("rank: the best %zu of %llu unique polynomials from %zu units\n", pool_.size(),
             (unsigned long long)uniques_, units_.size());
    run_.commit("rank", sig, outputs, wall_seconds_since(start));
}

} // namespace ps

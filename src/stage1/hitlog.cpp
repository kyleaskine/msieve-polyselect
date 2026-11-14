#include "stage1/hitlog.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "core/sha256.h"
#include "driver/framelog.h"
#include "driver/rundir.h"

namespace ps { namespace s1 {

namespace {

void crash_at(const char *point, unsigned unit_no)
{
    crash_at_unit("stage1", point, unit_no);
}

} // namespace

HitLog::HitLog(const std::string &path) : path_(path)
{
    bool have_h = false;
    LogUnit pending;
    log_ = std::make_unique<FramedLog>(path, [&](const LogFrame &f) {
        auto corrupt = [&](const std::string &why) { FramedLog::corrupt(path, f.at, why); };
        const std::vector<std::string> w = split_words(f.head);
        if (f.type == 'H') {
            if (have_h)
                corrupt("two hit blocks in a row");
            uint64_t idx, count;
            if (w.size() != 4 || w[0] != "H" || !parse_u64(w[1], idx) || !parse_u64(w[3], count))
                corrupt("a bad hit block header");
            pending = LogUnit();
            pending.idx = idx;
            pending.ad = w[2];
            pending.count = count;
            pending.digest = f.sha256;
            pending.payload_at = f.payload_at;
            pending.payload_len = f.payload_len;
            have_h = true;
            return false;
        }
        if (f.type == 'D') {
            uint64_t idx, count;
            if (!have_h || w.size() != 5 || w[0] != "D" || !parse_u64(w[1], idx) || !parse_u64(w[3], count) ||
                idx != pending.idx || w[2] != pending.ad || count != pending.count || w[4] != pending.digest)
                corrupt("a done record that doesn't match its hit block");
            if (units_.count(idx))
                corrupt("unit " + std::to_string(idx) + " committed twice");
            if (stopped_ && idx > stop_idx_)
                corrupt("a unit after the stop");
            units_[idx] = pending;
            have_h = false;
            return true;
        }
        if (f.type == 'S') {
            uint64_t idx;
            if (have_h || w.size() != 3 || w[0] != "S" || !parse_u64(w[1], idx))
                corrupt("a bad stop record");
            if (stopped_)
                corrupt("two stops");
            stopped_ = true;
            stop_idx_ = idx;
            stop_ad_ = w[2];
            return true;
        }
        corrupt("an unknown frame type");
        return false;
    });
    advance();
}

HitLog::~HitLog() = default;

uint64_t HitLog::truncated() const
{
    return log_->truncated();
}

void HitLog::advance()
{
    for (;;) {
        const uint64_t k = cum_.size();
        if (stopped_ && k > stop_idx_)
            return;
        const auto it = units_.find(k);
        if (it == units_.end())
            return;
        cum_.push_back((cum_.empty() ? 0 : cum_.back()) + it->second.count);
    }
}

bool HitLog::first_reaching(uint64_t target, uint64_t &idx) const
{
    if (!target)
        return false;
    const auto it = std::lower_bound(cum_.begin(), cum_.end(), target);
    if (it == cum_.end())
        return false;
    idx = (uint64_t)(it - cum_.begin());
    return true;
}

void HitLog::commit_unit(uint64_t idx, const std::string &ad, std::vector<std::string> records)
{
    if (units_.count(idx))
        throw std::runtime_error("hits.log: unit " + std::to_string(idx) + " is already committed");
    if (stopped_ && idx > stop_idx_)
        throw std::runtime_error("hits.log: unit " + std::to_string(idx) + " is after the stop at " +
                                 std::to_string(stop_idx_)); /* a reopen would call it corruption */
    std::sort(records.begin(), records.end());
    std::string payload = "H " + std::to_string(idx) + " " + ad + " " + std::to_string(records.size()) + "\n";
    for (const std::string &r : records)
        payload += r + "\n";
    const std::string digest = sha256_hex(payload);
    const unsigned unit_no = ++units_written_;
    LogUnit u;
    u.payload_at = log_->commit('H', payload, 'D',
                                "D " + std::to_string(idx) + " " + ad + " " + std::to_string(records.size()) + " " +
                                    digest + "\n",
                                [&](const char *point) { crash_at(point, unit_no); });
    u.idx = idx;
    u.ad = ad;
    u.count = records.size();
    u.digest = digest;
    u.payload_len = payload.size();
    units_[idx] = u;
    advance();
}

void HitLog::write_stop(uint64_t idx, const std::string &ad)
{
    if (stopped_)
        throw std::runtime_error("hits.log: already stopped");
    log_->append_frame('S', "S " + std::to_string(idx) + " " + ad + "\n");
    log_->sync();
    stopped_ = true;
    stop_idx_ = idx;
    stop_ad_ = ad;
    if (cum_.size() > idx + 1)
        cum_.resize(idx + 1);
    crash_at("after-stop", 1);
}

std::vector<std::string> HitLog::read_unit(const LogUnit &u) const
{
    const std::string payload = log_->read(u.payload_at, u.payload_len);
    if (sha256_hex(payload) != u.digest)
        throw std::runtime_error(path_ + ": unit " + std::to_string(u.idx) + " changed since it was checked");
    std::vector<std::string> out;
    size_t at = payload.find('\n');
    at = at == std::string::npos ? payload.size() : at + 1;
    while (at < payload.size()) {
        const size_t end = payload.find("\n\n", at);
        if (end == std::string::npos)
            throw std::runtime_error(path_ + ": unit " + std::to_string(u.idx) + ": a record without its ending");
        out.push_back(payload.substr(at, end + 1 - at));
        at = end + 2;
    }
    if (out.size() != u.count)
        throw std::runtime_error(path_ + ": unit " + std::to_string(u.idx) + ": " + std::to_string(out.size()) +
                                 " records, " + std::to_string(u.count) + " expected");
    return out;
}

}} // namespace ps::s1

#include "stage1/partial.h"

#include <array>
#include <filesystem>
#include <iterator>
#include <limits>
#include <stdexcept>

#include "core/sha256.h"
#include "driver/rundir.h"

namespace ps { namespace s1 {

namespace {

constexpr uint64_t CoeffResult::* counters[] = {
    &CoeffResult::found, &CoeffResult::found_peak, &CoeffResult::admitted, &CoeffResult::valid,
    &CoeffResult::not_coprime, &CoeffResult::crap, &CoeffResult::filtered, &CoeffResult::expand_failed
};
constexpr uint32_t BatchStats::* replay_counters[] = {
    &BatchStats::bucket_grows, &BatchStats::candidate_grows, &BatchStats::found_grows,
    &BatchStats::hash_caps, &BatchStats::hash_cuts
};

std::array<uint64_t, 4> search_ranges(const CoeffResult &result)
{
    return {result.special_q_min, result.special_q_max, result.p_min, result.p_max};
}

bool follows(const SearchPosition &p, const SearchPosition &previous)
{
    return p.batches > previous.batches && p.roots > previous.roots && p.batches <= p.roots &&
           p.roots <= p.total && p.q && p.remaining <= p.total - p.roots &&
           p.roots - previous.roots >= p.batches - previous.batches &&
           (!previous.batches || p.total == previous.total);
}

} // namespace

PartialCoeff::PartialCoeff(const std::string &dir, const std::string &identity)
    : dir_(dir), path_(dir + "/in-progress.log"), identity_(identity)
{
    if (std::filesystem::exists(path_))
        open();
}

/* One committed checkpoint is a P frame followed by a matching C frame.
   P2's first payload line identifies the unit, settings and build digest, cursor,
   and record count. The second holds the effective q and p ranges. The third
   holds cumulative collision and replay counts. The remaining lines hold the
   interval's output polynomials in discovery order, with a blank line after each.
   P1 has the same first line layout, so a completed unit's stale P1 journal can
   still be recognized and discarded. */
void PartialCoeff::open()
{
    bool have_data = false;
    Chunk pending;
    SearchPosition next;
    uint64_t unit = 0;
    std::string version, identity;
    log_ = std::make_unique<FramedLog>(path_, [&](const LogFrame &frame) {
        const auto words = split_words(frame.head);
        auto corrupt = [&](const char *why) { FramedLog::corrupt(path_, frame.at, why); };
        if (frame.type == 'P') {
            if (have_data || words.size() != 9 || (words[0] != "P1" && words[0] != "P2") ||
                !parse_u64(words[1], unit) || !parse_u64(words[3], next.batches) ||
                !parse_u64(words[4], next.roots) || !parse_u64(words[5], next.total) ||
                !parse_u64(words[6], next.q) || !parse_u64(words[7], next.remaining) ||
                !parse_u64(words[8], pending.count))
                corrupt("invalid stage 1 checkpoint header");
            if ((saved() && (unit != unit_ || words[0] != saved_version_ || words[2] != saved_identity_)) ||
                !follows(next, position_) ||
                pending.count > std::numeric_limits<uint64_t>::max() - records_)
                corrupt("stage 1 checkpoint positions do not follow one another");
            version = words[0];
            identity = words[2];
            pending.frame = frame;
            have_data = true;
            return false;
        }
        if (frame.type != 'C' || !have_data || words.size() != 2 || words[0] != "C" ||
            words[1] != pending.frame.sha256)
            corrupt("stage 1 checkpoint commit does not match its data");
        have_data = false;
        if (!saved()) {
            saved_version_ = version;
            saved_identity_ = identity;
        }
        unit_ = unit;
        position_ = next;
        records_ += pending.count;
        chunks_.push_back(pending);
        return true;
    });
}

void PartialCoeff::check_compatible() const
{
    if (!saved())
        return;
    if (saved_version_ != "P2")
        throw RunError(path_ + ": the old checkpoint format lacks search ranges; resume with its original "
                               "executable, or move the file aside to restart the coefficient");
    if (saved_identity_ != identity_)
        throw RunError(path_ + ": checkpoint belongs to different stage 1 settings or build; resume with its "
                               "original settings and executable, or move the file aside to restart the coefficient");
}

void PartialCoeff::save(uint64_t unit, const SearchPosition &position, const CoeffResult &result)
{
    check_compatible();
    if ((saved() && unit != unit_) || !follows(position, position_) || result.records.size() < records_)
        throw std::logic_error("stage 1: invalid partial checkpoint append");
    if (!log_) {
        open();
        sync_path(dir_, true);
    }
    const uint64_t count = result.records.size() - records_;
    std::string payload = "P2 " + std::to_string(unit) + " " + identity_ + " " +
                          std::to_string(position.batches) + " " + std::to_string(position.roots) + " " +
                          std::to_string(position.total) + " " + std::to_string(position.q) + " " +
                          std::to_string(position.remaining) + " " + std::to_string(count) + "\n";
    for (uint64_t bound : search_ranges(result))
        payload += std::to_string(bound) + " ";
    payload += '\n';
    for (auto counter : counters)
        payload += std::to_string(result.*counter) + " ";
    for (auto replay : replay_counters)
        payload += std::to_string(result.engine.*replay) + " ";
    payload += '\n';
    for (size_t i = (size_t)records_; i < result.records.size(); ++i)
        payload += result.records[i] + "\n";
    const std::string digest = sha256_hex(payload);
    const unsigned write = ++writes_;
    Chunk chunk;
    chunk.frame.at = log_->size();
    chunk.frame.payload_at = log_->commit('P', payload, 'C', "C " + digest + "\n",
                                          [&](const char *point) { crash_at_unit("stage1-checkpoint", point, write); });
    chunk.frame.payload_len = payload.size();
    chunk.frame.sha256 = digest;
    chunk.count = count;
    if (!saved()) {
        saved_version_ = "P2";
        saved_identity_ = identity_;
    }
    chunks_.push_back(std::move(chunk));
    unit_ = unit;
    position_ = position;
    records_ = result.records.size();
}

CoeffResult PartialCoeff::read() const
{
    check_compatible();
    CoeffResult out;
    for (const Chunk &chunk : chunks_) {
        const LogFrame &frame = chunk.frame;
        auto corrupt = [&](const char *why) { FramedLog::corrupt(path_, frame.at, why); };
        const std::string payload = log_->read(frame.payload_at, frame.payload_len);
        if (sha256_hex(payload) != frame.sha256)
            corrupt("stage 1 checkpoint changed since it was opened");
        const size_t header = payload.find('\n');
        if (header == std::string::npos)
            corrupt("missing stage 1 checkpoint header");
        const size_t ranges_end = payload.find('\n', header + 1);
        if (ranges_end == std::string::npos)
            corrupt("missing stage 1 checkpoint search ranges");
        const auto ranges = split_words(payload.substr(header + 1, ranges_end - header - 1));
        std::array<uint64_t, 4> bounds{};
        if (ranges.size() != bounds.size())
            corrupt("invalid stage 1 checkpoint search ranges");
        for (size_t i = 0; i < bounds.size(); ++i)
            if (!parse_u64(ranges[i], bounds[i]))
                corrupt("invalid stage 1 checkpoint search bound");
        if (!bounds[0] || bounds[0] > bounds[1] || !bounds[2] || bounds[2] > bounds[3] ||
            bounds[3] > std::numeric_limits<uint32_t>::max() ||
            (&chunk != &chunks_.front() && bounds != search_ranges(out)))
            corrupt("inconsistent stage 1 checkpoint search ranges");
        out.special_q_min = bounds[0];
        out.special_q_max = bounds[1];
        out.p_min = (uint32_t)bounds[2];
        out.p_max = (uint32_t)bounds[3];
        const size_t stats = payload.find('\n', ranges_end + 1);
        if (stats == std::string::npos)
            corrupt("missing stage 1 checkpoint statistics");
        const auto words = split_words(payload.substr(ranges_end + 1, stats - ranges_end - 1));
        if (words.size() != std::size(counters) + std::size(replay_counters))
            corrupt("invalid stage 1 checkpoint statistics");
        for (size_t i = 0; i < std::size(counters); ++i)
            if (!parse_u64(words[i], out.*counters[i]))
                corrupt("invalid stage 1 checkpoint counter");
        for (size_t i = 0; i < std::size(replay_counters); ++i) {
            uint64_t count;
            if (!parse_u64(words[std::size(counters) + i], count) || count > std::numeric_limits<uint32_t>::max())
                corrupt("invalid stage 1 checkpoint replay counter");
            out.engine.*replay_counters[i] = (uint32_t)count;
        }
        const size_t before = out.records.size();
        for (size_t at = stats + 1; at < payload.size();) {
            const size_t end = payload.find("\n\n", at);
            if (end == std::string::npos)
                corrupt("unterminated stage 1 checkpoint hit");
            out.records.push_back(payload.substr(at, end + 1 - at));
            at = end + 2;
        }
        if (out.records.size() - before != chunk.count || out.valid < out.records.size())
            corrupt("stage 1 checkpoint hit count differs from its data");
    }
    return out;
}

void PartialCoeff::discard()
{
    if (!log_)
        return;
    log_.reset();
    if (std::filesystem::remove(path_))
        sync_path(dir_, true);
    chunks_.clear();
    saved_version_.clear();
    saved_identity_.clear();
    position_ = SearchPosition();
    unit_ = records_ = 0;
}

}} // namespace ps::s1

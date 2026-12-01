/* The one in-progress coefficient. Its journal is separate from hits.log, so
   the stream and the target count still see only whole committed coefficients. */
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "driver/framelog.h"
#include "stage1/search.h"

namespace ps { namespace s1 {

class PartialCoeff {
  public:
    PartialCoeff(const std::string &dir, const std::string &identity);

    bool saved() const { return !chunks_.empty(); }
    uint64_t unit() const { return unit_; }
    const SearchPosition &position() const { return position_; }
    uint64_t records() const { return records_; }
    uint64_t truncated() const { return log_ ? log_->truncated() : 0; }

    /* Reject a pending checkpoint with another format, settings, or build.
       A stale journal for a completed unit can be discarded without this check. */
    void check_compatible() const;
    /* Only the output polynomials after the preceding checkpoint go into a new frame. */
    void save(uint64_t unit, const SearchPosition &position, const CoeffResult &result);
    CoeffResult read() const;
    /* Called after the full coefficient's hits are durable or it is past the stop. */
    void discard();

  private:
    struct Chunk {
        LogFrame frame;
        uint64_t count = 0;
    };

    void open();

    const std::string dir_, path_, identity_;
    std::string saved_version_, saved_identity_;
    std::unique_ptr<FramedLog> log_;
    std::vector<Chunk> chunks_;
    SearchPosition position_;
    uint64_t unit_ = 0, records_ = 0;
    unsigned writes_ = 0; /* this invocation's checkpoint crash-test index */
};

}} // namespace ps::s1

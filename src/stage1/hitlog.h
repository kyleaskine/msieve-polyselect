/* Stage 1's hit log, <run>/stage1/hits.log (STANDALONE_PLAN.md, "Run directory and crash
 * recovery"). Append-only frames:
 *
 *   "S1LG" | type (1 byte) | payload length (4 bytes, little endian) | payload |
 *   CRC-32 of type, length and payload (4 bytes, little endian)
 *
 * A finished unit (one leading coefficient, idx its position in the run's sequence) is
 * one write of two frames, then fsync:
 *   H  "H <idx> <a_d> <count>\n" then each polynomial's record (record_text), each
 *      followed by an empty line, in bytewise order of the records
 *   D  "D <idx> <a_d> <count> <sha256 of the H payload>\n"
 * and the target count's stop is
 *   S  "S <idx> <a_d>\n"   (no unit past idx is ever published)
 *
 * Opening the log checks every frame. The first bad one (short, bad magic, bad CRC) is a
 * torn tail if no valid frame follows it, and the log is truncated back to the end of
 * the last complete D or S frame, which also drops an H whose D never got written (that
 * unit is redone). A bad frame with a valid one after it, or frames out of their order,
 * are corruption: the run stops. Units may commit in any order (one writer at a time);
 * only the longest run of consecutive committed units from idx 0 is published. Host. */
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ps { namespace s1 {

struct LogUnit {
    uint64_t idx = 0;
    std::string ad;
    uint64_t count = 0;
    std::string digest;      /* sha256 hex of the H payload */
    uint64_t payload_at = 0; /* the H payload's offset in the file */
    uint64_t payload_len = 0;
};

class HitLog {
  public:
    /* opens path (creating it), checks it and truncates a torn tail; throws RunError
       (driver/rundir.h) on corruption, std::runtime_error on an I/O error. truncated()
       says how many bytes were dropped. */
    explicit HitLog(const std::string &path);
    ~HitLog();
    HitLog(const HitLog &) = delete;
    HitLog &operator=(const HitLog &) = delete;

    const std::map<uint64_t, LogUnit> &units() const { return units_; }
    bool stopped() const { return stopped_; }
    uint64_t stop_idx() const { return stop_idx_; }
    const std::string &stop_ad() const { return stop_ad_; }
    uint64_t truncated() const { return truncated_; }

    /* the number of consecutive committed units from idx 0, cut at the stop, and their
       polynomials */
    uint64_t published() const { return cum_.size(); }
    uint64_t published_polys() const { return cum_.empty() ? 0 : cum_.back(); }
    /* the first published unit at which the running total of polynomials reaches
       target (> 0), if any */
    bool first_reaching(uint64_t target, uint64_t &idx) const;

    /* appends unit idx (records in any order: they are sorted here) and fsyncs; refuses
       a unit already committed or after the stop.
       Crash test points (POLYSELECT_CRASH_AT=stage1:<point>, at the n-th unit written
       by this process if POLYSELECT_CRASH_UNIT=n, else the first): torn (half of the H
       frame written), before-done (the H frame written, not the D), before-fsync
       (both written, not synced), after-done (synced) */
    void commit_unit(uint64_t idx, const std::string &ad, std::vector<std::string> records);
    /* appends the stop at idx and fsyncs (crash point after-stop) */
    void write_stop(uint64_t idx, const std::string &ad);

    /* a committed unit's records, in their logged order */
    std::vector<std::string> read_unit(const LogUnit &u) const;

  private:
    void append(const std::string &bytes);
    void advance(); /* extends cum_ over newly consecutive units */
    std::string path_;
    int fd_ = -1;
    uint64_t size_ = 0, truncated_ = 0;
    std::map<uint64_t, LogUnit> units_;
    bool stopped_ = false;
    uint64_t stop_idx_ = 0;
    std::string stop_ad_;
    std::vector<uint64_t> cum_; /* cum_[k]: the polynomials in units 0..k */
    unsigned units_written_ = 0;
};

/* one frame's bytes (exposed for tests) */
std::string hitlog_frame(char type, const std::string &payload);

}} // namespace ps::s1

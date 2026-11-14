/* Append-only framed logs: stage 1's hits.log (src/stage1/hitlog.h) and the e0 stream's
 * e0.log (src/driver/stream_e0.h). A frame is
 *
 *   "S1LG" | type (1 byte) | payload length (4 bytes, little endian) | payload |
 *   CRC-32 of type, length and payload (4 bytes, little endian)
 *
 * Opening a log scans every frame in order and hands each valid one to the log's own
 * reader, which says whether the log may end after it (a commit point). The first bad
 * frame (short, bad magic, bad CRC) is a torn tail if no valid frame follows it, and the
 * file is truncated back to the end of the last commit point, which also drops valid
 * frames after it that never got their commit. A bad frame with a valid one after it is
 * corruption: RunError, and the file is left alone. A read error is
 * std::runtime_error, never mistaken for a torn tail. Host only. */
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ps {

struct LogFrame {
    char type = 0;
    uint64_t at = 0; /* the frame's offset in the file */
    uint64_t payload_at = 0, payload_len = 0, end = 0;
    std::string head;   /* the payload up to its first newline (at most 256 bytes) */
    std::string sha256; /* of the payload */
};

/* one frame's bytes */
std::string log_frame(char type, const std::string &payload);

/* a frame head's words, and a count in one (decimal, at most 19 digits) */
std::vector<std::string> split_words(const std::string &s);
bool parse_u64(const std::string &s, uint64_t &v);
/* the crash tests' crash_point(step, point) at the POLYSELECT_CRASH_UNIT-th unit (default
   the first) that this process writes */
void crash_at_unit(const char *step, const char *point, unsigned unit_no);

class FramedLog {
  public:
    /* on_frame returns true at a commit point; it may throw (corrupt() for a RunError
       naming the frame) */
    FramedLog(const std::string &path, const std::function<bool(const LogFrame &)> &on_frame);
    ~FramedLog();
    FramedLog(const FramedLog &) = delete;
    FramedLog &operator=(const FramedLog &) = delete;

    uint64_t size() const { return size_; }
    /* the bytes the torn tail had, if one was dropped */
    uint64_t truncated() const { return truncated_; }

    /* one frame appended at the end (not synced) */
    void append_frame(char type, const std::string &payload);
    /* A unit's commit, as both logs make it: its data frame, its done frame, then fsync.
       Returns the data frame's payload offset. crash(point) is called at "before-fsync"
       and "after-done"; under the crash tests (POLYSELECT_CRASH_AT set) half the data
       frame is written first, with crash("torn") after it, and crash("before-done")
       comes between the two frames. */
    uint64_t commit(char type, const std::string &payload, char done_type, const std::string &done,
                    const std::function<void(const char *)> &crash);
    void sync();
    /* len bytes at at; throws std::runtime_error on a read error or a short file.
       Thread-safe with append (pread). */
    std::string read(uint64_t at, uint64_t len) const;

    /* RunError: "<path>: corrupt at byte <at> (<why>); move it aside to start again" */
    [[noreturn]] static void corrupt(const std::string &path, uint64_t at, const std::string &why);

  private:
    void append(const char *p, size_t len);

    std::string path_;
    int fd_ = -1;
    uint64_t size_ = 0, truncated_ = 0;
};

} // namespace ps

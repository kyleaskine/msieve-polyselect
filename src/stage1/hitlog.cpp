#include "stage1/hitlog.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "core/crc32.h"
#include "core/sha256.h"
#include "driver/rundir.h"

namespace ps { namespace s1 {

namespace {

const char kMagic[4] = {'S', '1', 'L', 'G'};
const size_t kHeader = 9, kTrailer = 4;
const uint32_t kMaxPayload = 0x7fffffffu;

void put32(std::string &s, uint32_t v)
{
    for (int i = 0; i < 4; i++)
        s.push_back((char)((v >> (8 * i)) & 0xff));
}

uint32_t get32(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

std::string io_error(const std::string &path, const char *what)
{
    return path + ": " + what + ": " + strerror(errno);
}

/* reads exactly len bytes at off; false at end of file. A read error throws: it must
   never pass for a torn tail, which would be truncated away. */
bool read_at(int fd, uint64_t off, void *buf, size_t len, const std::string &path)
{
    unsigned char *p = (unsigned char *)buf;
    while (len) {
        const ssize_t n = pread(fd, p, len, (off_t)off);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error(io_error(path, "read"));
        }
        if (n == 0)
            return false;
        p += n;
        off += (uint64_t)n;
        len -= (size_t)n;
    }
    return true;
}

/* one frame at off: its type, payload offset and length, CRC checked; with the payload's
   sha256 and first line. false if the frame is incomplete or bad. */
struct FrameInfo {
    char type = 0;
    uint64_t payload_at = 0, payload_len = 0, end = 0;
    std::string head;   /* the payload up to its first newline (at most 256 bytes) */
    std::string sha256; /* of the payload */
};

bool read_frame(int fd, uint64_t off, uint64_t file_size, FrameInfo &f, const std::string &path)
{
    unsigned char h[kHeader];
    if (off + kHeader > file_size || !read_at(fd, off, h, kHeader, path) || memcmp(h, kMagic, 4))
        return false;
    const uint32_t len = get32(h + 5);
    if (len > kMaxPayload || off + kHeader + len + kTrailer > file_size)
        return false;
    f.type = (char)h[4];
    f.payload_at = off + kHeader;
    f.payload_len = len;
    f.end = off + kHeader + len + kTrailer;
    uint32_t crc = crc32_update(0, h + 4, 5);
    Sha256 sha;
    f.head.clear();
    bool head_done = false;
    std::vector<unsigned char> buf((size_t)std::min<uint64_t>(len, 1 << 20));
    for (uint64_t at = 0; at < len;) {
        const size_t n = (size_t)std::min<uint64_t>(buf.size(), len - at);
        if (!read_at(fd, f.payload_at + at, buf.data(), n, path))
            return false;
        crc = crc32_update(crc, buf.data(), n);
        sha.update(buf.data(), n);
        for (size_t i = 0; !head_done && i < n; i++) {
            if (buf[i] == '\n' || f.head.size() >= 256)
                head_done = true;
            else
                f.head.push_back((char)buf[i]);
        }
        at += n;
    }
    unsigned char t[kTrailer];
    if (!read_at(fd, f.payload_at + len, t, kTrailer, path) || get32(t) != crc)
        return false;
    f.sha256 = sha.hex();
    return true;
}

std::vector<std::string> split_words(const std::string &s)
{
    std::istringstream in(s);
    std::vector<std::string> w;
    for (std::string x; in >> x;)
        w.push_back(x);
    return w;
}

bool parse_u64(const std::string &s, uint64_t &v)
{
    if (s.empty() || s.size() > 19 || s.find_first_not_of("0123456789") != std::string::npos)
        return false;
    v = strtoull(s.c_str(), nullptr, 10);
    return true;
}

void crash_at(const char *point, unsigned unit_no)
{
    static const char *const want_unit = getenv("POLYSELECT_CRASH_UNIT");
    const unsigned want = want_unit ? (unsigned)atoi(want_unit) : 1;
    if (unit_no == want)
        crash_point("stage1", point);
}

} // namespace

std::string hitlog_frame(char type, const std::string &payload)
{
    if (payload.size() > kMaxPayload)
        throw std::runtime_error("hits.log: a frame of more than 2 GiB");
    std::string f(kMagic, 4);
    f.push_back(type);
    put32(f, (uint32_t)payload.size());
    f += payload;
    put32(f, crc32_update(0, f.data() + 4, f.size() - 4));
    return f;
}

HitLog::HitLog(const std::string &path) : path_(path)
{
    fd_ = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd_ < 0)
        throw std::runtime_error(io_error(path, "open"));
    struct stat st;
    if (fstat(fd_, &st)) {
        close(fd_);
        throw std::runtime_error(io_error(path, "fstat"));
    }
    const uint64_t file_size = (uint64_t)st.st_size;

    uint64_t off = 0, good_end = 0;
    FrameInfo f;
    bool have_h = false;
    LogUnit pending;
    auto corrupt = [&](const std::string &why) {
        throw RunError(path + ": corrupt at byte " + std::to_string(off) + " (" + why +
                       "); move it aside to start stage 1 again");
    };
    try {
        while (off < file_size) {
            if (!read_frame(fd_, off, file_size, f, path)) {
                /* a torn tail, unless a valid frame follows */
                std::vector<char> buf(1 << 20);
                for (uint64_t at = off + 1; at + kHeader + kTrailer <= file_size;) {
                    const size_t n = (size_t)std::min<uint64_t>(buf.size(), file_size - at);
                    if (!read_at(fd_, at, buf.data(), n, path))
                        break;
                    for (size_t i = 0; i + 4 <= n; i++) {
                        FrameInfo g;
                        if (!memcmp(buf.data() + i, kMagic, 4) && read_frame(fd_, at + i, file_size, g, path))
                            corrupt("a damaged frame with valid frames after it");
                    }
                    if (n < buf.size())
                        break;
                    at += n - 3;
                }
                break;
            }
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
            } else if (f.type == 'D') {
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
                good_end = f.end;
            } else if (f.type == 'S') {
                uint64_t idx;
                if (have_h || w.size() != 3 || w[0] != "S" || !parse_u64(w[1], idx))
                    corrupt("a bad stop record");
                if (stopped_)
                    corrupt("two stops");
                stopped_ = true;
                stop_idx_ = idx;
                stop_ad_ = w[2];
                good_end = f.end;
            } else {
                corrupt("an unknown frame type");
            }
            off = f.end;
        }
        if (good_end < file_size) {
            if (ftruncate(fd_, (off_t)good_end) || fsync(fd_))
                throw std::runtime_error(io_error(path, "truncate"));
            truncated_ = file_size - good_end;
        }
    } catch (...) {
        close(fd_);
        fd_ = -1;
        throw;
    }
    size_ = good_end;
    advance();
}

HitLog::~HitLog()
{
    if (fd_ >= 0)
        close(fd_);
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

void HitLog::append(const std::string &bytes)
{
    const char *p = bytes.data();
    size_t left = bytes.size();
    uint64_t at = size_;
    while (left) {
        const ssize_t n = pwrite(fd_, p, left, (off_t)at);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error(io_error(path_, "write"));
        }
        p += n;
        left -= (size_t)n;
        at += (uint64_t)n;
    }
    size_ = at;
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
    const std::string h = hitlog_frame('H', payload);
    const std::string d = hitlog_frame('D', "D " + std::to_string(idx) + " " + ad + " " +
                                               std::to_string(records.size()) + " " + digest + "\n");
    const unsigned unit_no = ++units_written_;
    const uint64_t start = size_;
    if (getenv("POLYSELECT_CRASH_AT")) {
        /* the crash tests' torn and partial writes */
        const std::string torn = h.substr(0, h.size() / 2);
        append(torn);
        crash_at("torn", unit_no);
        size_ = start;
        append(h);
        crash_at("before-done", unit_no);
        append(d);
    } else {
        append(h + d);
    }
    crash_at("before-fsync", unit_no);
    if (fsync(fd_))
        throw std::runtime_error(io_error(path_, "fsync"));
    crash_at("after-done", unit_no);
    LogUnit u;
    u.idx = idx;
    u.ad = ad;
    u.count = records.size();
    u.digest = digest;
    u.payload_at = start + kHeader;
    u.payload_len = payload.size();
    units_[idx] = u;
    advance();
}

void HitLog::write_stop(uint64_t idx, const std::string &ad)
{
    if (stopped_)
        throw std::runtime_error("hits.log: already stopped");
    append(hitlog_frame('S', "S " + std::to_string(idx) + " " + ad + "\n"));
    if (fsync(fd_))
        throw std::runtime_error(io_error(path_, "fsync"));
    stopped_ = true;
    stop_idx_ = idx;
    stop_ad_ = ad;
    if (cum_.size() > idx + 1)
        cum_.resize(idx + 1);
    crash_at("after-stop", 1);
}

std::vector<std::string> HitLog::read_unit(const LogUnit &u) const
{
    std::string payload(u.payload_len, '\0');
    if (!read_at(fd_, u.payload_at, &payload[0], payload.size(), path_))
        throw std::runtime_error(path_ + ": unit " + std::to_string(u.idx) + ": the file ends early");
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

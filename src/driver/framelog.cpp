#include "driver/framelog.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "core/crc32.h"
#include "core/sha256.h"
#include "driver/rundir.h"

namespace ps {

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

/* one frame at off, CRC checked; false if it is incomplete or bad */
bool read_frame(int fd, uint64_t off, uint64_t file_size, LogFrame &f, const std::string &path)
{
    unsigned char h[kHeader];
    if (off + kHeader > file_size || !read_at(fd, off, h, kHeader, path) || memcmp(h, kMagic, 4))
        return false;
    const uint32_t len = get32(h + 5);
    if (len > kMaxPayload || off + kHeader + len + kTrailer > file_size)
        return false;
    f.type = (char)h[4];
    f.at = off;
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

} // namespace

std::string log_frame(char type, const std::string &payload)
{
    if (payload.size() > kMaxPayload)
        throw std::runtime_error("a log frame of more than 2 GiB");
    std::string f(kMagic, 4);
    f.push_back(type);
    put32(f, (uint32_t)payload.size());
    f += payload;
    put32(f, crc32_update(0, f.data() + 4, f.size() - 4));
    return f;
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

void crash_at_unit(const char *step, const char *point, unsigned unit_no)
{
    static const char *const want_unit = getenv("POLYSELECT_CRASH_UNIT");
    const unsigned want = want_unit ? (unsigned)atoi(want_unit) : 1;
    if (unit_no == want)
        crash_point(step, point);
}

void FramedLog::corrupt(const std::string &path, uint64_t at, const std::string &why)
{
    throw RunError(path + ": corrupt at byte " + std::to_string(at) + " (" + why +
                   "); move it aside to start again");
}

FramedLog::FramedLog(const std::string &path, const std::function<bool(const LogFrame &)> &on_frame) : path_(path)
{
    fd_ = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd_ < 0)
        throw std::runtime_error(io_error(path, "open"));
    try {
        struct stat st;
        if (fstat(fd_, &st))
            throw std::runtime_error(io_error(path, "fstat"));
        const uint64_t file_size = (uint64_t)st.st_size;
        uint64_t off = 0, good_end = 0;
        LogFrame f;
        while (off < file_size) {
            if (!read_frame(fd_, off, file_size, f, path)) {
                /* a torn tail, unless a valid frame follows */
                std::vector<char> buf(1 << 20);
                for (uint64_t at = off + 1; at + kHeader + kTrailer <= file_size;) {
                    const size_t n = (size_t)std::min<uint64_t>(buf.size(), file_size - at);
                    if (!read_at(fd_, at, buf.data(), n, path))
                        break;
                    for (size_t i = 0; i + 4 <= n; i++) {
                        LogFrame g;
                        if (!memcmp(buf.data() + i, kMagic, 4) && read_frame(fd_, at + i, file_size, g, path))
                            corrupt(path, off, "a damaged frame with valid frames after it");
                    }
                    if (n < buf.size())
                        break;
                    at += n - 3;
                }
                break;
            }
            if (on_frame(f))
                good_end = f.end;
            off = f.end;
        }
        if (good_end < file_size) {
            if (ftruncate(fd_, (off_t)good_end) || fsync(fd_))
                throw std::runtime_error(io_error(path, "truncate"));
            truncated_ = file_size - good_end;
        }
        size_ = good_end;
    } catch (...) {
        close(fd_);
        fd_ = -1;
        throw;
    }
}

FramedLog::~FramedLog()
{
    if (fd_ >= 0)
        close(fd_);
}

void FramedLog::append_frame(char type, const std::string &payload)
{
    if (payload.size() > kMaxPayload)
        throw std::runtime_error("a log frame of more than 2 GiB");
    std::string head(kMagic, 4), tail;
    head.push_back(type);
    put32(head, (uint32_t)payload.size());
    put32(tail, crc32_update(crc32_update(0, head.data() + 4, 5), payload.data(), payload.size()));
    append(head.data(), head.size());
    append(payload.data(), payload.size());
    append(tail.data(), tail.size());
}

uint64_t FramedLog::commit(char type, const std::string &payload, char done_type, const std::string &done,
                           const std::function<void(const char *)> &crash)
{
    const uint64_t start = size_;
    if (getenv("POLYSELECT_CRASH_AT")) {
        /* the crash tests' torn and partial writes */
        const std::string f = log_frame(type, payload);
        append(f.data(), f.size() / 2);
        crash("torn");
        size_ = start;
        append(f.data(), f.size());
        crash("before-done");
    } else {
        append_frame(type, payload);
    }
    append_frame(done_type, done);
    crash("before-fsync");
    sync();
    crash("after-done");
    return start + kHeader;
}

void FramedLog::append(const char *p, size_t left)
{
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

void FramedLog::sync()
{
    if (fsync(fd_))
        throw std::runtime_error(io_error(path_, "fsync"));
}

std::string FramedLog::read(uint64_t at, uint64_t len) const
{
    std::string s(len, '\0');
    if (len && !read_at(fd_, at, &s[0], s.size(), path_))
        throw std::runtime_error(path_ + ": the file ends before byte " + std::to_string(at + len));
    return s;
}

} // namespace ps

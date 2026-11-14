/* SHA-256 (FIPS 180-4), for the run directory's checkpoints: the digests of a step's
 * inputs and outputs, as the reference driver records them (hashlib.sha256). Host only. */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace ps {

class Sha256 {
  public:
    Sha256();
    void update(const void *data, size_t len);
    void update(const std::string &s) { update(s.data(), s.size()); }
    /* the digest's 32 bytes; the object is spent afterwards */
    std::array<unsigned char, 32> digest();
    /* the digest as 64 lowercase hex digits; the object is spent afterwards */
    std::string hex();

  private:
    void block(const unsigned char *p);
    uint32_t h_[8];
    unsigned char buf_[64];
    size_t used_ = 0;
    uint64_t total_ = 0;
};

std::string sha256_hex(const std::string &data);

/* a dedupe key's hash, for an unordered set of digests: its first eight bytes (the key
   is itself a SHA-256) */
struct DigestHash {
    size_t operator()(const std::array<unsigned char, 32> &d) const
    {
        size_t h;
        memcpy(&h, d.data(), sizeof h);
        return h;
    }
};

/* the digest of a file's contents; throws std::runtime_error if it can't be read */
std::string sha256_file(const std::string &path);

} // namespace ps

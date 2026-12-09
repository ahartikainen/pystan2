// GPL-3.0-only. Versioned, bounded binary checkpoint primitives.
#pragma once
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>
#include <cstddef>

namespace ps_state {
// No raw object representations, pointers, compiler padding or host byte order.
// This format is deliberately bounded even when called outside Python.
constexpr size_t max_bytes = size_t(1) << 30;
struct Encoder {
  std::vector<uint8_t> bytes;
  void u64(uint64_t value) {
    if (bytes.size() > max_bytes - 8) throw std::length_error("Checkpoint too large");
    for (unsigned i = 0; i < 8; ++i) bytes.push_back(static_cast<uint8_t>(value >> (8*i)));
  }
  void real(double value) {
    static_assert(sizeof(double) == sizeof(uint64_t) && std::numeric_limits<double>::is_iec559,
                  "IEEE binary64 is required");
    if (!std::isfinite(value)) throw std::runtime_error("Nonfinite checkpoint state");
    uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    u64(bits);
  }
  template<class V> void vector(const V& x) {
    u64(static_cast<size_t>(x.size()));
    for (size_t i = 0; i < static_cast<size_t>(x.size()); ++i) real(x.data()[i]);
  }
};
struct Decoder {
  const uint8_t* p;
  size_t remaining;
  Decoder(const uint8_t* data, size_t n) : p(data), remaining(n) {
    if (!p || n > max_bytes) throw std::invalid_argument("Invalid checkpoint size");
  }
  uint64_t u64() {
    if (remaining < 8) throw std::invalid_argument("Truncated native checkpoint");
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i) value |= uint64_t(p[i]) << (8*i);
    p += 8;
    remaining -= 8;
    return value;
  }
  size_t count(size_t upper) {
    auto value = u64();
    if (value > upper) throw std::invalid_argument("Invalid checkpoint count");
    return static_cast<size_t>(value);
  }
  double real() {
    const uint64_t bits = u64();
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite checkpoint state");
    return value;
  }
  template<class V> void vector(V& x, size_t n) {
    if (count(n) != n || n > remaining / 8)
      throw std::invalid_argument("Wrong checkpoint vector length");
    x.resize(n);
    for (size_t i = 0; i < n; ++i) x.data()[i] = real();
  }
  void done() const {
    if (remaining) throw std::invalid_argument("Trailing native checkpoint bytes");
  }
};
}  // namespace ps_state

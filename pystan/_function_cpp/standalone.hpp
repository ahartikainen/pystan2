// GPL-3.0-only. Separate C ABI for stanc's concrete standalone wrappers.
// This code is appended to the generated translation unit, not the model PCH.
#include "state_codec.hpp"
#include <stan/services/util/create_rng.hpp>
#include <stan/math/rev/core/chainablestack.hpp>
#include <tbb/task_arena.h>
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_WIN32)
#define PS_FUNCTION_EXPORT __declspec(dllexport)
#else
#define PS_FUNCTION_EXPORT __attribute__((visibility("default")))
#endif

namespace ps_functions {
using ps_state::Decoder;
using ps_state::Encoder;
inline void require(bool valid, const char* message) {
  if (!valid) throw std::invalid_argument(message);
}
inline size_t dimension(Decoder& d) {
  return d.count(std::numeric_limits<int>::max());
}

template <class T> struct Codec;
template <> struct Codec<int> {
  static int read(Decoder& d) {
    const uint64_t bits = d.u64();
    const auto limit = static_cast<uint64_t>(std::numeric_limits<int>::max());
    if (bits <= limit) return static_cast<int>(bits);
    if (bits >= UINT64_MAX - limit) return -1 - static_cast<int>(UINT64_MAX - bits);
    throw std::invalid_argument("Expected a 32-bit Stan integer");
  }
  static void write(Encoder& e, int v) { e.u64(static_cast<uint64_t>(v)); }
};
template <> struct Codec<double> {
  static double read(Decoder& d) { return d.ieee(); }
  static void write(Encoder& e, double v) { e.ieee(v); }
};
template <class T> struct Codec<std::vector<T>> {
  static std::vector<T> read(Decoder& d) {
    const size_t n = dimension(d);
    require(n <= d.remaining / 8, "Truncated Stan array");
    std::vector<T> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) out.push_back(Codec<T>::read(d));
    return out;
  }
  static void write(Encoder& e, const std::vector<T>& v) {
    e.u64(v.size());
    for (const auto& item : v) Codec<T>::write(e, item);
  }
};
template <int R, int C> struct Codec<Eigen::Matrix<double, R, C>> {
  using Matrix = Eigen::Matrix<double, R, C>;
  static Matrix read(Decoder& d) {
    if constexpr (R == 1 || C == 1) {
      const size_t n = dimension(d);
      require(n <= d.remaining / 8, "Truncated Stan vector");
      Matrix out(n);
      for (Eigen::Index i = 0; i < out.size(); ++i) out(i) = d.ieee();
      return out;
    } else {
      const size_t rows = dimension(d), cols = dimension(d);
      require(uint64_t(rows) * uint64_t(cols) <= d.remaining / 8, "Truncated Stan matrix");
      Matrix out(rows, cols);
      for (Eigen::Index r = 0; r < out.rows(); ++r)
        for (Eigen::Index c = 0; c < out.cols(); ++c) out(r, c) = d.ieee();
      return out;
    }
  }
  static void write(Encoder& e, const Matrix& v) {
    if constexpr (R == 1 || C == 1) {
      e.u64(v.size());
      for (Eigen::Index i = 0; i < v.size(); ++i) e.ieee(v(i));
    } else {
      e.u64(v.rows());
      e.u64(v.cols());
      for (Eigen::Index r = 0; r < v.rows(); ++r)
        for (Eigen::Index c = 0; c < v.cols(); ++c) e.ieee(v(r, c));
    }
  }
};

inline void error(char* out, size_t size, const char* text) noexcept {
  if (!out || !size) return;
  const size_t n = std::min(size - 1, std::strlen(text));
  std::memcpy(out, text, n);
  out[n] = '\0';
}
// Generated below, one typed dispatch case per supported concrete wrapper.
void dispatch(uint32_t, Decoder&, stan::rng_t&, std::ostream&, Encoder&);

// A function-only plugin owns its output buffers. Serialize calls to this
// library: stanc profiles and arbitrary user functions may use shared state.
std::mutex call_mutex;
} // namespace ps_functions

extern "C" PS_FUNCTION_EXPORT int ps_functions_abi() noexcept { return 1; }
extern "C" PS_FUNCTION_EXPORT void ps_functions_free(uint8_t* result) noexcept { delete[] result; }
extern "C" PS_FUNCTION_EXPORT int ps_functions_call(uint32_t index, const uint8_t* input,
    size_t input_size, uint32_t seed, uint32_t chain, int32_t threads, uint8_t** result,
    size_t* result_size, char* error, size_t error_size) noexcept {
  if (result) *result = nullptr;
  if (result_size) *result_size = 0;
  try {
    using namespace ps_functions;
    require(result && result_size && threads > 0 && chain > 0, "Invalid standalone function request");
    std::lock_guard<std::mutex> guard(call_mutex);
    Decoder args(input, input_size);
    Encoder response;
    std::ostringstream messages;
    tbb::task_arena arena(threads);
    arena.execute([&] {
      stan::math::ChainableStack stack;
      stan::math::nested_rev_autodiff nested;
      auto rng = stan::services::util::create_rng(seed, chain);
      dispatch(index, args, rng, messages, response);
    });
    const auto text = messages.str();
    response.u64(text.size());
    require(text.size() <= ps_state::max_bytes - response.bytes.size(), "Stan function output too large");
    response.bytes.insert(response.bytes.end(), text.begin(), text.end());
    auto output = std::make_unique<uint8_t[]>(response.bytes.size());
    std::memcpy(output.get(), response.bytes.data(), response.bytes.size());
    *result_size = response.bytes.size();
    *result = output.release();
    return 0;
  } catch (const std::exception& e) {
    ps_functions::error(error, error_size, e.what());
  } catch (...) {
    ps_functions::error(error, error_size, "Unknown standalone Stan function exception");
  }
  return 1;
}

// Additive ABI-1 entry point. Each frame has its own decoder and AD scope;
// errors discard the whole response, with the failing row identified.
extern "C" PS_FUNCTION_EXPORT int ps_functions_batch(uint32_t index, const uint8_t* input,
    size_t input_size, uint32_t seed, uint32_t chain, int32_t threads, uint8_t** result,
    size_t* result_size, char* error, size_t error_size) noexcept {
  if (result) *result = nullptr;
  if (result_size) *result_size = 0;
  try {
    using namespace ps_functions;
    require(result && result_size && threads > 0 && chain > 0, "Invalid standalone batch request");
    std::lock_guard<std::mutex> guard(call_mutex);
    Decoder batch(input, input_size);
    const size_t count = batch.count(batch.remaining / 8);
    // count() consumes the count word, leaving at least eight bytes per row.
    require(count > 0 && count <= batch.remaining / 8, "Invalid standalone batch count");
    Encoder response;
    response.u64(count);
    std::ostringstream messages;
    tbb::task_arena arena(threads);
    arena.execute([&] {
      stan::math::ChainableStack stack;
      auto rng = stan::services::util::create_rng(seed, chain);
      for (size_t row = 0; row < count; ++row) {
        try {
          const size_t size = batch.count(batch.remaining);
          require(size <= batch.remaining, "Truncated standalone batch row");
          Decoder args(batch.p, size);
          batch.p += size;
          batch.remaining -= size;
          stan::math::nested_rev_autodiff nested;
          dispatch(index, args, rng, messages, response);
          args.done();
        } catch (const std::exception& e) {
          throw std::runtime_error("Standalone batch row " + std::to_string(row) + ": " + e.what());
        } catch (...) {
          throw std::runtime_error("Unknown standalone exception at batch row " + std::to_string(row));
        }
      }
      batch.done();
    });
    const auto text = messages.str();
    response.u64(text.size());
    require(text.size() <= ps_state::max_bytes - response.bytes.size(), "Stan function batch output too large");
    response.bytes.insert(response.bytes.end(), text.begin(), text.end());
    auto output = std::make_unique<uint8_t[]>(response.bytes.size());
    std::memcpy(output.get(), response.bytes.data(), response.bytes.size());
    *result_size = response.bytes.size();
    *result = output.release();
    return 0;
  } catch (const std::exception& e) {
    ps_functions::error(error, error_size, e.what());
  } catch (...) {
    ps_functions::error(error, error_size, "Unknown standalone Stan batch exception");
  }
  return 1;
}

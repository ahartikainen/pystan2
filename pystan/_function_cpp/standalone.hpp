// GPL-3.0-only. Separate C ABI for stanc's concrete standalone wrappers.
// This code is appended to the generated translation unit, not the model PCH.
#include "state_codec.hpp"
#include <stan/services/util/create_rng.hpp>
#include <stan/math/rev/core/chainablestack.hpp>
#include <tbb/task_arena.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <algorithm>
#include <cstring>
#include <complex>
#include <tuple>
#include <type_traits>
#include <utility>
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
using ps_state::Encoder;
// Standalone-only segmented decoder. Keep the checkpoint decoder and its ABI
// unchanged. Every borrowed segment consists of whole little-endian words.
struct Segment { const uint8_t* data; size_t size; };
struct Decoder {
  const uint8_t* p = nullptr;
  size_t remaining = 0;
  const Segment* segments = nullptr;
  size_t next = 0, count_segments = 0, available = 0;
  Decoder(const uint8_t* data, size_t n) : p(data), remaining(n), available(n) {
    if (!data || n > ps_state::max_bytes) throw std::invalid_argument("Invalid standalone input size");
  }
  Decoder(const Segment* data, size_t n) : segments(data), count_segments(n) {
    if (!data && n) throw std::invalid_argument("Missing standalone input segments");
    for (size_t i = 0; i < n; ++i) {
      const auto& seg = data[i];
      if (!seg.data || !seg.size || seg.size % 8 || seg.size > ps_state::max_bytes - remaining)
        throw std::invalid_argument("Invalid standalone input segment");
      remaining += seg.size;
    }
  }
  uint64_t u64() {
    if (remaining < 8) throw std::invalid_argument("Truncated native checkpoint");
    if (available < 8 && next < count_segments) {
      const auto& seg = segments[next++];
      p = seg.data;
      available = seg.size;
    }
    if (available < 8) throw std::invalid_argument("Truncated native checkpoint");
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i) value |= uint64_t(p[i]) << (8*i);
    p += 8;
    available -= 8;
    remaining -= 8;
    return value;
  }
  size_t count(size_t upper) {
    const auto n = u64();
    if (n > upper) throw std::invalid_argument("Invalid checkpoint count");
    return static_cast<size_t>(n);
  }
  double ieee() {
    const auto bits = u64();
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }
  void done() const {
    if (remaining) throw std::invalid_argument("Trailing native checkpoint bytes");
  }
};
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
template <> struct Codec<std::complex<double>> {
  static std::complex<double> read(Decoder& d) {
    return {d.ieee(), d.ieee()};
  }
  static void write(Encoder& e, const std::complex<double>& v) {
    e.ieee(v.real());
    e.ieee(v.imag());
  }
};
template <class... T> struct Codec<std::tuple<T...>> {
  using Tuple = std::tuple<T...>;
  static Tuple read(Decoder& d) {
    // Braced initialization sequences reads left to right, unlike ordinary
    // constructor arguments.
    return Tuple{Codec<T>::read(d)...};
  }
  static void write(Encoder& e, const Tuple& v) {
    std::apply([&](const auto&... x) { (Codec<std::decay_t<decltype(x)>>::write(e, x), ...); }, v);
  }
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
template <class T, int R, int C> struct Codec<Eigen::Matrix<T, R, C>> {
  using Matrix = Eigen::Matrix<T, R, C>;
  static constexpr size_t word_bytes = std::is_same_v<T, std::complex<double>> ? 16 : 8;
  static Matrix read(Decoder& d) {
    if constexpr (R == 1 || C == 1) {
      const size_t n = dimension(d);
      require(n <= d.remaining / word_bytes, "Truncated Stan vector");
      Matrix out(n);
      for (Eigen::Index i = 0; i < out.size(); ++i) out(i) = Codec<T>::read(d);
      return out;
    } else {
      const size_t rows = dimension(d), cols = dimension(d);
      require(uint64_t(rows) * uint64_t(cols) <= d.remaining / word_bytes, "Truncated Stan matrix");
      Matrix out(rows, cols);
      for (Eigen::Index r = 0; r < out.rows(); ++r)
        for (Eigen::Index c = 0; c < out.cols(); ++c) out(r, c) = Codec<T>::read(d);
      return out;
    }
  }
  static void write(Encoder& e, const Matrix& v) {
    if constexpr (R == 1 || C == 1) {
      e.u64(v.size());
      for (Eigen::Index i = 0; i < v.size(); ++i) Codec<T>::write(e, v(i));
    } else {
      e.u64(v.rows());
      e.u64(v.cols());
      for (Eigen::Index r = 0; r < v.rows(); ++r)
        for (Eigen::Index c = 0; c < v.cols(); ++c) Codec<T>::write(e, v(r, c));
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
static int ps_functions_batch_impl(bool shared_layout, bool parallel_rows, bool seeded, uint32_t index, const uint8_t* input,
    size_t input_size, uint32_t seed, uint32_t chain, int32_t threads, uint8_t** result,
    size_t* result_size, char* error, size_t error_size) noexcept {
  if (result) *result = nullptr;
  if (result_size) *result_size = 0;
  try {
    using namespace ps_functions;
    require(result && result_size && threads > 0 && chain > 0, "Invalid standalone batch request");
    std::lock_guard<std::mutex> guard(call_mutex);
    ps_state::Decoder batch(input, input_size);
    const size_t count = batch.count(batch.remaining / 8);
    require(count > 0, "Invalid standalone batch count");
    require(!seeded || count - 1 <= UINT32_MAX - chain, "Standalone RNG chain range exceeds uint32");
    struct Frame { const uint8_t* data = nullptr; size_t size = 0; };
    auto frame = [&]() {
      const size_t size = batch.count(batch.remaining);
      require(size <= batch.remaining, "Truncated standalone batch frame");
      Frame f{batch.p, size};
      batch.p += size;
      batch.remaining -= size;
      return f;
    };
    std::vector<Frame> shared;
    std::vector<uint8_t> scratch;
    if (shared_layout) {
      const size_t n = batch.count(batch.remaining / 8);
      require(n > 0 && n <= batch.remaining / 8, "Invalid standalone shared argument count");
      // Each supported argument contains at least one aligned binary word.
      // Do not reserve a multi-gigabyte descriptor table for malformed input.
      require(n <= 65536, "Too many standalone shared arguments");
      shared.reserve(n);
      size_t varying = 0;
      for (size_t i = 0; i < n; ++i) {
        const auto flag = batch.u64();
        require(flag <= 1, "Invalid standalone shared argument flag");
        if (flag) {
          auto f = frame();
          require(f.size >= 8 && f.size % 8 == 0, "Invalid standalone shared argument frame");
          shared.push_back(f);
        } else { shared.emplace_back(); ++varying; }
      }
      require(varying > 0 && count <= batch.remaining / 8 / varying,
              "Invalid standalone shared batch count");
    } else {
      require(count <= batch.remaining / 8, "Invalid standalone batch count");
    }
    Encoder response;
    response.u64(count);
    std::ostringstream messages;
    tbb::task_arena arena(threads);
    if (parallel_rows) {
      // A parallel chunk keeps one encoded result per row until ordered merge.
      // Bound descriptor overhead even for callers bypassing Python chunking.
      require(count <= 65536, "Too many rows in standalone parallel batch chunk");
      require(threads <= 256, "Too many standalone batch workers");
#ifndef STAN_THREADS
      throw std::runtime_error("Parallel standalone batches require STAN_THREADS");
#else
      std::vector<Frame> rows;
      rows.reserve(count);
      for (size_t row = 0; row < count; ++row) {
        try {
          if (shared_layout) {
            const auto* start = batch.p;
            for (const auto& common : shared) {
              if (!common.data) {
                const auto f = frame();
                require(f.size >= 8 && f.size % 8 == 0, "Invalid standalone argument frame");
              }
            }
            rows.push_back({start, size_t(batch.p - start)});
          } else rows.push_back(frame());
        } catch (const std::exception& e) {
          throw std::runtime_error("Standalone batch row " + std::to_string(row) + ": " + e.what());
        }
      }
      batch.done();
      struct RowResult { std::vector<uint8_t> bytes; std::string text, error; };
      std::vector<RowResult> results(count);
      std::mutex budget_mutex;
      size_t retained = 16;  // batch count and final message length
      arena.execute([&] {
        tbb::parallel_for(tbb::blocked_range<size_t>(0, count), [&](const auto& range) {
          stan::math::ChainableStack stack;
          std::vector<uint8_t> scratch;
          for (size_t row = range.begin(); row < range.end(); ++row) {
            // Do not let a nested Stan TBB operation steal another outer row
            // on this thread while its reverse-mode tape is active.
            tbb::this_task_arena::isolate([&] {
              auto& dst = results[row];
              try {
                auto f = rows[row];
                if (shared_layout) {
                  ps_state::Decoder varying(f.data, f.size);
                  scratch.clear();
                  for (const auto& common : shared) {
                    Frame part = common;
                    if (!part.data) {
                      const size_t size = varying.count(varying.remaining);
                      require(size <= varying.remaining, "Truncated standalone argument frame");
                      part = {varying.p, size};
                      varying.p += size;
                      varying.remaining -= size;
                    }
                    require(part.size <= ps_state::max_bytes - scratch.size(), "Standalone batch row too large");
                    scratch.insert(scratch.end(), part.data, part.data + part.size);
                  }
                  varying.done();
                  f = {scratch.data(), scratch.size()};
                }
                Decoder args(f.data, f.size);
                Encoder output;
                std::ostringstream stream;
                stan::math::nested_rev_autodiff nested;
                // Each seeded row owns its stream, independent of scheduling.
                auto rng = stan::services::util::create_rng(seed, seeded ? chain + static_cast<uint32_t>(row) : chain);
                dispatch(index, args, rng, stream, output);
                args.done();
                auto text = stream.str();
                {
                  std::lock_guard<std::mutex> lock(budget_mutex);
                  require(output.bytes.size() <= ps_state::max_bytes - retained &&
                          text.size() <= ps_state::max_bytes - retained - output.bytes.size(),
                          "Stan function batch output too large");
                  retained += output.bytes.size() + text.size();
                }
                dst.bytes = std::move(output.bytes);
                dst.text = std::move(text);
              } catch (const std::exception& e) {
                dst.error = e.what();
                if (dst.error.empty()) dst.error = "Unknown standalone exception";
              } catch (...) {
                dst.error = "Unknown standalone exception";
              }
            });
          }
        });
      });
      // Prefer the lowest failing row, independently of scheduling. Do not
      // publish any result or message if a row failed.
      for (size_t row = 0; row < count; ++row)
        if (!results[row].error.empty())
          throw std::runtime_error("Standalone batch row " + std::to_string(row) + ": " + results[row].error);
      response.bytes.reserve(retained);
      for (auto& row : results) {
        response.bytes.insert(response.bytes.end(), row.bytes.begin(), row.bytes.end());
        messages << row.text;
        std::vector<uint8_t>().swap(row.bytes);
        std::string().swap(row.text);
      }
#endif
    } else arena.execute([&] {
      stan::math::ChainableStack stack;
      auto rng = stan::services::util::create_rng(seed, chain);
      for (size_t row = 0; row < count; ++row) {
        try {
          Frame row_frame;
          if (shared_layout) {
            scratch.clear();
            for (const auto& common : shared) {
              const auto f = common.data ? common : frame();
              require(f.size >= 8 && f.size % 8 == 0, "Invalid standalone argument frame");
              require(f.size <= ps_state::max_bytes - scratch.size(), "Standalone batch row too large");
              scratch.insert(scratch.end(), f.data, f.data + f.size);
            }
            // Valid numerical arguments occupy at least one word. Leave
            // malformed empty rows to the ordinary decoder's validation.
            require(!scratch.empty(), "Empty standalone shared batch row");
            row_frame = {scratch.data(), scratch.size()};
          } else {
            row_frame = frame();
          }
          Decoder args(row_frame.data, row_frame.size);
          stan::math::nested_rev_autodiff nested;
          if (seeded) {
            auto row_rng = stan::services::util::create_rng(seed, chain + static_cast<uint32_t>(row));
            dispatch(index, args, row_rng, messages, response);
          } else dispatch(index, args, rng, messages, response);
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

extern "C" PS_FUNCTION_EXPORT int ps_functions_batch(uint32_t index, const uint8_t* input,
    size_t input_size, uint32_t seed, uint32_t chain, int32_t threads, uint8_t** result,
    size_t* result_size, char* error, size_t error_size) noexcept {
  return ps_functions_batch_impl(false, false, false, index, input, input_size, seed, chain, threads,
                                 result, result_size, error, error_size);
}
// Additive ABI-1 compact layout: shared argument frames are stored once.
extern "C" PS_FUNCTION_EXPORT int ps_functions_batch_shared(uint32_t index, const uint8_t* input,
    size_t input_size, uint32_t seed, uint32_t chain, int32_t threads, uint8_t** result,
    size_t* result_size, char* error, size_t error_size) noexcept {
  return ps_functions_batch_impl(true, false, false, index, input, input_size, seed, chain, threads,
                                 result, result_size, error, error_size);
}

// Additive ABI-1 parallel symbols; the threads parameter is the total TBB
// arena concurrency, rather than a separate inner-thread multiplier.
extern "C" PS_FUNCTION_EXPORT int ps_functions_batch_parallel(uint32_t index, const uint8_t* input,
    size_t input_size, uint32_t seed, uint32_t chain, int32_t workers, uint8_t** result,
    size_t* result_size, char* error, size_t error_size) noexcept {
  return ps_functions_batch_impl(false, true, false, index, input, input_size, seed, chain, workers,
                                 result, result_size, error, error_size);
}
extern "C" PS_FUNCTION_EXPORT int ps_functions_batch_shared_parallel(uint32_t index, const uint8_t* input,
    size_t input_size, uint32_t seed, uint32_t chain, int32_t workers, uint8_t** result,
    size_t* result_size, char* error, size_t error_size) noexcept {
  return ps_functions_batch_impl(true, true, false, index, input, input_size, seed, chain, workers,
                                 result, result_size, error, error_size);
}

// Seeded entry points retain the legacy deterministic batch ABI. The caller
// supplies the first row's chain ID; all subsequent IDs are consecutive.
extern "C" PS_FUNCTION_EXPORT int ps_functions_batch_seeded(uint32_t index,
    const uint8_t* input, size_t input_size, uint32_t seed, uint32_t chain, int32_t threads,
    uint8_t** result, size_t* result_size, char* error, size_t error_size) noexcept {
  return ps_functions_batch_impl(false, false, true, index, input, input_size, seed, chain, threads,
                                 result, result_size, error, error_size);
}
extern "C" PS_FUNCTION_EXPORT int ps_functions_batch_seeded_shared(uint32_t index,
    const uint8_t* input, size_t input_size, uint32_t seed, uint32_t chain, int32_t threads,
    uint8_t** result, size_t* result_size, char* error, size_t error_size) noexcept {
  return ps_functions_batch_impl(true, false, true, index, input, input_size, seed, chain, threads,
                                 result, result_size, error, error_size);
}
extern "C" PS_FUNCTION_EXPORT int ps_functions_batch_seeded_parallel(uint32_t index,
    const uint8_t* input, size_t input_size, uint32_t seed, uint32_t chain, int32_t threads,
    uint8_t** result, size_t* result_size, char* error, size_t error_size) noexcept {
  return ps_functions_batch_impl(false, true, true, index, input, input_size, seed, chain, threads,
                                 result, result_size, error, error_size);
}
extern "C" PS_FUNCTION_EXPORT int ps_functions_batch_seeded_shared_parallel(uint32_t index,
    const uint8_t* input, size_t input_size, uint32_t seed, uint32_t chain, int32_t threads,
    uint8_t** result, size_t* result_size, char* error, size_t error_size) noexcept {
  return ps_functions_batch_impl(true, true, true, index, input, input_size, seed, chain, threads,
                                 result, result_size, error, error_size);
}

// Additive ABI-1 input path. Row offsets index borrowed immutable segments;
// the Python caller keeps all backing arrays alive until this call returns.
// Output uses the same wire format; a separate opaque owner retains the encoder allocation.
static int ps_functions_segments_impl(bool seeded, uint32_t index,
    const ps_functions::Segment* segments, size_t segment_count,
    const size_t* offsets, size_t rows, int32_t batch, int32_t parallel,
    uint32_t seed, uint32_t chain, int32_t threads, uint8_t** result,
    size_t* result_size, char* error, size_t error_size, void** owner) noexcept {
  if (result) *result = nullptr;
  if (result_size) *result_size = 0;
  if (owner) *owner = nullptr;
  try {
    using namespace ps_functions;
    require(result && result_size && owner && offsets && threads > 0 && chain > 0 &&
            (batch == 0 || batch == 1) && (parallel == 0 || parallel == 1),
            "Invalid standalone segmented request");
    require(rows > 0 && rows <= 65536 && (batch || rows == 1) &&
            (!parallel || (batch && threads <= 256)) && segment_count <= 1048576 &&
            (segments || segment_count == 0), "Invalid standalone segmented batch size");
    require(!seeded || (batch && rows - 1 <= UINT32_MAX - chain),
            "Standalone RNG chain range exceeds uint32");
    require(offsets[0] == 0 && offsets[rows] == segment_count,
            "Invalid standalone segment offsets");
    for (size_t row = 0; row < rows; ++row)
      require(offsets[row] <= offsets[row + 1] && offsets[row + 1] <= segment_count,
              "Invalid standalone segment offsets");
    std::lock_guard<std::mutex> guard(call_mutex);
    Encoder response;
    if (batch) response.u64(rows);
    std::ostringstream messages;
    tbb::task_arena arena(threads);
    auto evaluate = [&](size_t row, Encoder& out, std::ostream& text, stan::rng_t& rng) {
      Decoder args(segments ? segments + offsets[row] : nullptr,
                   offsets[row + 1] - offsets[row]);
      stan::math::nested_rev_autodiff nested;
      dispatch(index, args, rng, text, out);
      args.done();
    };
    if (parallel) {
#ifndef STAN_THREADS
      throw std::runtime_error("Parallel standalone batches require STAN_THREADS");
#else
      struct RowResult { std::vector<uint8_t> bytes; std::string text, error; };
      std::vector<RowResult> results(rows);
      size_t retained = 16;
      std::mutex budget_mutex;
      arena.execute([&] {
        tbb::parallel_for(tbb::blocked_range<size_t>(0, rows), [&](const auto& range) {
          stan::math::ChainableStack stack;
          for (size_t row = range.begin(); row < range.end(); ++row) {
            tbb::this_task_arena::isolate([&] {
              auto& dst = results[row];
              try {
                Encoder out;
                std::ostringstream text;
                auto rng = stan::services::util::create_rng(seed, seeded ? chain + static_cast<uint32_t>(row) : chain);
                evaluate(row, out, text, rng);
                auto str = text.str();
                {
                  std::lock_guard<std::mutex> lock(budget_mutex);
                  require(out.bytes.size() <= ps_state::max_bytes - retained &&
                          str.size() <= ps_state::max_bytes - retained - out.bytes.size(),
                          "Stan function batch output too large");
                  retained += out.bytes.size() + str.size();
                }
                dst.bytes = std::move(out.bytes);
                dst.text = std::move(str);
              } catch (const std::exception& e) {
                dst.error = e.what();
                if (dst.error.empty()) dst.error = "Unknown standalone exception";
              } catch (...) { dst.error = "Unknown standalone exception"; }
            });
          }
        });
      });
      for (size_t row = 0; row < rows; ++row)
        if (!results[row].error.empty())
          throw std::runtime_error("Standalone batch row " + std::to_string(row) + ": " + results[row].error);
      response.bytes.reserve(retained);
      for (auto& row : results) {
        response.bytes.insert(response.bytes.end(), row.bytes.begin(), row.bytes.end());
        messages << row.text;
        std::vector<uint8_t>().swap(row.bytes);
        std::string().swap(row.text);
      }
#endif
    } else arena.execute([&] {
      stan::math::ChainableStack stack;
      auto rng = stan::services::util::create_rng(seed, chain);
      for (size_t row = 0; row < rows; ++row) {
        try {
          if (seeded) {
            auto row_rng = stan::services::util::create_rng(seed, chain + static_cast<uint32_t>(row));
            evaluate(row, response, messages, row_rng);
          } else evaluate(row, response, messages, rng);
        }
        catch (const std::exception& e) {
          if (!batch) throw;
          throw std::runtime_error("Standalone batch row " + std::to_string(row) + ": " + e.what());
        } catch (...) {
          if (!batch) throw;
          throw std::runtime_error("Unknown standalone exception at batch row " + std::to_string(row));
        }
      }
    });
    const auto text = messages.str();
    response.u64(text.size());
    require(text.size() <= ps_state::max_bytes - response.bytes.size(), "Stan function output too large");
    response.bytes.insert(response.bytes.end(), text.begin(), text.end());
    // Transfer the encoder allocation itself, avoiding the final vector-to-
    // new[] copy. The separate opaque owner is freed by its matching symbol.
    auto output = std::make_unique<std::vector<uint8_t>>(std::move(response.bytes));
    *result_size = output->size();
    *result = output->data();
    *owner = output.release();
    return 0;
  } catch (const std::exception& e) {
    ps_functions::error(error, error_size, e.what());
  } catch (...) { ps_functions::error(error, error_size, "Unknown standalone segmented exception"); }
  return 1;
}
extern "C" PS_FUNCTION_EXPORT int ps_functions_segments(uint32_t index,
    const ps_functions::Segment* segments, size_t segment_count,
    const size_t* offsets, size_t rows, int32_t batch, int32_t parallel,
    uint32_t seed, uint32_t chain, int32_t threads, uint8_t** result,
    size_t* result_size, char* error, size_t error_size, void** owner) noexcept {
  return ps_functions_segments_impl(false, index, segments, segment_count, offsets, rows,
      batch, parallel, seed, chain, threads, result, result_size, error, error_size, owner);
}
extern "C" PS_FUNCTION_EXPORT int ps_functions_segments_seeded(uint32_t index,
    const ps_functions::Segment* segments, size_t segment_count,
    const size_t* offsets, size_t rows, int32_t batch, int32_t parallel,
    uint32_t seed, uint32_t chain, int32_t threads, uint8_t** result,
    size_t* result_size, char* error, size_t error_size, void** owner) noexcept {
  return ps_functions_segments_impl(true, index, segments, segment_count, offsets, rows,
      batch, parallel, seed, chain, threads, result, result_size, error, error_size, owner);
}
extern "C" PS_FUNCTION_EXPORT void ps_functions_segments_free(void* owner) noexcept {
  delete static_cast<std::vector<uint8_t>*>(owner);
}

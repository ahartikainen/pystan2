// GPL-3.0-only. Fixed numerical row layouts shared by both native toolchains.
#pragma once
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace ps {
inline constexpr size_t pathfinder_scalars = 6;
inline size_t pathfinder_history_width(size_t n) {
  if (n > (std::numeric_limits<size_t>::max() - pathfinder_scalars) / 4)
    throw std::overflow_error("Pathfinder history width overflow");
  return pathfinder_scalars + 4*n;
}
inline size_t multipath_history_width(size_t n) {
  const auto width = pathfinder_history_width(n);
  if (width == std::numeric_limits<size_t>::max())
    throw std::overflow_error("Multipath history width overflow");
  return width + 1;
}
inline size_t pathfinder_trace_rank(size_t n, int history_size, bool matrices) {
  if (!matrices) return 0;
  if (history_size < 1) throw std::invalid_argument("Invalid Pathfinder memory size");
  const auto m = static_cast<size_t>(history_size);
  return m >= n/2 + n%2 ? n : 2*m;
}
inline constexpr size_t pathfinder_trace_scalars = 9;
inline size_t pathfinder_trace_width(size_t n, size_t rank) {
  const auto max = std::numeric_limits<size_t>::max();
  if (!rank) return pathfinder_trace_scalars;
  if (rank > n || n > (max-pathfinder_trace_scalars)/2)
    throw std::overflow_error("Invalid Pathfinder trace dimensions");
  size_t width = pathfinder_trace_scalars + 2*n;
  if (rank > (max-width)/rank) throw std::overflow_error("Pathfinder L width overflow");
  width += rank*rank;
  if (n > (max-width)/rank) throw std::overflow_error("Pathfinder Q width overflow");
  return width + n*rank;
}
inline size_t trace_width(size_t n, int algorithm, size_t rank = 0) {
  const auto max = std::numeric_limits<size_t>::max();
  if (n > (max-6)/2) throw std::overflow_error("Trace width overflow");
  if (algorithm == 2 || algorithm == 3 || algorithm == 4) return 6+2*n;
  if (algorithm == 8 || algorithm == 10) return pathfinder_trace_width(n, rank);
  if (algorithm == 5) return 2+2*n;
  if (algorithm != 6) throw std::invalid_argument("Unsupported native trace algorithm");
  if (n && n+1 > max/n) throw std::overflow_error("ADVI factor width overflow");
  const size_t packed = n*(n+1)/2;
  if (packed > max-2-n) throw std::overflow_error("ADVI trace width overflow");
  return 2+n+packed;
}
inline size_t laplace_history_width(size_t n) {
  const auto max = std::numeric_limits<size_t>::max();
  if (n == max || n+1 > max / (n+1))
    throw std::overflow_error("Laplace history width overflow");
  return (n+1)*(n+1);
}
}

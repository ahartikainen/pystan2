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
inline size_t trace_width(size_t n, int algorithm) {
  const auto max = std::numeric_limits<size_t>::max();
  if (n > (max-6)/2) throw std::overflow_error("Trace width overflow");
  if (algorithm == 2 || algorithm == 3) return 6+2*n;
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

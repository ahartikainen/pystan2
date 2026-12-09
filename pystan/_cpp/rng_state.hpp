// GPL-3.0-only. Explicit integer serialization of the pinned MIXMAX stream.
#pragma once
#include "state_codec.hpp"
#include <array>
#include <locale>
#include <sstream>

namespace ps_state {
// Use Boost's documented stream representation, with a special case for the
// exhausted vector. Boost 1.87's reader rejects counter == N even though it
// is a valid state after the final element was consumed. Restoring N-1 and
// consuming exactly that element reconstructs the original state without
// changing its vector or sum. No seed replay or raw object bytes are used.
template<class RNG>
std::array<uint64_t, RNG::N + 3> rng_words(const RNG& rng) {
  std::ostringstream stream;
  stream.imbue(std::locale::classic());
  stream << rng;
  std::istringstream input(stream.str());
  input.imbue(std::locale::classic());
  std::array<uint64_t, RNG::N + 3> words{};
  for (auto& v : words) if (!(input >> v)) throw std::runtime_error("Invalid RNG stream");
  input >> std::ws;
  if (!input.eof() || words[0] != RNG::N) throw std::runtime_error("Unexpected RNG layout");
  return words;
}
template<class RNG> void save_rng(Encoder& e, const RNG& rng) {
  for (auto word : rng_words(rng)) e.u64(word);
}
template<class RNG> void restore_rng(Decoder& d, RNG& rng) {
  std::array<uint64_t, RNG::N + 3> words{};
  for (auto& word : words) word = d.u64();
  if (words[0] != RNG::N || !words[1] || words[1] > RNG::N)
    throw std::invalid_argument("Invalid MIXMAX checkpoint dimension or cursor");
  const uint64_t max = (RNG::max)();
  uint64_t sum = 0;
  bool nonzero = false;
  for (size_t i = 3; i < words.size(); ++i) {
    if (words[i] > max) throw std::invalid_argument("Invalid MIXMAX state value");
    nonzero = nonzero || (words[i] != 0 && words[i] != max);
    sum += words[i];
    sum = (sum & max) + (sum >> 61);
  }
  if (!nonzero || sum != words[2]) throw std::invalid_argument("Invalid MIXMAX state sum");
  bool exhausted = words[1] == RNG::N;
  std::ostringstream text;
  text.imbue(std::locale::classic());
  for (size_t i = 0; i < words.size(); ++i)
    text << (i == 1 && exhausted ? words[i] - 1 : words[i]) << ' ';
  std::istringstream input(text.str());
  input.imbue(std::locale::classic());
  if (!(input >> rng)) throw std::invalid_argument("Invalid MIXMAX checkpoint");
  if (exhausted) (void)rng();
  if (rng_words(rng) != words) throw std::runtime_error("MIXMAX restoration was not exact");
}
}  // namespace ps_state

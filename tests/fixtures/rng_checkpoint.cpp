// Exercise the exact codec against Boost MIXMAX (including an exhausted buffer).
#include "rng_state.hpp"
#include <boost/random/mixmax.hpp>
#include <stdexcept>

int main() {
  using Rng = boost::random::mixmax;
  bool saw_exhausted = false;
  for (uint32_t seed : {1u, 42u, 12345u}) {
    Rng original(0, 1, seed, 0);
    for (size_t i = 0; i < 2048; ++i) {
      ps_state::Encoder encoded;
      ps_state::save_rng(encoded, original);
      auto words = ps_state::rng_words(original);
      saw_exhausted = saw_exhausted || words[1] == Rng::N;
      ps_state::Decoder decoder(encoded.bytes.data(), encoded.bytes.size());
      Rng restored(1);
      ps_state::restore_rng(decoder, restored);
      decoder.done();
      if (!(original == restored)) throw std::runtime_error("Restored RNG state differs");
      auto copy = original;
      for (int j = 0; j < 31; ++j)
        if (copy() != restored()) throw std::runtime_error("Restored RNG draws differ");
      (void)original();
    }
  }
  if (!saw_exhausted) throw std::runtime_error("Exhausted cursor not exercised");
  Rng r(42);
  ps_state::Encoder e;
  ps_state::save_rng(e, r);
  e.bytes[0] = 0;
  ps_state::Decoder invalid(e.bytes.data(), e.bytes.size());
  try { ps_state::restore_rng(invalid, r); }
  catch (const std::invalid_argument&) { return 0; }
  throw std::runtime_error("Corrupt RNG checkpoint accepted");
}

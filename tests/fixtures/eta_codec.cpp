#include "eta_state.hpp"
#include <cassert>
#include <cmath>

int main() {
  ps::EtaState state;
  state.start(-10.0);
  assert(state.candidate() == 100);
  state.within = 2;
  ps_state::Encoder e;
  state.save(e);
  ps::EtaState restored;
  ps_state::Decoder d(e.bytes.data(), e.bytes.size());
  restored.restore(d, 5, true);
  d.done();
  assert(restored.within == 2 && restored.updates(5) == 2);
  restored.finish_trial(-20);
  assert(restored.active && restored.candidate() == 10);
  restored.finish_trial(-8);
  restored.finish_trial(-9);
  assert(!restored.active && restored.selected == 10 && restored.trials == 3);
  ps_state::Encoder complete;
  restored.save(complete);
  ps_state::Decoder c(complete.bytes.data(), complete.bytes.size());
  ps::EtaState again;
  again.restore(c, 5, true); c.done();
  assert(again.selected == 10 && again.scores == restored.scores);

  ps::EtaState last;
  last.start(0);
  last.finish_trial(-4); last.finish_trial(-3); last.finish_trial(-2);
  last.finish_trial(-1); last.finish_trial(1);
  assert(!last.active && last.selected == 0.01 && last.trials == 5);
  ps::EtaState failed;
  failed.start(0);
  bool threw = false;
  try { for (int i=0; i<5; ++i) failed.finish_trial(-1); }
  catch (const std::domain_error&) { threw = true; }
  assert(threw);
  auto corrupt = complete.bytes;
  corrupt[0] = 1; // impossible active phase after early stopping
  ps_state::Decoder bad(corrupt.data(), corrupt.size());
  threw = false;
  try { again.restore(bad, 5, true); }
  catch (const std::invalid_argument&) { threw = true; }
  assert(threw);
}

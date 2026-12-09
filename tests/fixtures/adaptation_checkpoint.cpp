// Exercise the real checkpoint codec on stand-in adaptation state objects.
#include "adaptation_state.hpp"
#include <cassert>
#include <iostream>

using namespace ps_state;
using stan::mcmc::stepsize_adaptation;

template<class Metric> void check_metric() {
  using Access = MetricAdaptationAccess<Metric>;
  for (size_t split=0; split<=40; ++split) {
    stepsize_adaptation dual, restored_dual;
    Metric metric, restored_metric;
    auto update = [](auto& a, auto& m, size_t i) {
      const double x = std::sin(i+0.125);
      a.update(x); m.update(x);
    };
    for (size_t i=0; i<split; ++i) update(dual, metric, i);
    Encoder encoded;
    DualAveragingAccess::save(encoded, dual);
    Access::save(encoded, metric);
    Decoder d(encoded.bytes.data(), encoded.bytes.size());
    DualAveragingAccess::restore(d, restored_dual, split);
    Access::restore(d, restored_metric, split);
    d.done();
    Encoder again;
    DualAveragingAccess::save(again, restored_dual);
    Access::save(again, restored_metric);
    assert(again.bytes == encoded.bytes);
    for (size_t i=split; i<40; ++i) {
      update(dual, metric, i); update(restored_dual, restored_metric, i);
    }
    Encoder a, b;
    DualAveragingAccess::save(a, dual); Access::save(a, metric);
    DualAveragingAccess::save(b, restored_dual); Access::save(b, restored_metric);
    assert(a.bytes == b.bytes);
    // Truncated and mismatched schedule data must fail closed.
    bool rejected = false;
    try {
      Decoder bad(encoded.bytes.data(), encoded.bytes.size()-1);
      DualAveragingAccess::restore(bad, restored_dual, split);
      Access::restore(bad, restored_metric, split);
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    auto wrong = encoded.bytes;
    wrong[32] ^= 1; // first effective schedule field follows four dual doubles
    rejected = false;
    try {
      Decoder bad(wrong.data(), wrong.size());
      DualAveragingAccess::restore(bad, restored_dual, split);
      Access::restore(bad, restored_metric, split);
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
}
int main() {
  check_metric<stan::mcmc::var_adaptation>();
  check_metric<stan::mcmc::covar_adaptation>();
  std::cout << "82 synthetic adaptation boundaries restored exactly\n";
}

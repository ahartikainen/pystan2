// GPL-3.0-only. Explicit control state for the Stan 2.40 ADVI eta grid search.
// Numerical gradient/ELBO operations are supplied by the native advi object.
#pragma once
#include "state_codec.hpp"
#include <array>
#include <algorithm>

namespace ps {
struct EtaState {
  static constexpr std::array<double, 5> candidates{{100., 10., 1., 0.1, 0.01}};
  static constexpr double failed_elbo = -std::numeric_limits<double>::max();
  bool active = false;
  size_t trials = 0, within = 0;
  double initial_elbo = 0, comparison = failed_elbo, selected = 0;
  std::array<double, 5> scores{};

  void start(double initial) {
    if (!std::isfinite(initial)) throw std::domain_error("Nonfinite initial adaptation ELBO");
    initial_elbo = initial;
    active = true;
  }
  double candidate() const {
    if (!active || trials >= candidates.size()) throw std::logic_error("No active eta candidate");
    return candidates[trials];
  }
  size_t updates(size_t limit) const { return trials * limit + within; }
  // Match Stan's early stopping rule, which compares to the previous tested
  // candidate (not the global maximum of the entire grid).
  void finish_trial(double score) {
    const double current = candidate();
    if (!std::isfinite(score)) score = failed_elbo;
    scores[trials] = score;
    if (score < comparison && comparison > initial_elbo) {
      active = false;
    } else if (trials + 1 < candidates.size()) {
      comparison = score;
      selected = current;
    } else if (score > initial_elbo) {
      selected = current;
      active = false;
    } else {
      throw std::domain_error("All proposed ADVI step sizes failed");
    }
    ++trials;
    within = 0;
  }
  void save(ps_state::Encoder& e) const {
    e.u64(active); e.u64(trials); e.u64(within);
    e.real(initial_elbo); e.real(comparison); e.real(selected);
    for (double score : scores) e.real(score);
  }
  void restore(ps_state::Decoder& d, size_t limit, bool deferred) {
    active = d.count(1); trials = d.count(candidates.size());
    within = d.count(limit - 1);
    initial_elbo = d.real(); comparison = d.real(); selected = d.real();
    for (double& score : scores) score = d.real();
    if (!deferred) {
      if (active || trials || within || selected || initial_elbo || comparison != failed_elbo ||
          std::any_of(scores.begin(), scores.end(), [](double x){return x != 0;}))
        throw std::invalid_argument("Unexpected deferred ADVI adaptation state");
      return;
    }
    // Replay only the deterministic grid-selection decisions, not any model
    // evaluation or RNG operation. Reject inconsistent counters and scores.
    EtaState expected;
    expected.start(initial_elbo);
    for (size_t i = 0; i < trials; ++i) expected.finish_trial(scores[i]);
    if (expected.active != active || expected.selected != selected || expected.comparison != comparison ||
        expected.scores != scores || (!active && within))
      throw std::invalid_argument("Invalid ADVI eta adaptation checkpoint");
  }
};
}  // namespace ps

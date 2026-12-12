// GPL-3.0-only. Compact, observational events for explicitly owned algorithms.
#pragma once
#include "abi.h"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ps_state_trace {
constexpr size_t width = 9;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();
enum Event { optimizer_evaluation = 1, advi_gradient = 2, advi_elbo = 3,
             pathfinder_density = 4, pathfinder_candidate = 5,
             advi_gradient_sample = 6, advi_density_sample = 7,
             leapfrog = 8, nuts_subtree = 9, nuts_criterion = 10, nuts_expansion = 11, stepsize_probe = 12 };
struct Sink {
  ps_history_fn write;
  void* arg;
  bool failed = false;
  size_t iteration = 0;
  double candidate = missing, eta = missing;
};
inline thread_local Sink* active = nullptr;
struct Scope {
  Sink sink;
  Sink* previous;
  Scope(ps_history_fn fn, void* arg) : sink{fn, arg}, previous(active) {
    active = fn ? &sink : nullptr;
  }
  ~Scope() { active = previous; }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  void finish() const {
    if (sink.failed) throw std::runtime_error("Native state trace sink rejected a row");
  }
};
inline bool enabled() noexcept { return active != nullptr; }
// Fixed-width scalar rows. No Python calls, RNG calls or model evaluations.
inline void emit(size_t iteration, Event event, double trial = missing,
                 double status = 0, double accepted = missing, double step = missing,
                 double value = missing, double norm = missing, double auxiliary = missing) {
  if (!active || active->failed) return;
  const double row[] = {static_cast<double>(iteration), static_cast<double>(event),
                        trial, status, accepted, step, value, norm, auxiliary};
  // Do not throw into upstream code which catches failed numerical trials.
  // Report sink failure only after returning from the algorithm.
  if (active->write(active->arg, row, width)) active->failed = true;
}
inline void context(size_t iteration, double candidate = missing, double eta = missing) noexcept {
  if (!active) return;
  active->iteration = iteration;
  active->candidate = candidate;
  active->eta = eta;
}
inline void mc_sample(Event event, size_t attempt, bool failed,
                      double value = missing, double norm = missing) {
  if (!active) return;
  emit(active->iteration, event, static_cast<double>(attempt), failed ? 1 : 0,
       missing, active->eta, failed ? missing : value, failed ? missing : norm,
       active->candidate);
}
inline void trajectory_step(size_t step, double epsilon, double h, double h0, bool divergent = false) {
  if (!active) return;
  emit(active->iteration, leapfrog, static_cast<double>(step), divergent ? 1 : 0,
       missing, epsilon, h, missing, h-h0);
}
inline void tree(Event event, int depth, size_t steps, bool valid, bool divergent) {
  if (!active) return;
  emit(active->iteration, event, static_cast<double>(depth), divergent ? 1 : 0,
       valid ? 1 : 0, missing, missing, missing, static_cast<double>(steps));
}
inline void optimizer(size_t iteration, const double* row, size_t count) {
  if (!active) return;
  if (!row || count < 6 || (count-6)%2) throw std::runtime_error("Invalid optimizer trace row");
  double norm = missing;
  if (row[2] == 0) {
    norm = 0;
    for (size_t j = 6+(count-6)/2; j < count; ++j) norm = std::hypot(norm, row[j]);
  }
  emit(iteration, optimizer_evaluation, row[1], row[2], row[3], row[4], row[5], norm);
}
}

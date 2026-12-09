// GPL-3.0-only. Observational hooks for the pinned upstream headers.
// A scope is active only on a synchronous optimizer/ADVI service thread.
#pragma once
#include "abi.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ps_trace {
struct Trace {
  const ps_options& options;
  std::vector<double> row;
  size_t seen = 0, iteration = 0, search = 0;
  bool pending = false;
  explicit Trace(const ps_options& o) : options(o) {}
  void emit() {
    if (seen++ < options.trace_limit &&
        options.trace(options.trace_arg, row.data(), row.size()))
      throw std::runtime_error("Native trace sink rejected a row");
  }
  void flush(bool accepted) {
    if (pending) {
      row[3] = accepted ? 1.0 : 0.0;
      pending = false;
      emit();
    }
  }
};
inline thread_local Trace* active = nullptr;
struct Scope {
  Trace trace;
  Trace* previous;
  explicit Scope(const ps_options& o) : trace(o), previous(active) {
    active = (o.trace || o.eta_history) ? &trace : nullptr;
  }
  ~Scope() { active = previous; }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  void finish() const {
    if (trace.pending) throw std::runtime_error("Unfinished native line search trace");
    if (trace.options.trace && trace.options.trace_seen)
      *trace.options.trace_seen = trace.seen;
  }
};
inline void begin_search(size_t iteration, int reset) {
  if (!active || !active->options.trace) return;
  active->iteration = iteration;
  ++active->search;
  (void)reset;
}
inline void end_search(int status) {
  if (active && active->options.trace) active->flush(status == 0);
}
// Do not inspect potentially uninitialized objective/gradient on a failed
// evaluation. The original functor is called exactly once.
template<class Functor, class X, class F, class G>
int evaluate(Functor& func, X& x, F& f, G& g, double alpha, bool initial = false) {
  if (active && active->options.trace) active->flush(false);
  int status = func(x, f, g);
  if (!active || !active->options.trace) return status;
  auto& t = *active;
  const size_t n = static_cast<size_t>(x.size());
  if (t.seen >= t.options.trace_limit) { ++t.seen; return status; }
  t.row.assign(6 + 2*n, std::numeric_limits<double>::quiet_NaN());
  t.row[0] = static_cast<double>(t.iteration);
  t.row[1] = static_cast<double>(t.search);
  t.row[2] = static_cast<double>(status);
  t.row[4] = alpha;
  for (size_t j = 0; j < n; ++j) t.row[6+j] = x[j];
  if (!status) {
    if (static_cast<size_t>(g.size()) != n) throw std::runtime_error("Invalid native gradient width");
    t.row[5] = -f;
    for (size_t j = 0; j < n; ++j) t.row[6+n+j] = -g[j];
  }
  t.pending = true;
  if (initial) t.flush(status == 0);
  return status;
}
// Newton computes log density directly, not the negated BFGS objective.
// A base evaluation (alpha=0) represents the current point; trial acceptance
// mirrors the actual loop condition. No extra derivative calls are made.
template<class X, class G>
void newton_record(const X& x, double lp, const G& g, double alpha,
                   bool accepted, int status, bool base = false) {
  if (!active || !active->options.trace) return;
  auto& t = *active;
  if (base) {
    if (t.seen) { ++t.iteration; ++t.search; }
  } else if (t.search == 0) {
    // Search IDs distinguish the base evaluation from its candidate steps.
    ++t.search;
  }
  if (t.seen >= t.options.trace_limit) { ++t.seen; return; }
  const size_t n = static_cast<size_t>(x.size());
  t.row.assign(6 + 2*n, std::numeric_limits<double>::quiet_NaN());
  t.row[0] = static_cast<double>(t.iteration);
  t.row[1] = static_cast<double>(t.search);
  t.row[2] = static_cast<double>(status);
  t.row[3] = accepted ? 1.0 : 0.0;
  t.row[4] = alpha;
  for (size_t j = 0; j < n; ++j) t.row[6+j] = x[j];
  if (!status) {
    if (static_cast<size_t>(g.size()) != n) throw std::runtime_error("Invalid Newton gradient width");
    t.row[5] = lp;
    for (size_t j = 0; j < n; ++j) t.row[6+n+j] = g[j];
  }
  t.emit();
}
// Adaptation is a separate, tiny stream so it never changes the existing
// stochastic-ascent trace dimensions. The last row reports Stan's selected eta.
inline void eta_record(int phase, double eta, double elbo, bool failed = false) {
  if (!active || !active->options.eta_history) return;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  double values[] = {static_cast<double>(phase), eta, failed ? nan : elbo,
                     failed ? 1.0 : 0.0};
  if (active->options.eta_history(active->options.eta_history_arg, values, 4))
    throw std::runtime_error("Native ADVI adaptation sink rejected a row");
}
// Keep the stored fullrank factor in packed row-major lower-triangle order.
// It is the native factor (its diagonal need not be positive).
template<class Q>
auto append_scale(std::vector<double>& row, const Q& q, size_t n, int)
    -> decltype(q.omega(), void()) {
  const auto& scale = q.omega();
  for (size_t j = 0; j < n; ++j) row.push_back(scale[j]);
}
template<class Q>
auto append_scale(std::vector<double>& row, const Q& q, size_t n, long)
    -> decltype(q.L_chol(), void()) {
  const auto& L = q.L_chol();
  for (size_t j = 0; j < n; ++j)
    for (size_t k = 0; k <= j; ++k) row.push_back(L(j,k));
}
template<class Q>
void vi_state(int iteration, const Q& q, double eta, bool final) {
  if (!active || !active->options.trace) return;
  auto& t = *active;
  if (iteration && !final && iteration % t.options.trace_stride) return;
  const size_t n = static_cast<size_t>(q.dimension());
  if (t.seen >= t.options.trace_limit) { ++t.seen; return; }
  t.row.clear();
  t.row.push_back(static_cast<double>(iteration));
  t.row.push_back(eta);
  const auto& mean = q.mu();
  for (size_t j = 0; j < n; ++j) t.row.push_back(mean[j]);
  // Overload resolution distinguishes the two supported native families.
  append_scale(t.row, q, n, 0);
  t.emit();
}
}

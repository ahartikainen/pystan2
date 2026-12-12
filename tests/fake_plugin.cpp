#define PS_BUILD_PLUGIN
#include "abi.h"
#include "trace_hooks.hpp"
#include "state_trace.hpp"
#include <cstring>
#include <cstdio>
#include <string>
#include <chrono>
#include <thread>
#include <vector>
#include <limits>
#include <memory>
namespace {
struct MeanFieldFixture {
  std::vector<double> mean{1.0}, scale{-0.5};
  int dimension() const { return 1; }
  const auto& mu() const { return mean; }
  const auto& omega() const { return scale; }
};
struct FullRankFixture {
  std::vector<double> mean{1.0};
  double factor = 0.75;
  int dimension() const { return 1; }
  const auto& mu() const { return mean; }
  const FullRankFixture& L_chol() const { return *this; }
  double operator()(size_t, size_t) const { return factor; }
};
template<class Q>
void fixture_vi(const ps_options& o, Q q) {
  if (o.adapt) {
    ps_trace::eta_record(0, std::numeric_limits<double>::quiet_NaN(), -12.0);
    ps_trace::eta_record(1, 100, -1e300, true);
    ps_trace::eta_record(1, 10, -5.0);
    ps_trace::eta_record(1, 1, -6.0);
    ps_trace::eta_record(2, 10, std::numeric_limits<double>::quiet_NaN());
  }
  ps_trace::vi_state(0, q, 1, false);
  for (int i = 1; i <= o.iterations; ++i) {
    q.mean[0] += 0.125;
    ps_trace::vi_state(i, q, 1.0/i, i == o.iterations);
  }
}
void fixture_trace(const ps_options& o) {
  ps_trace::Scope scope(o);
  if (o.algorithm == 2 || o.algorithm == 3) {
    std::vector<double> x{2}, g{0};
    double f = 0;
    auto func = [](const auto& x, double& f, auto& g) {
      if (x[0] == 99) return 1;
      f = x[0]*x[0]/2;
      g[0] = x[0];
      return 0;
    };
    ps_trace::evaluate(func, x, f, g, 0, true);
    ps_trace::begin_search(1, 0);
    x[0] = 99;
    ps_trace::evaluate(func, x, f, g, 3);
    x[0] = -3;
    ps_trace::evaluate(func, x, f, g, 2);
    x[0] = 0;
    ps_trace::evaluate(func, x, f, g, 1);
    ps_trace::end_search(0);
  } else if (o.algorithm == 4) {
    std::vector<double> x{2}, g{-2};
    ps_trace::newton_record(x, -2, g, 0, true, 0, true);
    x[0] = 99;
    ps_trace::newton_record(x, -1e100, g, 1, false, 1);
    x[0] = -3; g[0] = 3;
    ps_trace::newton_record(x, -4.5, g, 0.5, false, 0);
    x[0] = 0; g[0] = 0;
    ps_trace::newton_record(x, 0, g, 0.25, true, 0);
  } else if (o.algorithm == 5) fixture_vi(o, MeanFieldFixture{});
  else if (o.algorithm == 6) fixture_vi(o, FullRankFixture{});
  scope.finish();
}
}
extern "C" int ps_abi_version() noexcept { return PS_ABI_VERSION; }
extern "C" void* ps_create(const char*, uint32_t, char*, size_t) noexcept { return new int(0); }
extern "C" void ps_destroy(void* p) noexcept { delete static_cast<int*>(p); }
extern "C" const char* ps_metadata(void*) noexcept { return "P\t1\nV\tx\nC\tx\nA\tx\nB\tx\nU\tx\nT\tx\nG\tx\n"; }
extern "C" const char* ps_adaptation(void*) noexcept { return "Step size = 1\n"; }
extern "C" int ps_run(void*, const char*, const ps_options* o, double* out, size_t rows,
                      size_t cols, size_t stride, const size_t* selected, ps_cancel_fn cancel, void* arg,
                      ps_progress_fn progress, void* progress_arg, char* err, size_t cap) noexcept {
  auto boundary = [&]() {
    if (o->boundary && o->boundary(o->boundary_arg)) {
      std::snprintf(err, cap, "Sampling cancelled");
      return true;
    }
    return false;
  };
  if (o->trace && (o->algorithm == 8 || o->algorithm == 10)) {
    // Synthetic one-dimensional dense approximation, interleaved by path.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const int paths = o->algorithm == 10 ? o->num_paths : 1;
    const size_t width = o->trace_matrices ? 13 : 9;
    for (int iter = 0; iter < 2; ++iter) {
      for (int path = paths; path >= 1; --path) {
        double row[] = {static_cast<double>(iter), static_cast<double>(path),
                        -2.0, -std::numeric_limits<double>::infinity(), 10, 1, 1, 1,
                        0.125, 1.0, 0.25, 0.5, nan};
        if (!iter) for (size_t j = 2; j < width; ++j) row[j] = nan;
        if (o->trace(o->trace_arg, row, width)) return 1;
      }
    }
    *o->trace_seen = 2 * paths;
  } else if (o->trace || o->eta_history) {
    try { fixture_trace(*o); }
    catch (const std::exception& e) { std::snprintf(err, cap, "%s", e.what()); return 1; }
  }
  if (o->history) {
    if (o->algorithm >= 2 && o->algorithm <= 4) {
      std::vector<double> history_row(cols);
      // Synthetic initialization and one or two steps, ending in the exact
      // point written by this fixture below. No claims about Stan inference.
      const size_t n = o->samples > 1 ? 3 : 2;
      for (size_t r = 0; r < n; ++r) {
        if (r && boundary()) return 1;
        for (size_t c = 0; c < cols; ++c)
          history_row[c] = 10000 * o->chain + 100 * c - static_cast<double>(n-1-r);
        if (o->history(o->history_arg, history_row.data(), cols)) return 1;
        if (o->seed == 991) std::this_thread::sleep_for(std::chrono::milliseconds(125));
      }
    } else if (o->algorithm == 5 || o->algorithm == 6) {
      for (int64_t iter = o->eval_elbo; iter <= o->iterations && iter <= 2LL*o->eval_elbo; iter += o->eval_elbo) {
        double row[] = {static_cast<double>(iter), 0.001234567890123 * iter, -1.234567890123 / iter};
        if (o->history(o->history_arg, row, 3)) return 1;
        if (boundary()) return 1;
        if (o->seed == 991) std::this_thread::sleep_for(std::chrono::milliseconds(125));
      }
    } else if (o->algorithm == 7) {
      double row[] = {-1.25, 2.0, -0.5, -4.0};
      if (o->history(o->history_arg, row, 4)) return 1;
    } else if (o->algorithm == 10) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      for (int iter = 0; iter < 2; ++iter) {
        for (int path = o->num_paths; path >= 1; --path) {
          double row[] = {static_cast<double>(iter), 1, 1, 1, 0.125, 1, 2.0, -0.5, 1.0, 0.25, static_cast<double>(path)};
          if (!iter) for (int j = 1; j < 6; ++j) row[j] = nan;
          if (o->history(o->history_arg, row, 11)) return 1;
        }
      }
    } else if (o->algorithm == 8) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      double initial[] = {0, nan, nan, nan, nan, nan, 2.0, -0.5, nan, nan};
      double step[] = {1, 1, 1, 1, 0.125, 1, 2.0, -0.5, 1.0, 0.25};
      if (o->history(o->history_arg, initial, 10) || o->history(o->history_arg, step, 10)) return 1;
    }
  }
  if (o->initial) {
    for (size_t j = 0; j < o->initial->unconstrained_size; ++j)
      o->initial->unconstrained[j] = -static_cast<double>(o->chain);
    for (size_t j = 0; j < o->initial->constrained_size; ++j)
      o->initial->constrained[j] = -static_cast<double>(o->chain);
    o->initial->seen = 1;
  }
  if (o->tuning) {
    o->tuning->stepsize = 0.125;
    o->tuning->has_step = 1;
    for (size_t j = 0; j < o->tuning->length; ++j) o->tuning->values[j] = 1.0;
    o->tuning->has_metric = 1;
  }
  for (size_t r = 0; r < rows; ++r) {
    if (cancel(arg)) {
      std::snprintf(err, cap, "Sampling cancelled");
      return 1;
    }
    if ((o->algorithm <= 1 || o->algorithm == 9) && boundary()) return 1;
    if (progress) progress(progress_arg, 0, r+1);
    for (size_t c = 0; c < cols; ++c)
      out[c * stride + r] = 10000 * o->chain + 100 * (selected ? selected[c] : c) + r;
    if (o->algorithm == 10 && !selected) {
      out[2 * stride + r] = 1 + r % o->num_paths;
      if (!o->calculate_lp && r / o->num_paths >= static_cast<size_t>(o->elbo_samples))
        out[stride + r] = std::numeric_limits<double>::quiet_NaN();
      // Deliberately corrupt one path ID to test rejection of incomplete allocations.
      if (o->seed == 992 && !o->psis_resample) out[2 * stride + r] = 1;
    }
    if (o->algorithm == 9 && !selected) out[3 * stride + r] = o->int_time;
    if (progress) progress(progress_arg, 1, r+1);
    // Test-only rendezvous: stop after two rows (including the ADVI center).
    // Require a consumer's cancellation rather than racing a finite delay.
    if (o->seed == 993 && r == 1) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
      while (!cancel(arg)) {
        if (std::chrono::steady_clock::now() >= deadline) {
          std::snprintf(err, cap, "Fixture timed out waiting for consumer cancellation");
          return 1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      std::snprintf(err, cap, "Sampling cancelled");
      return 1;
    }
    if (o->seed == 991) std::this_thread::sleep_for(std::chrono::milliseconds(35));
  }
  return 0;
}

extern "C" size_t ps_num_params(void*) noexcept { return 1; }
extern "C" size_t ps_num_constrained(void*, int, int) noexcept { return 1; }
extern "C" int ps_log_prob(void*, const double* x, size_t, int, int, double* lp,
                          char*, size_t) noexcept { *lp = -0.5*x[0]*x[0]; return 0; }
extern "C" int ps_evaluate(void*, const double* x, size_t, int, int, double* lp, double* g,
                          double* h, int, char*, size_t) noexcept {
  *lp = -0.5*x[0]*x[0]; g[0] = -x[0]; if(h) h[0] = -1; return 0;
}
extern "C" int ps_unconstrain(void*, const char*, double* x, size_t, char*, size_t) noexcept { x[0] = 2.; return 0; }
extern "C" int ps_unconstrain_array(void*, const double* x, size_t, double* y, size_t, char*, size_t) noexcept { y[0]=x[0]; return 0; }
extern "C" int ps_constrain(void*, const double* x, size_t, uint32_t, uint32_t, int, int,
                           double* y, size_t, char*, size_t) noexcept { y[0]=x[0]; return 0; }

extern "C" int ps_derivative_order() noexcept { return 1; }
extern "C" int ps_hvp(void*, const double* x, const double* v, size_t, int, int,
                       int, double* lp, double* hv, char*, size_t) noexcept {
  *lp = -0.5*x[0]*x[0]; hv[0] = -v[0]; return 0;
}

// MSVC records dllexport declarations as linker directives even when no
// caller references them. Supply a rejecting stub only on Windows; Unix
// fixtures deliberately lack the optional symbol to test legacy loading.
#ifdef _WIN32
extern "C" int ps_third_product(void*, const double*, const double*, const double*, size_t,
                                 int, int, double*, double*, double*, char* err, size_t cap) noexcept {
  if (err && cap) std::snprintf(err, cap, "Third-order autodiff unavailable");
  return -1;
}
#endif

// Deterministic stateful ABI fixture. This is intentionally not an optimizer:
// it checks native object ownership, checkpoint transport and exact continuation
// of nontrivial hidden state, without requiring the Stan toolchain.
#include "state_codec.hpp"
#include "eta_state.hpp"
#include <random>
namespace {
struct FixtureState {
  size_t iteration = 0, evaluations = 1;
  double x = 0, memory = 0.125;
  int algorithm;
  uint64_t rng = 1;
  double eta = 0.1, scale = 0.0;
  ps::EtaState adaptation;
  size_t adapt_iterations = 1;
  int adapt_mode = 0;
  uint32_t path_id = 1;
  double initial_x = 0;
  size_t best_iteration = 0;
  double best_center = 0, best_elbo = 0, last_elbo = 0;
  bool is_pf() const { return algorithm == 8; }
  // Synthetic adaptation for testing the transport only, not Stan math.
  size_t warmup = 0;
  int metric_kind = 0;
  double stepsize = 0.1, metric = 1.0, int_time = 1;
  int leapfrogs = 10;
  size_t cursor = 0;
  bool can_substep() const { return algorithm == 9; }
  bool is_sampler() const { return algorithm == 0 || algorithm == 9; }
  bool is_vi() const { return algorithm == 5 || algorithm == 6; }
  explicit FixtureState(int a) : algorithm(a) {}
  double random() {
    rng = rng * 6364136223846793005ULL + 1;
    return static_cast<double>(rng >> 11) * 0x1.0p-53;
  }
  std::vector<uint8_t> save() const {
    ps_state::Encoder e;
    e.u64(42); e.u64(algorithm); e.u64(iteration); e.u64(evaluations);
    e.real(x); e.real(memory); e.u64(rng); e.real(eta); e.real(scale);
    e.u64(warmup); e.u64(metric_kind); e.real(stepsize); e.real(metric);
    if (algorithm == 9) { e.real(int_time); e.u64(leapfrogs); }
    if (is_vi()) {
      e.u64(adapt_mode); e.u64(adapt_iterations); e.real(initial_x); adaptation.save(e);
    }
    if (is_pf()) {
      e.u64(path_id); e.u64(best_iteration); e.real(best_center); e.real(best_elbo); e.real(last_elbo);
    }
    if (cursor) { e.u64(0x5053484d43464c54ULL); e.u64(cursor); }
    return std::move(e.bytes);
  }
  void load(const uint8_t* bytes, size_t n) {
    ps_state::Decoder d(bytes, n);
    if (d.u64() != 42 || d.u64() != static_cast<uint64_t>(algorithm))
      throw std::invalid_argument("Fixture checkpoint schema mismatch");
    iteration = d.count(10000000);
    evaluations = d.count(10000000);
    x = d.real(); memory = d.real(); rng = d.u64(); eta = d.real(); scale = d.real();
    if (d.u64() != warmup || d.u64() != static_cast<uint64_t>(metric_kind))
      throw std::invalid_argument("Fixture adaptation settings mismatch");
    stepsize = d.real(); metric = d.real();
    if (algorithm == 9) {
      if (d.real() != int_time) throw std::invalid_argument("Fixture integration time mismatch");
      leapfrogs = static_cast<int>(d.count(2147483647));
    }
    if (is_vi()) {
      if (d.u64() != static_cast<uint64_t>(adapt_mode) || d.u64() != adapt_iterations)
        throw std::invalid_argument("Fixture eta settings mismatch");
      initial_x = d.real(); adaptation.restore(d, adapt_iterations, adapt_mode == 2);
    }
    if (is_pf()) {
      if (d.u64() != path_id) throw std::invalid_argument("Fixture path ID mismatch");
      best_iteration = d.count(iteration); best_center = d.real(); best_elbo = d.real(); last_elbo = d.real();
    }
    if (can_substep() && d.remaining) {
      if (d.u64() != 0x5053484d43464c54ULL) throw std::invalid_argument("Fixture trajectory marker");
      cursor = d.count(leapfrogs);
      if (!cursor) throw std::invalid_argument("Fixture trajectory cursor");
    }
    d.done();
  }
};
}
extern "C" void* ps_state_create(void*, const ps_options* o, const double* initial,
    size_t n, const uint8_t* bytes, size_t length, char* err, size_t cap) noexcept {
  try {
    if (n != 1 || (o->algorithm != 0 && o->algorithm != 2 && o->algorithm != 3 && o->algorithm != 4 && o->algorithm != 5 && o->algorithm != 6 && o->algorithm != 8 && o->algorithm != 9))
      throw std::invalid_argument("Fixture optimizer settings");
    auto state = std::make_unique<FixtureState>(o->algorithm);
    if (state->is_sampler()) {
      state->warmup = o->warmup;
      state->metric_kind = o->metric;
      state->stepsize = o->stepsize;
      if (o->algorithm == 9) {
        state->int_time = o->int_time;
        state->leapfrogs = std::max(1, static_cast<int>(o->int_time/o->stepsize));
      }
      if (o->inverse_metric_json) {
        std::string json(o->inverse_metric_json);
        auto first = json.find_first_of("0123456789-", json.find(':'));
        if (first != std::string::npos) state->metric = std::stod(json.substr(first));
      }
    }
    if (state->is_vi()) {
      state->adapt_mode = o->adapt;
      state->adapt_iterations = o->adapt_iterations;
    }
    if (state->is_pf()) state->path_id = o->chain;
    if (bytes) state->load(bytes, length);
    else {
      state->x = initial[0];
      state->rng = o->seed + ((state->is_sampler() || state->is_pf()) ? static_cast<uint64_t>(o->chain-1)*100003 : 0);
      if (state->is_vi()) {
        state->eta = o->eta;
        state->scale = o->algorithm == 5 ? 0.0 : 1.0;
        state->evaluations = 0;
        state->initial_x = initial[0];
        if (state->adapt_mode == 2) state->adaptation.start(-10);
      }
    }
    return state.release();
  } catch (const std::exception& e) { std::snprintf(err, cap, "%s", e.what()); return nullptr; }
}
extern "C" void ps_state_destroy(void* p) noexcept { delete static_cast<FixtureState*>(p); }
extern "C" int ps_state_step(void* p, size_t n, char*, size_t) noexcept {
  auto& s = *static_cast<FixtureState*>(p);
  if (s.is_sampler()) {
    if (!s.can_substep() || !n) return -1;
    ps_state_trace::context(s.iteration+1);
    const size_t end = s.cursor + (std::min)(n, static_cast<size_t>(s.leapfrogs)-s.cursor);
    while (s.cursor < end) {
      ++s.cursor;
      ps_state_trace::trajectory_step(s.cursor, s.stepsize, s.x*s.x, 0);
    }
    return 0;
  }
  if (s.adaptation.active) {
    try {
      for (size_t i = 0; i < n && s.adaptation.active; ++i) {
        s.x += s.random() * s.adaptation.candidate();
        s.scale += s.random() * 0.01;
        const size_t update = s.adaptation.trials*s.adapt_iterations+s.adaptation.within+1;
        ps_state_trace::context(update, s.adaptation.trials+1, s.adaptation.candidate());
        ps_state_trace::mc_sample(ps_state_trace::advi_gradient_sample, 1, false, -s.x*s.x, std::abs(s.x));
        ps_state_trace::emit(update, ps_state_trace::advi_gradient, s.adaptation.trials+1);
        if (++s.adaptation.within == s.adapt_iterations) {
          double score = s.adaptation.trials == 0 ? ps::EtaState::failed_elbo :
                         s.adaptation.trials == 1 ? -5.0 : -6.0;
          const bool failed = score == ps::EtaState::failed_elbo;
          ps_state_trace::mc_sample(ps_state_trace::advi_density_sample, 1, failed, score);
          ps_state_trace::emit(update, ps_state_trace::advi_elbo, s.adaptation.trials+1,
              failed ? 1 : 0, ps_state_trace::missing, s.adaptation.candidate(),
              failed ? ps_state_trace::missing : score);
          s.adaptation.finish_trial(score);
          s.x = s.initial_x; s.scale = s.algorithm == 5 ? 0.0 : 1.0;
          if (!s.adaptation.active) s.eta = s.adaptation.selected;
        }
      }
      return 0;
    } catch (...) { return -1; }
  }
  for (size_t i = 0; i < n; ++i) {
    ++s.iteration; ++s.evaluations;
    s.memory = 0.25*s.memory + 0.1*s.x;
    s.x -= 0.1*s.x + s.memory;
    if (s.is_vi()) {
      s.x += s.random() * s.eta;
      s.scale += s.random() * 0.01;
      ps_state_trace::context(s.iteration, ps_state_trace::missing, s.eta);
      ps_state_trace::mc_sample(ps_state_trace::advi_gradient_sample, 1, false, -s.x*s.x, std::abs(s.x));
      ps_state_trace::emit(s.iteration, ps_state_trace::advi_gradient);
      ps_state_trace::mc_sample(ps_state_trace::advi_density_sample, 1, false, -s.x*s.x);
      ps_state_trace::emit(s.iteration, ps_state_trace::advi_elbo);
    } else if (s.is_pf()) {
      s.last_elbo = -s.x*s.x + s.random()*0.1;
      const bool selected = !s.best_iteration || s.last_elbo > s.best_elbo;
      if (selected) {
        s.best_iteration = s.iteration; s.best_center = s.x; s.best_elbo = s.last_elbo;
      }
      ps_state_trace::emit(s.iteration, ps_state_trace::optimizer_evaluation, 1, 0, 1, 0.1, -s.x*s.x);
      ps_state_trace::emit(s.iteration, ps_state_trace::pathfinder_density, 1, 0,
          ps_state_trace::missing, ps_state_trace::missing, -s.x*s.x);
      ps_state_trace::emit(s.iteration, ps_state_trace::pathfinder_candidate,
          ps_state_trace::missing, 0, selected ? 1 : 0, ps_state_trace::missing, s.last_elbo);
    } else {
      ps_state_trace::emit(s.iteration, ps_state_trace::optimizer_evaluation, 1, 1, 0, 1.0);
      ps_state_trace::emit(s.iteration, ps_state_trace::optimizer_evaluation, 1, 0, 1, 0.1, -s.x*s.x, std::abs(s.x));
    }
  }
  return 0;
}
extern "C" int ps_state_step_trace(void* p, size_t n, ps_history_fn sink, void* arg,
    char* err, size_t cap) noexcept {
  try {
    ps_state_trace::Scope scope(sink, arg);
    int code = ps_state_step(p, n, err, cap);
    scope.finish();
    return code;
  } catch (const std::exception& e) { std::snprintf(err, cap, "%s", e.what()); return -1; }
}
extern "C" int ps_state_inspect(void* p, ps_state_info* info, double* x, double* g,
    size_t n, char*, size_t) noexcept {
  if (n != 1) return -1;
  const auto& s = *static_cast<FixtureState*>(p);
  *info = {s.iteration, s.can_substep() ? s.cursor : s.evaluations,
           (s.can_substep() || s.adaptation.active) ? 1 : 0, -s.x*s.x/2};
  x[0] = s.x; g[0] = -s.x;
  return 0;
}
extern "C" int ps_state_export(void* p, uint8_t* out, size_t n, size_t* needed,
    char* err, size_t cap) noexcept {
  try {
    auto bytes = static_cast<FixtureState*>(p)->save();
    *needed = bytes.size();
    if (out) {
      if (n != bytes.size()) return -1;
      std::copy(bytes.begin(), bytes.end(), out);
    }
    return 0;
  } catch (const std::exception& e) { std::snprintf(err, cap, "%s", e.what()); return -1; }
}

extern "C" int ps_state_details(void* p, double* out, size_t n, size_t* needed,
    char*, size_t) noexcept {
  auto& s = *static_cast<FixtureState*>(p);
  *needed = s.is_vi() ? 14 : s.is_pf() ? (s.best_iteration ? 9 : 6) : s.algorithm == 9 ? 4 : s.algorithm == 0 ? 3 : 0;
  if (out) {
    if (n != *needed) return -1;
    if (s.is_sampler()) {
      out[0] = 0.9; out[1] = s.stepsize; out[2] = s.metric;
      if (s.algorithm == 9) out[3] = s.leapfrogs;
    }
    else if (s.is_pf()) {
      out[0] = s.best_iteration;
      out[1] = s.best_iteration ? s.best_elbo : std::numeric_limits<double>::quiet_NaN();
      out[2] = s.iteration ? s.last_elbo : std::numeric_limits<double>::quiet_NaN();
      out[3] = 25*s.iteration; out[4] = s.best_iteration ? 1 : 0;
      out[5] = s.best_iteration ? 1 : 0;
      if (s.best_iteration) { out[6] = s.best_center; out[7] = 1; out[8] = 0.5; }
    }
    else if (s.is_vi()) {
      out[0] = s.eta; out[1] = s.scale; out[2] = s.x;
      out[3] = std::abs(s.memory); out[4] = s.scale*s.scale;
      out[5] = s.adaptation.trials; out[6] = s.adaptation.within;
      out[7] = s.adaptation.initial_elbo; out[8] = s.adaptation.selected;
      std::copy(s.adaptation.scores.begin(), s.adaptation.scores.end(), out+9);
    }
  }
  return 0;
}
extern "C" int ps_state_draw(void* p, uint32_t seed, double* out, size_t rows, size_t cols, size_t stride,
    char*, size_t) noexcept {
  auto& session = *static_cast<FixtureState*>(p);
  if (session.is_sampler()) {
    if (cols != (session.algorithm == 9 ? 6 : 8) || seed > 1 ||
        (seed == 0 && session.iteration < session.warmup) ||
        (seed == 1 && (session.iteration >= session.warmup || rows > session.warmup-session.iteration))) return -1;
    for (size_t r = 0; r < rows; ++r) {
      ++session.iteration;
      session.x += (session.random()-0.5)*(session.algorithm == 9 ? session.leapfrogs : 1);
      out[r] = -session.x*session.x/2;
      out[stride+r] = 0.9; out[2*stride+r] = session.stepsize;
      if (session.algorithm == 9) {
        out[3*stride+r] = session.int_time; out[4*stride+r] = session.random();
        out[5*stride+r] = session.x;
      } else {
        out[3*stride+r] = 2; out[4*stride+r] = 3;
        out[5*stride+r] = 0; out[6*stride+r] = session.random();
        out[7*stride+r] = session.x;
      }
      if (ps_state_trace::enabled()) {
        // Synthetic events test transport and accounting, not Stan integrator accuracy.
        ps_state_trace::context(session.iteration);
        const int steps = session.algorithm == 9 ? session.leapfrogs : 3;
        for (int step=static_cast<int>(session.cursor)+1; step<=steps; ++step)
          ps_state_trace::trajectory_step(step, session.stepsize, session.x*session.x, 0);
        if (session.algorithm != 9) {
          ps_state_trace::tree(ps_state_trace::nuts_expansion, 2, steps, true, false);
          ps_state_trace::tree(ps_state_trace::nuts_criterion, 2, steps, false, false);
        }
      }
      session.cursor = 0;
      if (seed == 1) {
        session.memory = 0.9*session.memory + 0.1*session.x;
        session.stepsize *= 0.99 + 0.02*session.random();
        if (session.algorithm == 9) {
          session.leapfrogs = std::max(1, static_cast<int>(session.int_time/session.stepsize));
          // Simulate Stan finalizing epsilon without updating L.
          if (session.iteration == session.warmup) session.stepsize *= 1.5;
        }
        if (session.metric_kind != 1 && session.iteration % 5 == 0)
          session.metric = 1.0 + session.memory*session.memory;
      }
    }
    return 0;
  }
  auto s = session;  // separate snapshot stream
  if (s.is_pf()) {
    if (!s.best_iteration || cols != 4) return -1;
    s.rng = seed + static_cast<uint64_t>(s.path_id-1)*100003;
    for (size_t r=0; r<rows; ++r) {
      double x = s.best_center + s.random();
      out[r] = -0.5*(x-s.best_center)*(x-s.best_center);
      out[stride+r] = -0.5*x*x; out[2*stride+r] = s.path_id; out[3*stride+r] = x;
    }
    return 0;
  }
  if (!s.is_vi() || s.adaptation.active || cols != 4 || rows < 2) return -1;
  s.rng = seed;
  for (size_t r=0; r<rows; ++r) {
    double x = s.x + (r ? s.random() : 0);
    out[r] = 0; out[stride+r] = r ? -x*x : 0;
    out[2*stride+r] = r ? -x*x/2 : 0; out[3*stride+r] = x;
  }
  return 0;
}

extern "C" int ps_state_draw_trace(void* p, uint32_t phase, double* out, size_t rows,
    size_t cols, size_t stride, ps_history_fn sink, void* arg, char* err, size_t cap) noexcept {
  try {
    ps_state_trace::Scope scope(sink, arg);
    int code = ps_state_draw(p, phase, out, rows, cols, stride, err, cap);
    scope.finish();
    return code;
  } catch (const std::exception& e) { std::snprintf(err, cap, "%s", e.what()); return -1; }
}

// Synthetic resampling transport only; the real plugin uses Stan PSIS.
extern "C" int ps_pathfinder_resample(const double* ratios, size_t count, uint32_t seed,
    uint64_t* indices, size_t draws, char* logs, size_t log_cap, char* err, size_t cap) noexcept {
  try {
    if (!count || !draws) throw std::invalid_argument("Empty fixture proposals");
    const auto maximum = *std::max_element(ratios, ratios+count);
    if (!std::isfinite(maximum)) throw std::domain_error("Invalid fixture proposals");
    std::vector<double> weights(count);
    for (size_t i = 0; i < count; ++i) weights[i] = std::exp(ratios[i]-maximum);
    std::mt19937 rng(seed);
    std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
    for (size_t i = 0; i < draws; ++i) indices[i] = dist(rng);
    std::sort(indices, indices+draws);
    if (logs && log_cap) std::snprintf(logs, log_cap, "Fixture resampling transport");
    return 0;
  } catch (const std::exception& e) { std::snprintf(err, cap, "%s", e.what()); return -1; }
}

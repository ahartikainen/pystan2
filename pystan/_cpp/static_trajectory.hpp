// GPL-3.0-only. Suspend fixed-tuning Euclidean static HMC between full leapfrogs.
#pragma once
#include "static_state_access.hpp"
#include "state_codec.hpp"
#include "state_trace.hpp"
#include <algorithm>
#include <optional>

namespace ps {
// This continuation owns the state which Stan 2.40's base_static_hmc::transition
// normally holds on its stack. The actual momentum draw, Hamiltonian and
// integrator remain Stan's; ordinary uninterrupted draws still call transition.
// A Point is the metric-independent phase-space base (Stan's ps_point).
template<class Sampler, class Point> class StaticTrajectory {
  using Access = StaticStateAccess<Sampler>;
  std::optional<Point> initial_;
  size_t cursor_ = 0;
  double initial_energy_ = 0;
  static constexpr uint64_t magic = 0x5053484d43464c54ULL;

  template<class Vector> static void save_vector(ps_state::Encoder& e, const Vector& v) {
    e.u64(v.size());
    for (size_t i = 0; i < static_cast<size_t>(v.size()); ++i) e.ieee(v.data()[i]);
  }
  template<class Vector> static void load_vector(ps_state::Decoder& d, Vector& v, size_t n) {
    if (d.count(n) != n || n > d.remaining / 8)
      throw std::invalid_argument("Wrong static trajectory vector length");
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v.data()[i] = d.ieee();
  }
  static void save_point(ps_state::Encoder& e, const Point& p) {
    save_vector(e, p.q); save_vector(e, p.p); save_vector(e, p.g); e.ieee(p.V);
  }
  static void load_point(ps_state::Decoder& d, Point& p, size_t n) {
    load_vector(d, p.q, n); load_vector(d, p.p, n); load_vector(d, p.g, n); p.V = d.ieee();
  }
 public:
  bool active() const noexcept { return initial_.has_value(); }
  size_t cursor() const noexcept { return cursor_; }

  template<class Sample, class Logger, class Rng>
  void advance(Sampler& s, Sample& current, Logger& logger, Rng& rng, size_t count) {
    if (!count) throw std::invalid_argument("Leapfrog count must be positive");
    const size_t total = s.get_L();
    auto& h = Access::hamiltonian(s);
    auto& z = s.z();
    if (!active()) {
      s.sample_stepsize();
      s.seed(current.cont_params());
      h.sample_p(z, rng);
      h.init(z, logger);
      initial_.emplace(static_cast<const Point&>(z));
      initial_energy_ = h.H(z);
    }
    const size_t end = cursor_ + (std::min)(count, total - cursor_);
    while (cursor_ < end) {
      Access::integrator(s).evolve(z, h, s.get_current_stepsize(), logger);
      ++cursor_;
      if (ps_state_trace::enabled()) {
        double energy = h.H(z);
        if (std::isnan(energy)) energy = std::numeric_limits<double>::infinity();
        ps_state_trace::trajectory_step(cursor_, s.get_current_stepsize(), energy,
                                         initial_energy_, !std::isfinite(energy));
      }
    }
  }

  template<class Sample, class Logger, class Rng>
  Sample finish(Sampler& s, Sample& current, Logger& logger, Rng& rng) {
    if (!active()) throw std::logic_error("No in-flight static HMC trajectory");
    advance(s, current, logger, rng, static_cast<size_t>(s.get_L()));
    auto& h = Access::hamiltonian(s);
    auto& z = s.z();
    double energy = h.H(z);
    if (std::isnan(energy)) energy = std::numeric_limits<double>::infinity();
    double accept = std::exp(initial_energy_ - energy);
    // Keep Stan's conditional RNG consumption (including its NaN handling).
    if (accept < 1 && Access::uniform(s) > accept)
      static_cast<Point&>(z) = *initial_;
    accept = accept > 1 ? 1 : accept;
    Access::energy(s, h.H(z));
    Sample result(z.q, -h.V(z), accept);
    initial_.reset();
    cursor_ = 0;
    return result;
  }

  // Append an extension only for an active trajectory. Completed-transition
  // checkpoint bytes are identical to the existing version-3 static payload.
  void save(ps_state::Encoder& e, const Sampler& s) const {
    if (!active()) return;
    e.u64(magic); e.u64(1); e.u64(cursor_);
    e.ieee(s.get_current_stepsize()); e.ieee(initial_energy_);
    save_point(e, *initial_); save_point(e, s.z());
  }

  template<class Sample>
  void restore(ps_state::Decoder& d, Sampler& s, Sample& current, size_t n) {
    if (d.u64() != magic || d.u64() != 1)
      throw std::invalid_argument("Invalid static trajectory checkpoint version");
    cursor_ = d.count(static_cast<size_t>(s.get_L()));
    const double epsilon = d.ieee();
    const double nominal = s.get_nominal_stepsize(), jitter = s.get_stepsize_jitter();
    if (!cursor_ || !(epsilon >= nominal * (1 - jitter) && epsilon <= nominal * (1 + jitter)))
      throw std::invalid_argument("Invalid static trajectory cursor or step size");
    initial_energy_ = d.ieee();
    initial_.emplace(n);
    load_point(d, *initial_, n);
    const auto& position = current.cont_params();
    // The rejection point must belong to this completed-transition state.
    if (!std::equal(initial_->q.data(), initial_->q.data()+n, position.data()))
      throw std::invalid_argument("Static trajectory initial position mismatch");
    load_point(d, s.z(), n);
    Access::epsilon(s, epsilon);
  }
};
}  // namespace ps

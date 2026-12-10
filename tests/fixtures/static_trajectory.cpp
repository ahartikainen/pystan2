// Exercise the actual continuation and codec with a Euclidean test Hamiltonian.
// This is not a real Stan numerical equivalence test.
#include "static_trajectory.hpp"
#include <cassert>
#include <random>
#include <utility>
#include <iostream>

namespace {
using Vector = std::vector<double>;
using Rng = std::mt19937_64;
struct Logger {};
struct Point {
  Vector q, p, g;
  double V = 0;
  explicit Point(size_t n) : q(n), p(n), g(n) {}
};
struct MetricPoint : Point {
  explicit MetricPoint(size_t n) : Point(n) {}
  double metric = 1.7;
};
struct Sample {
  Vector q;
  double lp, accept;
  Sample(Vector q_, double lp_, double accept_)
      : q(std::move(q_)), lp(lp_), accept(accept_) {}
  const Vector& cont_params() const { return q; }
};
struct Uniform {
  Rng& rng;
  double operator()() { return std::generate_canonical<double, 53>(rng); }
};
struct Hamiltonian {
  void sample_p(MetricPoint& z, Rng& rng) {
    // Uniform momentum here is merely a deterministic exercise of the stream.
    for (auto& p : z.p) p = 2*Uniform{rng}()-1;
  }
  void init(MetricPoint& z, Logger&) {
    z.V = 0;
    for (size_t i = 0; i < z.q.size(); ++i) {
      z.g[i] = z.q[i];
      z.V += z.q[i]*z.q[i]/2;
    }
  }
  double H(MetricPoint& z) const {
    double h = z.V;
    for (double p : z.p) h += z.metric*p*p/2;
    return h;
  }
  double V(MetricPoint& z) const { return z.V; }
};
struct Integrator {
  bool invalid;
  void evolve(MetricPoint& z, Hamiltonian& h, double e, Logger& log) {
    for (size_t i = 0; i < z.q.size(); ++i) {
      z.p[i] -= e/2*z.g[i];
      z.q[i] += e*z.metric*z.p[i];
    }
    h.init(z, log);
    for (size_t i = 0; i < z.q.size(); ++i) z.p[i] -= e/2*z.g[i];
    if (invalid) {
      z.V = std::numeric_limits<double>::infinity();
      z.g[0] = std::numeric_limits<double>::quiet_NaN();
    }
  }
};
class Sampler {
 protected:
  MetricPoint z_{2};
  Hamiltonian hamiltonian_;
  Integrator integrator_;
  Uniform rand_uniform_;
  double nom_epsilon_, epsilon_, jitter_, energy_ = 0;
  int L_;
 public:
  Sampler(Rng& rng, int L, double e, double jitter, bool invalid)
      : integrator_{invalid}, rand_uniform_{rng}, nom_epsilon_(e), epsilon_(e),
        jitter_(jitter), L_(L) {}
  int get_L() const { return L_; }
  double get_current_stepsize() const { return epsilon_; }
  double get_nominal_stepsize() const { return nom_epsilon_; }
  double get_stepsize_jitter() const { return jitter_; }
  double energy() const { return energy_; }
  const MetricPoint& z() const { return z_; }
  MetricPoint& z() { return z_; }
  void seed(const Vector& q) { z_.q = q; }
  void sample_stepsize() {
    epsilon_ = nom_epsilon_;
    if (jitter_) epsilon_ *= 1 + jitter_*(2*rand_uniform_()-1);
  }
  // Independent uninterrupted reference using the same operations as the
  // pinned Stan transition, with the original rejection state on its stack.
  Sample transition(Sample& current, Logger& log, Rng& rng) {
    sample_stepsize(); seed(current.cont_params());
    hamiltonian_.sample_p(z_, rng); hamiltonian_.init(z_, log);
    Point before(z_);
    double H0 = hamiltonian_.H(z_);
    for (int i = 0; i < L_; ++i) integrator_.evolve(z_, hamiltonian_, epsilon_, log);
    double H = hamiltonian_.H(z_);
    if (std::isnan(H)) H = std::numeric_limits<double>::infinity();
    double acceptance = std::exp(H0-H);
    if (acceptance < 1 && rand_uniform_() > acceptance) static_cast<Point&>(z_) = before;
    acceptance = acceptance > 1 ? 1 : acceptance;
    energy_ = hamiltonian_.H(z_);
    return Sample(z_.q, -z_.V, acceptance);
  }
};
using Flight = ps::StaticTrajectory<Sampler, Point>;

void exercise(int total, double e, double jitter, bool invalid, unsigned seed) {
  Logger log;
  Sample current({0.1, -0.3}, -0.05, 0);
  Rng rng(seed);
  Sampler ordinary(rng, total, e, jitter, invalid);
  auto expected = ordinary.transition(current, log, rng);
  auto final_rng = rng;
  for (int split = 1; split <= total; ++split) {
    Rng first_rng(seed);
    Sampler first(first_rng, total, e, jitter, invalid);
    Flight flight;
    flight.advance(first, current, log, first_rng, split);
    assert(flight.active() && flight.cursor() == static_cast<size_t>(split));
    // The completed position is not advanced by integration.
    assert(current.q == Vector({0.1, -0.3}));
    ps_state::Encoder out;
    flight.save(out, first);
    Rng resumed_rng = first_rng;
    Sampler resumed(resumed_rng, total, e, jitter, invalid);
    Flight restored;
    ps_state::Decoder decoder(out.bytes.data(), out.bytes.size());
    restored.restore(decoder, resumed, current, current.q.size());
    decoder.done();
    ps_state::Encoder roundtrip;
    restored.save(roundtrip, resumed);
    assert(roundtrip.bytes == out.bytes);
    assert(resumed.z().metric == first.z().metric);
    // A malformed cursor and malformed vector dimensions are rejected before
    // any further integration. The first six words end at the first q length.
    for (size_t offset : {size_t(0), size_t(8), size_t(16), size_t(40)}) {
      auto damaged = out.bytes;
      damaged[offset] ^= 0xff;
      bool rejected = false;
      try {
        Flight bad;
        ps_state::Decoder d(damaged.data(), damaged.size());
        bad.restore(d, resumed, current, current.q.size());
        d.done();
      } catch (const std::invalid_argument&) { rejected = true; }
      assert(rejected);
    }
    // Recover the untouched checkpoint after deliberately invalid restores.
    Flight again;
    ps_state::Decoder d(out.bytes.data(), out.bytes.size());
    again.restore(d, resumed, current, current.q.size()); d.done();
    again.advance(resumed, current, log, resumed_rng, total+5);
    assert(again.cursor() == static_cast<size_t>(total));
    const auto at_end = resumed_rng;
    again.advance(resumed, current, log, resumed_rng, 1);
    assert(resumed_rng == at_end);
    auto actual = again.finish(resumed, current, log, resumed_rng);
    assert(!again.active() && again.cursor() == 0);
    assert(actual.q == expected.q && actual.lp == expected.lp && actual.accept == expected.accept);
    assert(resumed.energy() == ordinary.energy());
    assert(resumed.get_current_stepsize() == ordinary.get_current_stepsize());
    assert(resumed_rng == final_rng);
    if (invalid) assert(actual.q == current.q && actual.accept == 0);
    ps_state::Encoder complete;
    again.save(complete, resumed);
    assert(complete.bytes.empty());
  }
}
}  // namespace
int main() {
  for (int total : {1, 5, 17})
    for (double jitter : {0.0, 0.3})
      for (unsigned seed = 0; seed < 8; ++seed) {
        exercise(total, 0.25, jitter, false, seed);
        exercise(total, 1.5, jitter, false, seed);
        exercise(total, 0.25, jitter, true, seed);
      }
  std::cout << "Static trajectory continuation and codec passed\n";
}

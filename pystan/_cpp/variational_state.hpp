// GPL-3.0-only. Growable ADVI driver using Stan's native Q, gradients and ELBO.
#pragma once
#include "service_common.hpp"
#include "state_trace.hpp"
#include "state_codec.hpp"
#include "rng_state.hpp"
#include "eta_state.hpp"
#include <stan/variational/advi.hpp>
#include <stan/services/util/create_rng.hpp>
#include <type_traits>
#include <limits>
#include <algorithm>

namespace ps {
namespace variational_state {
using ps_state::Encoder;
using ps_state::Decoder;
using Meanfield = stan::variational::normal_meanfield;
using Fullrank = stan::variational::normal_fullrank;
constexpr uint64_t magic = 0x50595354414e5649ULL;

template<class Q> const auto& scale(const Q& q) {
  if constexpr (std::is_same_v<Q, Meanfield>) return q.omega();
  else return q.L_chol();
}
template<class Q> void save_family(Encoder& e, const Q& q) {
  e.vector(q.mu()); e.vector(scale(q));
}
template<class Q> void restore_family(Decoder& d, Q& q, size_t n) {
  Eigen::VectorXd mu, values;
  d.vector(mu, n);
  q.set_mu(mu);
  if constexpr (std::is_same_v<Q, Meanfield>) {
    d.vector(values, n);
    q.set_omega(values);
  } else {
    d.vector(values, n*n);
    Eigen::MatrixXd matrix = Eigen::Map<const Eigen::MatrixXd>(values.data(), n, n);
    q.set_L_chol(matrix);
  }
}

template<class Q> class Variational final : public AlgorithmState {
  Model& model_;
  size_t n_;
  ps_options config_;
  stan::rng_t rng_;
  Eigen::VectorXd initial_;
  Q q_, grad_, accumulator_;
  stan::variational::advi<Model, Q, stan::rng_t> advi_;
  Logger logger_;
  size_t iteration_ = 0;
  EtaState adaptation_;
  double eta_, elbo_ = 0;
  bool poisoned_ = false;
  bool has_elbo() const { return iteration_ >= static_cast<size_t>(config_.eval_elbo); }
  void require_valid() const {
    if (poisoned_) throw std::runtime_error("ADVI state failed during a step");
  }
  void gradient_event(size_t iteration, double candidate, double eta, bool failed) {
    if (!ps_state_trace::enabled()) return;
    ps_state_trace::emit(iteration, ps_state_trace::advi_gradient, candidate, failed ? 1 : 0,
        ps_state_trace::missing, eta, ps_state_trace::missing,
        failed ? ps_state_trace::missing : grad_.mu().norm(),
        failed ? ps_state_trace::missing : scale(grad_).norm());
  }
  void elbo_event(size_t iteration, double candidate, double eta, double value, bool failed) {
    ps_state_trace::emit(iteration, ps_state_trace::advi_elbo, candidate, failed ? 1 : 0,
        ps_state_trace::missing, eta, failed ? ps_state_trace::missing : value);
  }
  void adapt_step() {
    // Same update and domain-error behavior as Stan 2.40 adapt_eta.
    const size_t update = adaptation_.trials*static_cast<size_t>(config_.adapt_iterations)+adaptation_.within+1;
    const double candidate = static_cast<double>(adaptation_.trials+1);
    const double eta = adaptation_.candidate();
    bool failed = false;
    ps_state_trace::context(update, candidate, eta);
    try { advi_.calc_ELBO_grad(q_, grad_, logger_); }
    catch (const std::domain_error&) { grad_.set_to_zero(); failed = true; }
    gradient_event(update, candidate, eta, failed);
    ++adaptation_.within;
    if (adaptation_.within == 1) accumulator_ += grad_.square();
    else accumulator_ = 0.9 * accumulator_ + 0.1 * grad_.square();
    double scaled = adaptation_.candidate() / std::sqrt(static_cast<double>(adaptation_.within));
    q_ += scaled * grad_ / (1.0 + accumulator_.sqrt());
    if (adaptation_.within == static_cast<size_t>(config_.adapt_iterations)) {
      double score = EtaState::failed_elbo;
      bool failed_elbo = false;
      try { score = advi_.calc_ELBO(q_, logger_); }
      catch (const std::domain_error&) { failed_elbo = true; }
      elbo_event(update, candidate, eta, score, failed_elbo);
      adaptation_.finish_trial(score);
      q_ = Q(initial_); grad_.set_to_zero(); accumulator_.set_to_zero();
      if (!adaptation_.active) eta_ = adaptation_.selected;
    }
    check_values();
  }
  void settings(Encoder& e) const {
    e.u64(magic); e.u64(2); e.u64(n_); e.u64(config_.algorithm);
    e.u64(config_.seed); e.u64(config_.chain); e.u64(config_.adapt);
    e.u64(config_.adapt_iterations); e.u64(config_.grad_samples);
    e.u64(config_.elbo_samples); e.u64(config_.eval_elbo); e.real(config_.eta);
  }
  void check_values() const {
    if (!(eta_ > 0) || !std::isfinite(eta_) || !q_.mu().allFinite() ||
        !scale(q_).allFinite() || !grad_.mu().allFinite() || !scale(grad_).allFinite() ||
        !accumulator_.mu().allFinite() || !scale(accumulator_).allFinite() ||
        (accumulator_.mu().array() < 0).any() || (scale(accumulator_).array() < 0).any() ||
        (has_elbo() && !std::isfinite(elbo_)))
      throw std::runtime_error("Nonfinite or invalid explicit ADVI state");
  }
  void restore(const uint8_t* bytes, size_t length) {
    Encoder expected;
    settings(expected);
    if (length < expected.bytes.size() ||
        !std::equal(expected.bytes.begin(), expected.bytes.end(), bytes))
      throw std::invalid_argument("Native ADVI checkpoint settings differ");
    Decoder d(bytes + expected.bytes.size(), length - expected.bytes.size());
    iteration_ = d.count(static_cast<size_t>(std::numeric_limits<int>::max()));
    eta_ = d.real(); elbo_ = d.real();
    d.vector(initial_, n_);
    restore_family(d, q_, n_); restore_family(d, grad_, n_);
    restore_family(d, accumulator_, n_);
    ps_state::restore_rng(d, rng_);
    adaptation_.restore(d, config_.adapt_iterations, config_.adapt == 2);
    if ((adaptation_.active && iteration_) ||
        (config_.adapt == 2 && !adaptation_.active && eta_ != adaptation_.selected))
      throw std::invalid_argument("Invalid ADVI adaptation phase");
    d.done(); check_values();
  }
 public:
  Variational(Model& model, const ps_options& o, const double* initial, size_t n,
              const uint8_t* bytes, size_t length)
      : model_(model), n_(n), config_(o), rng_(stan::services::util::create_rng(o.seed, o.chain)),
        initial_(Eigen::VectorXd::Zero(n)), q_(n), grad_(n), accumulator_(n),
        advi_(model_, initial_, rng_, o.grad_samples, o.elbo_samples, o.eval_elbo, 1), eta_(o.eta) {
    if (bytes) restore(bytes, length);
    else {
      if (!initial || length) throw std::invalid_argument("Missing initial ADVI position");
      initial_ = Eigen::Map<const Eigen::VectorXd>(initial, n);
      if (!initial_.allFinite()) throw std::invalid_argument("Nonfinite initial ADVI position");
      q_ = Q(initial_);
      if (o.adapt == 1) eta_ = advi_.adapt_eta(q_, o.adapt_iterations, logger_);
      if (o.adapt == 2) adaptation_.start(advi_.calc_ELBO(q_, logger_));
      check_values();
    }
  }
  void step(size_t count) override {
    require_valid();
    if (adaptation_.active) {
      try {
        for (size_t i = 0; i < count && adaptation_.active; ++i) adapt_step();
      } catch (...) { poisoned_ = true; throw; }
      return;  // never spend the unused budget on stochastic ascent
    }
    if (count > static_cast<size_t>(std::numeric_limits<int>::max()) - iteration_)
      throw std::overflow_error("ADVI iteration overflow");
    try {
      for (size_t i = 0; i < count; ++i) {
        ++iteration_;
        ps_state_trace::context(iteration_, ps_state_trace::missing, eta_);
        advi_.calc_ELBO_grad(q_, grad_, logger_);
        gradient_event(iteration_, ps_state_trace::missing, eta_, false);
        // This is Stan's stochastic-ascent update. The caller, not a fixed
        // iteration-dependent convergence window, controls when to stop.
        if (iteration_ == 1) accumulator_ += grad_.square();
        else accumulator_ = 0.9 * accumulator_ + 0.1 * grad_.square();
        double eta_scaled = eta_ / std::sqrt(static_cast<double>(iteration_));
        q_ += eta_scaled * grad_ / (1.0 + accumulator_.sqrt());
        if (iteration_ % config_.eval_elbo == 0) {
          elbo_ = advi_.calc_ELBO(q_, logger_);
          elbo_event(iteration_, ps_state_trace::missing, eta_, elbo_, false);
        }
        check_values();
      }
    } catch (...) { poisoned_ = true; throw; }
  }
  void inspect(ps_state_info& info, double* x, double* g, size_t n) const override {
    require_valid();
    if (!x || !g || n != n_) throw std::invalid_argument("Wrong ADVI inspection shape");
    info = {iteration_, iteration_ / config_.eval_elbo, adaptation_.active ? 1 : 0,
            has_elbo() ? elbo_ : std::numeric_limits<double>::quiet_NaN()};
    std::copy_n(q_.mu().data(), n_, x); std::copy_n(grad_.mu().data(), n_, g);
  }
  std::vector<double> details() const override {
    require_valid();
    std::vector<double> result{eta_};
    auto add = [&](const auto& value) {
      result.insert(result.end(), value.data(), value.data()+value.size());
    };
    add(scale(q_)); add(scale(grad_)); add(accumulator_.mu()); add(scale(accumulator_));
    // Append phase metadata without changing the existing family layout.
    result.insert(result.end(), {static_cast<double>(adaptation_.trials),
        static_cast<double>(adaptation_.within), adaptation_.initial_elbo,
        adaptation_.selected});
    result.insert(result.end(), adaptation_.scores.begin(), adaptation_.scores.end());
    return result;
  }
  std::vector<uint8_t> checkpoint() const override {
    require_valid(); check_values();
    Encoder e;
    settings(e);
    e.u64(iteration_); e.real(eta_); e.real(elbo_); e.vector(initial_);
    save_family(e, q_); save_family(e, grad_); save_family(e, accumulator_);
    ps_state::save_rng(e, rng_);
    adaptation_.save(e);
    return std::move(e.bytes);
  }
  void draw(uint32_t seed, double* out, size_t rows, size_t cols, size_t stride) override {
    require_valid();
    if (adaptation_.active) throw std::runtime_error("Finish ADVI eta adaptation before drawing");
    std::vector<std::string> names;
    model_.constrained_param_names(names, true, true);
    if (cols != names.size() + 3 || rows < 2) throw std::invalid_argument("Wrong ADVI output shape");
    // Separate stream for result snapshots. Neither sampling nor GQs can
    // advance the stochastic optimization RNG.
    auto rng = stan::services::util::create_rng(seed, config_.chain);
    Eigen::VectorXd point = q_.mu();
    std::vector<int> ints;
    for (size_t row = 0; row < rows; ++row) {
      double log_g = 0, log_p = 0;
      if (row) q_.sample_log_g(rng, point, log_g);
      std::vector<double> input(point.data(), point.data()+point.size()), values;
      model_.write_array(rng, input, ints, values, true, true, nullptr);
      if (row) log_p = model_.template log_prob<false, true>(point, nullptr);
      if (values.size() + 3 != cols) throw std::runtime_error("ADVI output layout changed");
      out[row] = 0; out[stride+row] = log_p; out[2*stride+row] = log_g;
      for (size_t col = 0; col < values.size(); ++col) out[(col+3)*stride+row] = values[col];
    }
  }
};
}  // namespace variational_state
}  // namespace ps

// GPL-3.0-only. Explicit fixed-tuning NUTS at complete transition boundaries.
#pragma once
#include "service_common.hpp"
#include "state_codec.hpp"
#include "rng_state.hpp"
#include <stan/services/util/create_rng.hpp>
#include <stan/services/util/mcmc_writer.hpp>
#include <stan/model/gradient.hpp>
#include <stan/mcmc/sample.hpp>
#include <algorithm>
#include <type_traits>

namespace ps {
inline void validate_sampler_state(const ps_options& o, size_t n) {
  if (!n || n > ps_state::max_bytes / 64 || o.chain == 0 || o.algorithm != 0 ||
      o.metric < 0 || o.metric > 2 || !std::isfinite(o.stepsize) || o.stepsize <= 0 ||
      !std::isfinite(o.jitter) || o.jitter < 0 || o.jitter >= 1 ||
      o.max_depth < 1 || o.max_depth > 30 ||
      (o.metric == 2 && n > ps_state::max_bytes / 32 / n))
    throw std::invalid_argument("Invalid explicit NUTS settings or dimension");
}
class StateDrawWriter final : public Writer {
  double* out_;
  size_t rows_, cols_, index_ = 0;
 public:
  StateDrawWriter(double* out, size_t rows, size_t cols) : out_(out), rows_(rows), cols_(cols) {}
  using Writer::operator();
  bool is_valid() const noexcept override { return true; }
  void operator()(const std::vector<std::string>& names) override {
    if (names.size() != cols_) throw std::invalid_argument("Wrong explicit NUTS output shape");
  }
  void operator()(const std::vector<double>& values) override {
    if (values.size() != cols_ || index_ >= rows_) throw std::runtime_error("Wrong NUTS row shape");
    for (size_t j = 0; j < cols_; ++j) out_[j*rows_+index_] = values[j];
    ++index_;
  }
  void done() const {
    if (index_ != rows_) throw std::runtime_error("Incomplete NUTS draw block");
  }
};
template<class Sampler, int MetricKind> class SamplerState final : public AlgorithmState {
  using Metric = std::conditional_t<MetricKind == 2, Eigen::MatrixXd, Eigen::VectorXd>;
  Model& model_;
  size_t n_;
  uint32_t seed_, chain_;
  double stepsize_, jitter_;
  int depth_;
  Metric metric_;
  stan::rng_t rng_;
  Sampler sampler_;
  stan::mcmc::sample current_;
  Logger logger_;
  size_t iteration_ = 0;
  bool poisoned_ = false;
  void require_valid() const {
    if (poisoned_) throw std::runtime_error("NUTS state failed during a transition");
  }
  void settings(ps_state::Encoder& e) const {
    e.u64(0x50595354414e4d43ULL); e.u64(1); e.u64(n_); e.u64(MetricKind);
    e.u64(seed_); e.u64(chain_); e.real(stepsize_); e.real(jitter_); e.u64(depth_);
    e.vector(metric_);
  }
  void restore(const uint8_t* bytes, size_t length) {
    ps_state::Encoder expected;
    settings(expected);
    if (length < expected.bytes.size() ||
        !std::equal(expected.bytes.begin(), expected.bytes.end(), bytes))
      throw std::invalid_argument("Native NUTS checkpoint settings differ");
    ps_state::Decoder d(bytes+expected.bytes.size(), length-expected.bytes.size());
    iteration_ = d.count((std::numeric_limits<size_t>::max)());
    double lp = d.real(), accept = d.real();
    Eigen::VectorXd point;
    d.vector(point, n_);
    if (accept < 0 || accept > 1) throw std::invalid_argument("Invalid NUTS acceptance statistic");
    current_ = stan::mcmc::sample(point, lp, accept);
    ps_state::restore_rng(d, rng_);
    d.done();
  }
 public:
  SamplerState(Model& model, const ps_options& o, Metric metric, const double* initial,
               size_t n, const uint8_t* bytes, size_t length)
      : model_(model), n_(n), seed_(o.seed), chain_(o.chain), stepsize_(o.stepsize),
        jitter_(o.jitter), depth_(o.max_depth), metric_(std::move(metric)),
        rng_(stan::services::util::create_rng(seed_, chain_)), sampler_(model_, rng_),
        current_(Eigen::VectorXd(Eigen::VectorXd::Zero(n)), 0, 0) {
    if constexpr (MetricKind != 1) sampler_.set_metric(metric_);
    sampler_.set_nominal_stepsize(stepsize_);
    sampler_.set_stepsize_jitter(jitter_);
    sampler_.set_max_depth(depth_);
    if (bytes) restore(bytes, length);
    else {
      if (!initial || length) throw std::invalid_argument("Missing initial NUTS position");
      Eigen::VectorXd point = Eigen::Map<const Eigen::VectorXd>(initial,n_), gradient(n_);
      if (!point.allFinite()) throw std::invalid_argument("Nonfinite initial NUTS position");
      double lp;
      stan::model::gradient(model_, point, lp, gradient, logger_);
      if (!std::isfinite(lp) || !gradient.allFinite()) throw std::invalid_argument("Invalid initial NUTS density");
      current_ = stan::mcmc::sample(point, lp, 0);
    }
  }
  void step(size_t) override { throw std::runtime_error("NUTS advance returns a draw block"); }
  void inspect(ps_state_info& info, double* x, double* g, size_t n) const override {
    require_valid();
    if (n != n_ || !x || !g) throw std::invalid_argument("Wrong NUTS inspection shape");
    info = {iteration_, 0, 0, current_.log_prob()};
    std::copy_n(current_.cont_params().data(), n_, x);
    std::fill_n(g, n_, std::numeric_limits<double>::quiet_NaN());
  }
  std::vector<double> details() const override { require_valid(); return {current_.accept_stat()}; }
  std::vector<uint8_t> checkpoint() const override {
    require_valid();
    ps_state::Encoder e;
    settings(e);
    e.u64(iteration_); e.real(current_.log_prob()); e.real(current_.accept_stat());
    e.vector(current_.cont_params()); ps_state::save_rng(e, rng_);
    return std::move(e.bytes);
  }
  void draw(uint32_t, double* out, size_t rows, size_t cols) override {
    require_valid();
    if (rows > (std::numeric_limits<size_t>::max)()-iteration_ || !out || !rows)
      throw std::invalid_argument("Invalid NUTS draw count");
    StateDrawWriter writer(out, rows, cols);
    Writer diagnostics;
    stan::services::util::mcmc_writer mcmc(writer, diagnostics, logger_);
    mcmc.write_sample_names(current_, sampler_, model_);
    try {
      for (size_t i = 0; i < rows; ++i) {
        current_ = sampler_.transition(current_, logger_);
        // Include generated quantities in the same RNG stream as Stan's service.
        mcmc.write_sample_params(rng_, current_, sampler_, model_);
        ++iteration_;
      }
      writer.done();
    } catch (...) { poisoned_ = true; throw; }
  }
};
}  // namespace ps

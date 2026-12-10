// GPL-3.0-only. Explicit NUTS/static HMC at complete transition boundaries.
#pragma once
#include "service_common.hpp"
#include "state_codec.hpp"
#include "state_trace.hpp"
#include "static_trajectory.hpp"
#include "nuts_trajectory.hpp"
#include "adaptation_state.hpp"
#include "rng_state.hpp"
#include "stepsize_search.hpp"
#include <stan/services/util/create_rng.hpp>
#include <stan/services/util/mcmc_writer.hpp>
#include <stan/services/util/inv_metric.hpp>
#include <stan/model/gradient.hpp>
#include <stan/mcmc/sample.hpp>
#include <algorithm>
#include <type_traits>

namespace ps {
inline void validate_sampler_state(const ps_options& o, size_t n) {
  if (!n || n > ps_state::max_bytes / 64 || o.chain == 0 || (o.algorithm != 0 && o.algorithm != 9) ||
      (o.algorithm == 9 && (!std::isfinite(o.int_time) || o.int_time <= 0 ||
        o.int_time / o.stepsize >= (std::numeric_limits<int>::max)())) ||
      o.metric < 0 || o.metric > 2 || !std::isfinite(o.stepsize) || o.stepsize <= 0 ||
      !std::isfinite(o.jitter) || o.jitter < 0 || o.jitter >= 1 ||
      o.max_depth < 1 || o.max_depth > 30 || o.warmup < 0 || o.warmup > (1 << 29) ||
      o.adapt != (o.warmup > 0) ||
      (o.adapt_iterations != 0 && (o.adapt_iterations != 1 || !o.adapt)) ||
      (o.adapt && (o.stepsize > 1e7 || !std::isfinite(o.delta) || o.delta <= 0 || o.delta >= 1 ||
        !std::isfinite(o.gamma) || o.gamma <= 0 || !std::isfinite(o.kappa) ||
        o.kappa <= 0 || o.kappa > 1 || !std::isfinite(o.t0) || o.t0 <= 0 ||
        o.init_buffer > (1u << 29) || o.term_buffer > (1u << 29) ||
        o.window == 0 || o.window > (1u << 29))) ||
      (o.metric == 2 && n > ps_state::max_bytes / 32 / n))
    throw std::invalid_argument("Invalid explicit sampler settings or dimension");
}
class StateDrawWriter final : public Writer {
  double* out_;
  size_t rows_, cols_, stride_, index_ = 0;
 public:
  StateDrawWriter(double* out, size_t rows, size_t cols, size_t stride)
      : out_(out), rows_(rows), cols_(cols), stride_(stride) {}
  using Writer::operator();
  bool is_valid() const noexcept override { return true; }
  void operator()(const std::vector<std::string>& names) override {
    if (names.size() != cols_) throw std::invalid_argument("Wrong explicit sampler output shape");
  }
  void operator()(const std::vector<double>& values) override {
    if (values.size() != cols_ || index_ >= rows_) throw std::runtime_error("Wrong sampler row shape");
    for (size_t j = 0; j < cols_; ++j) out_[j*stride_+index_] = values[j];
    ++index_;
  }
  void done() const {
    if (index_ != rows_) throw std::runtime_error("Incomplete sampler draw block");
  }
};
template<class Sampler, int MetricKind, bool Adaptive, bool Static = false> class SamplerState final : public AlgorithmState {
  using Metric = std::conditional_t<MetricKind == 2, Eigen::MatrixXd, Eigen::VectorXd>;
  Model& model_;
  size_t n_;
  uint32_t seed_, chain_;
  double stepsize_, jitter_, int_time_;
  int depth_;
  size_t warmup_;
  double delta_, gamma_, kappa_, t0_;
  uint32_t init_buffer_, term_buffer_, window_;
  Metric initial_metric_;
  stan::rng_t rng_;
  mutable Sampler sampler_;
  stan::mcmc::sample current_;
  Logger logger_;
  size_t iteration_ = 0;
  bool poisoned_ = false;
  bool deferred_search_;
  StepSizeSearch<Sampler,stan::mcmc::ps_point> search_;
  std::optional<stan::mcmc::sample> pending_;
  size_t pending_cursor_=0;
  std::vector<double> pending_diagnostics_;
  static constexpr uint64_t search_marker=(std::numeric_limits<uint64_t>::max)();
  using Access=StaticStateAccess<Sampler>;
  std::conditional_t<Static, StaticTrajectory<Sampler, stan::mcmc::ps_point>,
      NutsTrajectory<Sampler, stan::mcmc::ps_point>> flight_;
  void require_valid() const {
    if (poisoned_) throw std::runtime_error("Sampler state failed during a transition");
  }
  void settings(ps_state::Encoder& e) const {
    e.u64(0x50595354414e4d43ULL); e.u64(Static ? 3 : 2); e.u64(n_); e.u64(MetricKind);
    e.u64(seed_); e.u64(chain_); e.real(stepsize_); e.real(jitter_); e.u64(depth_);
    e.vector(initial_metric_);
    e.u64(warmup_); e.real(delta_); e.real(gamma_); e.real(kappa_); e.real(t0_);
    e.u64(init_buffer_); e.u64(term_buffer_); e.u64(window_);
    if constexpr (Static) e.real(int_time_);
  }
  void save_adaptation(ps_state::Encoder& e) const {
    const double epsilon = sampler_.get_nominal_stepsize();
    if (!(epsilon > 0) || !std::isfinite(epsilon)) throw std::runtime_error("Nonfinite or nonpositive step size");
    e.real(epsilon);
    if constexpr (Static) {
      if (sampler_.get_L() < 1) throw std::runtime_error("Invalid static HMC leapfrog count");
      e.u64(sampler_.get_L());
    }
    e.vector(sampler_.z().inv_e_metric_);
    if constexpr (Adaptive) {
      ps_state::DualAveragingAccess::save(e, sampler_.get_stepsize_adaptation());
      if constexpr (MetricKind == 0) {
        ps_state::MetricAdaptationAccess<stan::mcmc::var_adaptation>::save(e, sampler_.get_var_adaptation());
      } else if constexpr (MetricKind == 2) {
        ps_state::MetricAdaptationAccess<stan::mcmc::covar_adaptation>::save(e, sampler_.get_covar_adaptation());
      }
    }
  }
  void restore_adaptation(ps_state::Decoder& d, bool pending=false) {
    const double epsilon = d.real();
    if (epsilon <= 0) throw std::invalid_argument("Invalid checkpoint nominal step size");
    int steps = 0;
    if constexpr (Static) {
      steps = static_cast<int>(d.count((std::numeric_limits<int>::max)()));
      if (steps < 1 || (!warmup_ && steps != sampler_.get_L()))
        throw std::invalid_argument("Invalid static HMC leapfrog count");
    }
    auto& metric = sampler_.z().inv_e_metric_;
    const size_t count = static_cast<size_t>(metric.size());
    if (d.count(count) != count || count > d.remaining / 8)
      throw std::invalid_argument("Wrong checkpoint inverse metric shape");
    for (size_t i = 0; i < count; ++i) metric.data()[i] = d.real();
    if constexpr (MetricKind == 0) {
      stan::services::util::validate_diag_inv_metric(metric, logger_);
    } else if constexpr (MetricKind == 2) {
      stan::services::util::validate_dense_inv_metric(metric, logger_);
    } else if (!(metric.array() == 1).all()) {
      throw std::invalid_argument("Invalid unit metric in checkpoint");
    }
    if (!warmup_ && (epsilon != stepsize_ || !(metric.array() == initial_metric_.array()).all()))
      throw std::invalid_argument("Fixed sampler tuning differs from settings");
    if constexpr (Static) StaticStateAccess<Sampler>::restore(sampler_, epsilon, steps);
    else sampler_.set_nominal_stepsize(epsilon);
    if constexpr (Adaptive) {
      const size_t completed = (std::min)(iteration_+static_cast<size_t>(pending), warmup_);
      ps_state::DualAveragingAccess::restore(d, sampler_.get_stepsize_adaptation(), completed);
      if constexpr (MetricKind == 0) {
        ps_state::MetricAdaptationAccess<stan::mcmc::var_adaptation>::restore(d, sampler_.get_var_adaptation(), completed);
      } else if constexpr (MetricKind == 2) {
        ps_state::MetricAdaptationAccess<stan::mcmc::covar_adaptation>::restore(d, sampler_.get_covar_adaptation(), completed);
      }
      // Do not call disengage_adaptation on restore: that would recompute the
      // nominal epsilon from x_bar. The new sampler is disengaged by default.
      if (iteration_ < warmup_) sampler_.engage_adaptation();
    }
  }
  void restore(const uint8_t* bytes, size_t length) {
    ps_state::Encoder expected;
    settings(expected);
    if (length < expected.bytes.size() ||
        !std::equal(expected.bytes.begin(), expected.bytes.end(), bytes))
      throw std::invalid_argument("Native sampler checkpoint settings differ");
    ps_state::Decoder d(bytes+expected.bytes.size(), length-expected.bytes.size());
    const auto first=d.u64();
    const bool special=deferred_search_ && first==search_marker;
    bool pending=false;
    if (special) {
      if(d.u64()!=1) throw std::invalid_argument("Invalid step-size search checkpoint version");
      pending=d.count(1);
      iteration_=d.count(warmup_);
      if(iteration_>=warmup_ || (!pending && iteration_!=0))
        throw std::invalid_argument("Invalid step-size search warmup cursor");
    } else {
      if(first>(std::numeric_limits<size_t>::max)()) throw std::invalid_argument("Invalid sampler iteration");
      iteration_=static_cast<size_t>(first);
    }
    double lp = d.real(), accept = d.real();
    Eigen::VectorXd point;
    d.vector(point, n_);
    if (accept < 0 || accept > 1) throw std::invalid_argument("Invalid sampler acceptance statistic");
    current_ = stan::mcmc::sample(point, lp, accept);
    restore_adaptation(d,pending);
    ps_state::restore_rng(d, rng_);
    if(special) {
      if(pending) {
        double lp=d.real(), accept=d.real();
        if(accept<0 || accept>1) throw std::invalid_argument("Invalid pending sample acceptance");
        Eigen::VectorXd point;
        d.vector(point,n_); pending_.emplace(point,lp,accept);
        pending_cursor_=d.count(Static?static_cast<size_t>((std::numeric_limits<int>::max)()):
                                (size_t(1)<<depth_)-1);
        if(!pending_cursor_) throw std::invalid_argument("Invalid pending trajectory cursor");
        const size_t width=Static?3:5;
        pending_diagnostics_.resize(width);
        for(auto& value:pending_diagnostics_) value=d.ieee();
        const auto& values=pending_diagnostics_;
        if(!std::isfinite(values[0]) || values[0]<=0)
          throw std::invalid_argument("Invalid pending trajectory step size");
        if constexpr(Static) {
          if(values[1]!=int_time_) throw std::invalid_argument("Invalid pending integration time");
        } else {
          if(!(values[1]>=0 && values[1]<=depth_ && std::floor(values[1])==values[1]) ||
             values[2]!=pending_cursor_ || (values[3]!=0 && values[3]!=1))
            throw std::invalid_argument("Invalid pending NUTS diagnostics");
        }
        Access::template restore_diagnostics<Static>(sampler_,values);
      }
      search_.restore(d,sampler_,pending?pending_->cont_params():current_.cont_params(),n_);
      if(!pending && !search_.active()) throw std::invalid_argument("Missing initial step-size search");
    } else if (d.remaining) flight_.restore(d, sampler_, current_, n_);
    d.done();
  }
  bool trajectory_ready() {
    if constexpr(Static) return flight_.active() && flight_.cursor()==static_cast<size_t>(sampler_.get_L());
    else return flight_.ready();
  }
  void continue_search(size_t count) {
    if constexpr(Adaptive) {
      if(!search_.active()) return;
      search_.advance(sampler_,logger_,rng_,count);
      if(!search_.active()) {
        if(pending_) Access::template finish_metric_update<Static>(sampler_);
        if(!(sampler_.get_nominal_stepsize()>0) || !std::isfinite(sampler_.get_nominal_stepsize()))
          throw std::runtime_error("Invalid initialized step size");
      }
    }
  }
 public:
  SamplerState(Model& model, const ps_options& o, Metric metric, const double* initial,
               size_t n, const uint8_t* bytes, size_t length)
      : model_(model), n_(n), seed_(o.seed), chain_(o.chain), stepsize_(o.stepsize),
        jitter_(o.jitter), int_time_(o.int_time), depth_(o.max_depth), warmup_(o.warmup),
        delta_(o.delta), gamma_(o.gamma), kappa_(o.kappa), t0_(o.t0),
        init_buffer_(o.init_buffer), term_buffer_(o.term_buffer), window_(o.window),
        initial_metric_(std::move(metric)),
        rng_(stan::services::util::create_rng(seed_, chain_)), sampler_(model_, rng_),
        current_(Eigen::VectorXd(Eigen::VectorXd::Zero(n)), 0, 0), deferred_search_(o.adapt_iterations==1) {
    if constexpr (MetricKind != 1) sampler_.set_metric(initial_metric_);
    if constexpr (Static) sampler_.set_nominal_stepsize_and_T(stepsize_, int_time_);
    else {
      sampler_.set_nominal_stepsize(stepsize_);
      sampler_.set_max_depth(depth_);
    }
    sampler_.set_stepsize_jitter(jitter_);
    if constexpr (Adaptive) {
      auto& adaptation = sampler_.get_stepsize_adaptation();
      adaptation.set_mu(std::log(10 * stepsize_));
      adaptation.set_delta(delta_);
      adaptation.set_gamma(gamma_);
      adaptation.set_kappa(kappa_);
      adaptation.set_t0(t0_);
      if constexpr (MetricKind != 1)
        sampler_.set_window_params(static_cast<unsigned int>(warmup_), init_buffer_, term_buffer_, window_, logger_);
    }
    if (bytes) restore(bytes, length);
    else {
      if (!initial || length) throw std::invalid_argument("Missing initial sampler position");
      Eigen::VectorXd point = Eigen::Map<const Eigen::VectorXd>(initial,n_), gradient(n_);
      if (!point.allFinite()) throw std::invalid_argument("Nonfinite initial sampler position");
      double lp;
      stan::model::gradient(model_, point, lp, gradient, logger_);
      if (!std::isfinite(lp) || !gradient.allFinite()) throw std::invalid_argument("Invalid initial sampler density");
      current_ = stan::mcmc::sample(point, lp, 0);
      if constexpr (Adaptive) {
        sampler_.engage_adaptation();
        sampler_.seed(point);
        if(deferred_search_) {
          // Initial momentum and gradient are uninitialized in upstream's
          // point and never used before the next sample_p/init. Initialize them
          // for a deterministic, safe initial checkpoint instead.
          sampler_.z().p.setZero(); sampler_.z().g.setZero();
          search_.start(sampler_);
        } else sampler_.init_stepsize(logger_);
        if (!(sampler_.get_nominal_stepsize() > 0) || !std::isfinite(sampler_.get_nominal_stepsize()))
          throw std::runtime_error("Invalid initialized step size");
      }
    }
  }
  void step(size_t count) override {
    require_valid();
    if (!count || iteration_ == (std::numeric_limits<size_t>::max)())
      throw std::invalid_argument("Invalid leapfrog step request");
    try {
      ps_state_trace::context(iteration_+1);
      if(pending_) throw std::logic_error("Complete the pending warmup transition first");
      continue_search((std::numeric_limits<size_t>::max)());
      flight_.advance(sampler_,current_,logger_,rng_,count);
    } catch (...) { poisoned_=true; throw; }
  }
  void evaluate(size_t count) override {
    require_valid();
    if constexpr(!Adaptive) throw std::invalid_argument("Step-size continuation requires adaptive warmup");
    else {
      if(!deferred_search_ || !count || iteration_>=warmup_ ||
          (!search_.active() && !pending_ && !trajectory_ready()))
        throw std::invalid_argument("No step-size search or ready warmup trajectory");
      try {
        ps_state_trace::context(iteration_+1);
        if(!search_.active() && !pending_) {
          pending_cursor_=flight_.cursor();
          pending_=flight_.finish(sampler_,current_,logger_,rng_);
          pending_diagnostics_.clear(); sampler_.get_sampler_params(pending_diagnostics_);
          if(Access::template begin_adaptation<MetricKind,Static>(sampler_,*pending_)) {
            search_.start(sampler_);
            if(!search_.active()) Access::template finish_metric_update<Static>(sampler_);
          }
        }
        continue_search(count);
      } catch(...) { poisoned_=true; throw; }
    }
  }
  ps_cursor_info cursor() const override {
    require_valid();
    const auto count = pending_ ? pending_cursor_ : flight_.cursor();
    uint64_t limit = 0;
    bool ready;
    if constexpr (Static) {
      limit = static_cast<uint64_t>(sampler_.get_L());
      ready = flight_.active() && count == limit;
    } else ready = flight_.ready();
    if (pending_) ready = !search_.active();
    uint32_t flags = PS_CURSOR_SAMPLER;
    if (count) flags |= PS_CURSOR_IN_FLIGHT;
    if (ready) flags |= PS_CURSOR_READY;
    if (deferred_search_) flags |= PS_CURSOR_DEFERRED;
    if (iteration_ < warmup_) flags |= PS_CURSOR_ADAPTING;
    if (search_.active()) flags |= PS_CURSOR_SEARCH;
    if (pending_) flags |= PS_CURSOR_PENDING;
    return {iteration_, count, limit, search_.probes(), flags, 0};
  }
  void inspect(ps_state_info& info, double* x, double* g, size_t n) const override {
    require_valid();
    if (n != n_ || !x || !g) throw std::invalid_argument("Wrong sampler inspection shape");
    // Sampler-specific interpretation of the existing ABI-22 inspect fields.
    // Old models report code 0; code 1 advertises static trajectory continuation.
    int code=1;
    if constexpr (!Static) code=(flight_.ready()||pending_)?3:2;
    info = {iteration_, pending_?pending_cursor_:flight_.cursor(), code, current_.log_prob()};
    std::copy_n(current_.cont_params().data(), n_, x);
    std::fill_n(g, n_, std::numeric_limits<double>::quiet_NaN());
  }
  std::vector<double> details() const override {
    require_valid();
    std::vector<double> values{current_.accept_stat(), sampler_.get_nominal_stepsize()};
    const auto& metric = sampler_.z().inv_e_metric_;
    values.insert(values.end(), metric.data(), metric.data()+metric.size());
    if constexpr (Static) values.push_back(sampler_.get_L());
    if(deferred_search_) {
      values.push_back(search_.active());
      values.push_back(static_cast<double>(search_.probes()));
      values.push_back(pending_.has_value());
    }
    return values;
  }
  std::vector<uint8_t> checkpoint() const override {
    require_valid();
    if (!(current_.accept_stat() >= 0 && current_.accept_stat() <= 1))
      throw std::runtime_error("Invalid sampler acceptance statistic");
    ps_state::Encoder e;
    settings(e);
    const bool special=search_.active() || pending_.has_value();
    if(special) { e.u64(search_marker); e.u64(1); e.u64(pending_.has_value()); }
    e.u64(iteration_); e.real(current_.log_prob()); e.real(current_.accept_stat());
    e.vector(current_.cont_params()); save_adaptation(e); ps_state::save_rng(e, rng_);
    if(special) {
      if(pending_) {
        e.real(pending_->log_prob()); e.real(pending_->accept_stat()); e.vector(pending_->cont_params());
        e.u64(pending_cursor_);
        for(auto value:pending_diagnostics_) e.ieee(value);
      }
      search_.save(e);
    } else flight_.save(e, sampler_);
    return std::move(e.bytes);
  }
  void draw(uint32_t phase, double* out, size_t rows, size_t cols, size_t stride) override {
    require_valid();
    if (rows > (std::numeric_limits<size_t>::max)()-iteration_ || !out || !rows)
      throw std::invalid_argument("Invalid sampler draw count");
    if (phase > 1 || (phase == 1 && (iteration_ >= warmup_ || rows > warmup_-iteration_)) ||
        (phase == 0 && iteration_ < warmup_))
      throw std::invalid_argument("Explicit sampler draw block crosses the warmup boundary");
    StateDrawWriter writer(out, rows, cols, stride);
    Writer diagnostics;
    stan::services::util::mcmc_writer mcmc(writer, diagnostics, logger_);
    mcmc.write_sample_names(current_, sampler_, model_);
    try {
      for (size_t i = 0; i < rows; ++i) {
        ps_state_trace::context(iteration_+1);
        continue_search((std::numeric_limits<size_t>::max)());
        if(pending_) {
          current_=*pending_;
          Access::template restore_diagnostics<Static>(sampler_,pending_diagnostics_);
          pending_.reset(); pending_cursor_=0; pending_diagnostics_.clear();
        } else if (flight_.active()) {
          current_ = flight_.finish(sampler_, current_, logger_, rng_);
          if constexpr (Adaptive)
            StaticStateAccess<Sampler>::template adapt_after_transition<MetricKind, Static>(sampler_, current_, logger_);
        } else current_ = sampler_.transition(current_, logger_);
        // Include generated quantities in the same RNG stream as Stan's service.
        mcmc.write_sample_params(rng_, current_, sampler_, model_);
        ++iteration_;
        if constexpr (Adaptive) {
          if (phase == 1 && iteration_ == warmup_) sampler_.disengage_adaptation();
        }
      }
      writer.done();
    } catch (...) { poisoned_ = true; throw; }
  }
};
}  // namespace ps

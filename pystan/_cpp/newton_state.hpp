// GPL-3.0-only. Newton with optional continuation between backtracking evaluations.
#pragma once
#include "service_common.hpp"
#include "state_codec.hpp"
#include "trace_hooks.hpp"
#include "state_trace.hpp"
#include <stan/optimization/newton.hpp>
#include <stan/optimization/bfgs.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace ps {
template<bool Jacobian> class NewtonState final : public AlgorithmState {
  Model& model_;
  size_t n_, iteration_ = 0, evaluations_ = 0;
  double tolerance_, lp_ = 0, recorded_lp_ = 0;
  int code_ = stan::optimization::TERM_SUCCESS;
  bool poisoned_ = false, recorded_ = false;
  std::vector<double> position_, gradient_, recorded_position_, recorded_gradient_;
  struct Flight {
    size_t attempts = 0;
    double f0 = 0, alpha = 2;
    std::vector<double> base_gradient;
    Eigen::VectorXd direction;
  };
  std::optional<Flight> flight_;
  static constexpr uint64_t flight_magic = 0x50534e4557464c54ULL;
  std::vector<int> integers_;
  void require_valid() const {
    if (poisoned_) throw std::runtime_error("Newton state failed during a step");
  }
  void settings(ps_state::Encoder& e) const {
    e.u64(0x505953544e455754ULL); e.u64(1); e.u64(n_);
    e.u64(Jacobian); e.real(tolerance_);
  }
  // The existing observational overlay reports the base gradient and every
  // backtracking trial. The final successful accepted record describes the
  // returned point (or the base if the minimum step size was reached).
  static int record(void* ptr, const double* row, size_t width) noexcept {
    auto& s = *static_cast<NewtonState*>(ptr);
    if (!row || width != 6+2*s.n_ || s.evaluations_ == (std::numeric_limits<size_t>::max)()) return -1;
    ++s.evaluations_;
    try { ps_state_trace::optimizer(s.iteration_+1, row, width); }
    catch (...) { return -1; }
    if (row[3] == 1) {
      s.recorded_ = row[2] == 0;
      if (s.recorded_) {
        s.recorded_lp_ = row[5];
        std::copy_n(row+6, s.n_, s.recorded_position_.begin());
        std::copy_n(row+6+s.n_, s.n_, s.recorded_gradient_.begin());
      }
    }
    return 0;
  }
  // Preserve the exact pinned Newton arithmetic and upstream trace row layout.
  // The initial Hessian evaluation is one indivisible operation. The ordinary
  // upstream newton_step remains an independent reference for completed steps.
  void complete(double value, const std::vector<double>& point,
                const std::vector<double>& gradient) {
    const double previous = lp_;
    position_ = point; gradient_ = gradient; lp_ = value;
    validate();
    ++iteration_;
    if (std::fabs(lp_-previous) <= tolerance_) code_ = stan::optimization::TERM_ABSF;
    flight_.reset();
  }
  void start() {
    flight_.emplace(); auto& f = *flight_;
    std::vector<double> hessian;
    f.f0 = stan::model::grad_hess_log_prob<true,Jacobian>(
        model_, position_, integers_, f.base_gradient, hessian);
    // Upstream starts its search at -1e100. Values below that sentinel do
    // not define a valid accepted Newton step in the explicit driver.
    if (!std::isfinite(f.f0) || f.f0 <= -1e100)
      throw std::runtime_error("Invalid Newton base objective for backtracking");
    ps_trace::newton_record(position_, f.f0, f.base_gradient, 0.0, true, 0, true);
    stan::optimization::matrix_d H(n_,n_);
    for (size_t i=0; i<hessian.size(); ++i) H(i)=hessian[i];
    f.direction.resize(n_);
    for (size_t i=0; i<n_; ++i) f.direction(i)=f.base_gradient[i];
    stan::optimization::make_negative_definite_and_solve(H,f.direction);
    f.attempts=1;
  }
  void trial() {
    auto& f=*flight_;
    f.alpha *= 0.5;
    if (f.alpha < 1e-50) {
      complete(f.f0,position_,f.base_gradient);
      return;
    }
    std::vector<double> point(n_), gradient;
    for (size_t i=0; i<n_; ++i) point[i]=position_[i]-f.alpha*f.direction[i];
    double value;
    bool failed=false;
    try {
      value=stan::model::log_prob_grad<true,Jacobian>(model_,point,integers_,gradient);
    } catch (const std::domain_error&) {
      value=-1e100; failed=true;
    }
    ++f.attempts;
    const bool accepted=!(value < f.f0);
    ps_trace::newton_record(point,value,gradient,f.alpha,accepted,failed?1:0);
    if (accepted) {
      if (failed) throw std::runtime_error("Invalid accepted Newton trial");
      complete(value,point,gradient);
    }
  }
  void restore_flight(ps_state::Decoder& d) {
    if (code_ || d.u64()!=flight_magic || d.u64()!=1)
      throw std::invalid_argument("Invalid Newton continuation version");
    flight_.emplace(); auto& f=*flight_;
    // alpha halves after every trial. No more than 167 halvings fit above
    // the pinned minimum step size (the base evaluation counts as one).
    f.attempts=d.count(167); f.alpha=d.real(); f.f0=d.real();
    if (!f.attempts || f.attempts >= evaluations_ || f.f0<=-1e100 ||
        f.alpha!=std::ldexp(2.0,1-static_cast<int>(f.attempts)) || f.alpha<1e-50)
      throw std::invalid_argument("Invalid Newton continuation cursor");
    d.vector(f.base_gradient,n_);
    if (d.count(n_)!=n_ || n_>d.remaining/8)
      throw std::invalid_argument("Wrong Newton direction length");
    f.direction.resize(n_);
    for(size_t i=0;i<n_;++i) f.direction[i]=d.ieee();
  }
  void validate() const {
    if (!std::isfinite(lp_) || !std::all_of(position_.begin(), position_.end(), [](double v){return std::isfinite(v);}) ||
        !std::all_of(gradient_.begin(), gradient_.end(), [](double v){return std::isfinite(v);}))
      throw std::runtime_error("Nonfinite Newton state");
  }
 public:
  NewtonState(Model& model, const ps_options& o, const double* x, size_t n,
              const uint8_t* bytes, size_t length)
      : model_(model), n_(n), tolerance_(o.tol_obj), position_(n), gradient_(n), recorded_position_(n), recorded_gradient_(n) {
    if (!n || n > ps_state::max_bytes/32 || !std::isfinite(tolerance_) || tolerance_ < 0)
      throw std::invalid_argument("Invalid Newton state settings");
    if (bytes) {
      ps_state::Encoder expected;
      settings(expected);
      if (length < expected.bytes.size() || !std::equal(expected.bytes.begin(),expected.bytes.end(),bytes))
        throw std::invalid_argument("Native Newton checkpoint settings differ");
      ps_state::Decoder d(bytes+expected.bytes.size(), length-expected.bytes.size());
      iteration_ = d.count((std::numeric_limits<size_t>::max)());
      evaluations_ = d.count((std::numeric_limits<size_t>::max)());
      const auto code = d.u64();
      if ((code != stan::optimization::TERM_SUCCESS && code != stan::optimization::TERM_ABSF) ||
          evaluations_ <= iteration_ || (iteration_ == 0 && code != stan::optimization::TERM_SUCCESS))
        throw std::invalid_argument("Invalid Newton checkpoint counters");
      code_ = static_cast<int>(code);
      lp_ = d.real();
      d.vector(position_,n_); d.vector(gradient_,n_);
      if (d.remaining) restore_flight(d);
      d.done();
    } else {
      if (!x || length) throw std::invalid_argument("Missing initial Newton position");
      std::copy_n(x,n_,position_.begin());
      if (!std::all_of(position_.begin(),position_.end(),[](double v){return std::isfinite(v);}))
        throw std::invalid_argument("Nonfinite initial Newton position");
      // Same proportional objective at every boundary, including iteration 0.
      // No RNG belongs to this optimizer; snapshot generated quantities are separate.
      lp_ = stan::model::log_prob_grad<true,Jacobian>(model_,position_,integers_,gradient_);
      evaluations_ = 1;
    }
    validate();
  }
  void step(size_t count) override {
    require_valid();
    if (count > (std::numeric_limits<size_t>::max)()-iteration_)
      throw std::overflow_error("Newton iteration overflow");
    try {
      for (size_t i=0; i<count && code_ == stan::optimization::TERM_SUCCESS; ++i) {
        if (flight_) {
          evaluate((std::numeric_limits<size_t>::max)());
          continue;
        }
        ps_options trace{};
        trace.trace = &record;
        trace.trace_arg = this;
        trace.trace_limit = (std::numeric_limits<size_t>::max)();
        ps_trace::Scope scope(trace);
        recorded_ = false;
        const double previous = lp_;
        lp_ = stan::optimization::newton_step<Model,Jacobian>(model_,position_,integers_);
        scope.finish();
        if (!recorded_ || recorded_lp_ != lp_ || recorded_position_ != position_)
          throw std::runtime_error("Newton accepted-point diagnostic missing or invalid");
        gradient_ = recorded_gradient_;
        validate();
        ++iteration_;
        if (std::fabs(lp_-previous) <= tolerance_) code_ = stan::optimization::TERM_ABSF;
      }
    } catch (...) { poisoned_ = true; throw; }
  }
  void evaluate(size_t count) override {
    require_valid();
    if (!count || code_ || iteration_ == (std::numeric_limits<size_t>::max)())
      throw std::invalid_argument("Invalid Newton evaluation budget or terminated state");
    try {
      ps_options trace{};
      trace.trace=&record; trace.trace_arg=this;
      trace.trace_limit=(std::numeric_limits<size_t>::max)();
      ps_trace::Scope scope(trace);
      if (!flight_) { start(); --count; }
      while (count-- && flight_) trial();
      // The minimum-step exit is a non-evaluation boundary; publish it now
      // rather than exposing a cursor with no subsequent numerical work.
      if (flight_ && flight_->alpha*0.5<1e-50)
        complete(flight_->f0,position_,flight_->base_gradient);
      scope.finish();
    } catch (...) { poisoned_=true; throw; }
  }
  ps_cursor_info cursor() const override {
    require_valid();
    uint32_t flags = PS_CURSOR_EVALUATION;
    if (flight_) flags |= PS_CURSOR_IN_FLIGHT;
    return {iteration_, flight_ ? flight_->attempts : 0, 0, 0, flags, code_};
  }
  std::vector<double> details() const override {
    require_valid();
    return {flight_?static_cast<double>(flight_->attempts):0.0,
            flight_?1.0:0.0};
  }
  void inspect(ps_state_info& info,double* x,double* g,size_t n) const override {
    require_valid();
    if (n != n_ || !x || !g) throw std::invalid_argument("Wrong Newton inspection shape");
    info = {iteration_,evaluations_,code_,lp_};
    std::copy(position_.begin(),position_.end(),x);
    std::copy(gradient_.begin(),gradient_.end(),g);
  }
  std::vector<uint8_t> checkpoint() const override {
    require_valid();
    ps_state::Encoder e;
    settings(e); e.u64(iteration_); e.u64(evaluations_); e.u64(code_); e.real(lp_);
    e.vector(position_); e.vector(gradient_);
    if (flight_) {
      const auto& f=*flight_;
      e.u64(flight_magic); e.u64(1); e.u64(f.attempts); e.real(f.alpha); e.real(f.f0);
      e.vector(f.base_gradient); e.u64(n_);
      for(size_t i=0;i<n_;++i) e.ieee(f.direction[i]);
    }
    return std::move(e.bytes);
  }
};
}  // namespace ps

// GPL-3.0-only. Checkpoint Newton at completed upstream backtracking steps.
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

namespace ps {
template<bool Jacobian> class NewtonState final : public AlgorithmState {
  Model& model_;
  size_t n_, iteration_ = 0, evaluations_ = 0;
  double tolerance_, lp_ = 0, recorded_lp_ = 0;
  int code_ = stan::optimization::TERM_SUCCESS;
  bool poisoned_ = false, recorded_ = false;
  std::vector<double> position_, gradient_, recorded_position_;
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
        std::copy_n(row+6+s.n_, s.n_, s.gradient_.begin());
      }
    }
    return 0;
  }
  void validate() const {
    if (!std::isfinite(lp_) || !std::all_of(position_.begin(), position_.end(), [](double v){return std::isfinite(v);}) ||
        !std::all_of(gradient_.begin(), gradient_.end(), [](double v){return std::isfinite(v);}))
      throw std::runtime_error("Nonfinite Newton state");
  }
 public:
  NewtonState(Model& model, const ps_options& o, const double* x, size_t n,
              const uint8_t* bytes, size_t length)
      : model_(model), n_(n), tolerance_(o.tol_obj), position_(n), gradient_(n), recorded_position_(n) {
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
      d.vector(position_,n_); d.vector(gradient_,n_); d.done();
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
        validate();
        ++iteration_;
        if (std::fabs(lp_-previous) <= tolerance_) code_ = stan::optimization::TERM_ABSF;
      }
    } catch (...) { poisoned_ = true; throw; }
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
    return std::move(e.bytes);
  }
};
}  // namespace ps

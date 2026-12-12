// GPL-3.0-only. Explicit state around the pinned Stan BFGS minimizer.
// The upstream step(), Wolfe search and curvature update remain unchanged.
#pragma once
#include "service_common.hpp"
#include "state_trace.hpp"
#include "trace_hooks.hpp"
#include "state_codec.hpp"
#include "wolfe_state.hpp"
#include <optional>
#include <stan/optimization/bfgs.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <tuple>
#include <utility>

namespace ps {
namespace optimizer_state {
using namespace stan::optimization;
using ps_state::Encoder;
using ps_state::Decoder;
constexpr uint64_t version = 1;
constexpr uint64_t magic = 0x50595354414e4f50ULL;  // PYSTANOP

// Deriving from the upstream update retains the identical arithmetic. The
// protected circular buffer is serialized in logical order, oldest first.
struct Limited : LBFGSUpdate<> {
  Limited() : LBFGSUpdate<>(5) {}
  void configure(size_t n) { set_history_size(n); }
  void save(Encoder& e, size_t) const {
    e.u64(this->_buf.capacity());
    e.u64(this->_buf.size());
    if (!this->_buf.empty()) {
      if (!(this->_gammak > 0)) throw std::runtime_error("Invalid L-BFGS scale");
      e.real(this->_gammak);
    }
    for (const auto& pair : this->_buf) {
      if (!(std::get<0>(pair) > 0)) throw std::runtime_error("Invalid L-BFGS curvature");
      e.real(std::get<0>(pair));
      e.vector(std::get<1>(pair));
      e.vector(std::get<2>(pair));
    }
  }
  void restore(Decoder& d, size_t n, size_t iterations) {
    const size_t cap = this->_buf.capacity();
    if (d.count(cap) != cap) throw std::invalid_argument("Checkpoint L-BFGS memory differs");
    const size_t count = d.count(std::min(cap, iterations));
    if ((iterations != 0) != (count != 0)) throw std::invalid_argument("Invalid L-BFGS memory");
    this->_buf.clear();
    if (count) {
      this->_gammak = d.real();
      if (this->_gammak <= 0) throw std::invalid_argument("Invalid L-BFGS scale");
    }
    for (size_t i = 0; i < count; ++i) {
      double rho = d.real();
      Eigen::VectorXd y, s;
      if (rho <= 0) throw std::invalid_argument("Invalid L-BFGS curvature");
      d.vector(y, n);
      d.vector(s, n);
      this->_buf.push_back(std::make_tuple(rho, std::move(y), std::move(s)));
    }
  }
};
struct Dense : BFGSUpdate_HInv<> {
  void configure(size_t) {}
  void save(Encoder& e, size_t) const { e.vector(this->pystan_inverse_hessian()); }
  void restore(Decoder& d, size_t n, size_t iterations) {
    const size_t width = iterations ? n : 0;
    if (width && width > ps_state::max_bytes / 8 / width)
      throw std::invalid_argument("Dense BFGS checkpoint too large");
    Eigen::VectorXd values;
    d.vector(values, width*width);
    Eigen::MatrixXd matrix = Eigen::Map<const Eigen::MatrixXd>(values.data(), width, width);
    this->pystan_inverse_hessian(matrix);
  }
};

inline bool valid_code(int32_t code) {
  return code == TERM_SUCCESS || code == TERM_ABSX || code == TERM_ABSF ||
         code == TERM_RELF || code == TERM_ABSGRAD || code == TERM_RELGRAD;
}

// Own the model adaptor and minimizer, without using the service loop (whose
// maxIts is fixed and whose output may draw generated-quantity random numbers).
// Ordinary steps remain upstream; opt-in WolfeState owns unfinished trials.
template<class Update, bool Jacobian>
class Optimizer final : public AlgorithmState,
    private BFGSMinimizer<ModelAdaptor<Model, Jacobian>, Update> {
  using Base = BFGSMinimizer<ModelAdaptor<Model, Jacobian>, Update>;
  size_t n_;
  int algorithm_;
  int code_ = TERM_SUCCESS;
  bool poisoned_ = false;
  size_t history_size_;
  std::optional<WolfeState> flight_;
  // ModelAdaptor holds this pointer. No formatted logging is required here.
  // Use nullptr rather than a stream whose buffer can grow over a long run.
  void require_valid() const {
    if (poisoned_) throw std::runtime_error("Optimizer state failed during a step");
  }
  void settings(Encoder& e) const {
    e.u64(magic); e.u64(version); e.u64(n_); e.u64(algorithm_);
    e.u64(Jacobian); e.u64(history_size_);
    e.real(this->_ls_opts.alpha0); e.real(this->_ls_opts.c1); e.real(this->_ls_opts.c2);
    e.real(this->_ls_opts.minAlpha); e.real(this->_ls_opts.maxLSIts);
    e.real(this->_ls_opts.maxLSRestarts);
    e.real(this->_conv_opts.tolAbsF); e.real(this->_conv_opts.tolRelF);
    e.real(this->_conv_opts.tolAbsGrad); e.real(this->_conv_opts.tolRelGrad);
    e.real(this->_conv_opts.tolAbsX); e.real(this->_conv_opts.fScale);
  }
  void restore(const uint8_t* bytes, size_t length) {
    Encoder expected;
    settings(expected);
    if (length < expected.bytes.size() ||
        !std::equal(expected.bytes.begin(), expected.bytes.end(), bytes))
      throw std::invalid_argument("Native optimizer checkpoint settings differ");
    Decoder d(bytes + expected.bytes.size(), length - expected.bytes.size());
    this->_itNum = d.count(std::numeric_limits<size_t>::max() - 1);
    code_ = static_cast<int>(d.count(40));
    if (!valid_code(code_) || (!this->_itNum && code_))
      throw std::invalid_argument("Invalid optimizer checkpoint status");
    const auto evaluations = d.count(std::numeric_limits<size_t>::max());
    if (evaluations <= this->_itNum) throw std::invalid_argument("Invalid evaluation count");
    this->_func.pystan_set_fevals(evaluations);
    this->_fk = d.real(); this->_fk_1 = d.real(); this->_alphak_1 = d.real();
    this->_alpha = d.real(); this->_alpha0 = d.real();
    d.vector(this->_xk, n_); d.vector(this->_gk, n_); d.vector(this->_pk, n_);
    const size_t previous = this->_itNum ? n_ : 0;
    d.vector(this->_xk_1, previous); d.vector(this->_gk_1, previous);
    d.vector(this->_pk_1, previous);
    this->_qn.restore(d, n_, this->_itNum);
    if (d.remaining) {
      if (code_ != TERM_SUCCESS) throw std::invalid_argument("Terminal optimizer has a Wolfe flight");
      flight_.emplace(); flight_->restore(d, n_, this->_ls_opts);
      if (flight_->attempts >= evaluations || (this->_itNum == 0 && flight_->reset != 1))
        throw std::invalid_argument("Invalid Wolfe evaluation count");
    }
    d.done();
    // _note is reset on the next step. The adaptor scratch vectors are
    // overwritten by the next density evaluation; they are not algorithm state.
    this->_note.clear();
  }
  void start_search(int reset) {
    auto& f = *flight_;
    Eigen::VectorXd direction = this->_pk;
    if (reset) direction.noalias() = -this->_gk;
    double alpha;
    if (this->_itNum && reset != 2)
      alpha = std::min(1.0, 1.01 * CubicInterp(this->_gk_1.dot(this->_pk_1),
          this->_alphak_1, this->_fk - this->_fk_1, this->_gk.dot(this->_pk_1),
          this->_ls_opts.minAlpha, 1.0));
    else alpha = this->_ls_opts.alpha0;
    f.start(reset, alpha, direction, this->_fk, this->_gk, this->_ls_opts);
    f.prepare(this->_ls_opts);
  }
  void complete_search() {
    auto& f = *flight_;
    ++this->_itNum;
    this->_alpha0=f.guess; this->_alpha=f.alpha;
    this->_pk=std::move(f.direction); this->_xk_1=std::move(f.trial_x);
    this->_gk_1=std::move(f.trial_g); this->_fk_1=f.trial_f;
    int reset=f.reset;
    if (f.phase==WolfeState::failed) { code_=TERM_LSFAIL; flight_.reset(); return; }
    std::swap(this->_fk,this->_fk_1);
    this->_xk.swap(this->_xk_1); this->_gk.swap(this->_gk_1); this->_pk.swap(this->_pk_1);
    Eigen::VectorXd sk,yk;
    sk.noalias()=this->_xk-this->_xk_1; yk.noalias()=this->_gk-this->_gk_1;
    double gradNorm=this->_gk.norm(), stepNorm=sk.norm();
    if (reset) {
      double B0fact=this->_qn.update(yk,sk,true);
      this->_pk_1 /= B0fact; this->_alphak_1=this->_alpha*B0fact;
    } else { this->_qn.update(yk,sk); this->_alphak_1=this->_alpha; }
    this->_qn.search_direction(this->_pk,this->_gk);
    if (std::fabs(this->_fk_1-this->_fk)<this->_conv_opts.tolAbsF) code_=TERM_ABSF;
    else if (gradNorm<this->_conv_opts.tolAbsGrad) code_=TERM_ABSGRAD;
    else if (stepNorm<this->_conv_opts.tolAbsX) code_=TERM_ABSX;
    else if (this->_itNum>=this->_conv_opts.maxIts) code_=TERM_MAXIT;
    else if (this->rel_obj_decrease()<this->_conv_opts.tolRelF*std::numeric_limits<double>::epsilon()) code_=TERM_RELF;
    else if (this->rel_grad_norm()<this->_conv_opts.tolRelGrad*std::numeric_limits<double>::epsilon()) code_=TERM_RELGRAD;
    else code_=TERM_SUCCESS;
    flight_.reset();
  }

 public:
  Optimizer(Model& model, const ps_options& o, const double* initial, size_t n,
            const uint8_t* bytes, size_t length)
      : Base(ModelAdaptor<Model, Jacobian>(model, std::vector<int>{}, nullptr)),
        n_(n), algorithm_(o.algorithm), history_size_(o.history_size) {
    if (!n_ || n_ != model.num_params_r() || !history_size_)
      throw std::invalid_argument("Invalid explicit optimizer dimension or memory");
    if (history_size_ > ps_state::max_bytes / 8 / n_ / 2 ||
        (algorithm_ == 3 && n_ > ps_state::max_bytes / 8 / n_))
      throw std::invalid_argument("Optimizer state exceeds checkpoint size bound");
    this->_qn.configure(history_size_);
    this->_ls_opts.alpha0 = o.init_alpha;
    this->_conv_opts.tolAbsF = o.tol_obj;
    this->_conv_opts.tolRelF = o.tol_rel_obj;
    this->_conv_opts.tolAbsGrad = o.tol_grad;
    this->_conv_opts.tolRelGrad = o.tol_rel_grad;
    this->_conv_opts.tolAbsX = o.tol_param;
    this->_conv_opts.maxIts = std::numeric_limits<size_t>::max();
    Encoder check;
    settings(check);  // validates finite options
    if (o.init_alpha <= 0 || o.tol_obj < 0 || o.tol_rel_obj < 0 || o.tol_grad < 0 ||
        o.tol_rel_grad < 0 || o.tol_param < 0)
      throw std::invalid_argument("Invalid optimizer tolerances");
    if (bytes) {
      restore(bytes, length);  // no gradient reevaluation on restoration
    } else {
      if (!initial || length) throw std::invalid_argument("Missing initial position");
      Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(initial, n_);
      if (!x.allFinite()) throw std::invalid_argument("Nonfinite initial position");
      this->initialize(x);
      // Stan does not read previous-step scalars until after step 1; initialize
      // them explicitly so a step-zero checkpoint never reads indeterminate data.
      this->_fk_1 = this->_alphak_1 = this->_alpha = this->_alpha0 = 0;
    }
  }
  void step(size_t count) override {
    require_valid();
    if (code_ < 0) throw std::runtime_error("Optimizer line search failed");
    if (count > std::numeric_limits<size_t>::max() - 1 - this->_itNum)
      throw std::overflow_error("Optimizer iteration overflow");
    try {
      for (size_t i = 0; i < count && code_ == TERM_SUCCESS; ++i) {
        if (flight_) {
          while (flight_) evaluate((std::numeric_limits<size_t>::max)());
        } else if (ps_state_trace::enabled()) {
          size_t iteration = this->_itNum+1;
          ps_options trace{};
          trace.trace = [](void* arg, const double* row, size_t width) noexcept -> int {
            try {
              ps_state_trace::optimizer(*static_cast<const size_t*>(arg), row, width);
              return 0;
            } catch (...) { return -1; }
          };
          trace.trace_arg = &iteration;
          trace.trace_limit = (std::numeric_limits<size_t>::max)();
          ps_trace::Scope scope(trace);
          code_ = Base::step();
          scope.finish();
        } else code_ = Base::step();
        if (!this->_xk.allFinite() || !this->_gk.allFinite() || !std::isfinite(this->_fk))
          throw std::runtime_error("Nonfinite explicit optimizer state");
      }
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }
  bool in_flight() const noexcept { return flight_.has_value(); }
  size_t attempts() const noexcept { return flight_ ? flight_->attempts : 0; }
  size_t evaluation_count() const { return this->_func.fevals(); }
  void evaluate(size_t count) override {
    require_valid();
    if (!count || this->_itNum == (std::numeric_limits<size_t>::max)()-1)
      throw std::invalid_argument("Invalid optimizer evaluation budget");
    if (code_ != TERM_SUCCESS) throw std::runtime_error("Optimizer has terminated");
    try {
      if (!flight_) {
        flight_.emplace();
        flight_->trial_x=this->_xk_1; flight_->trial_g=this->_gk_1;
        flight_->trial_f=this->_fk_1;
        start_search(this->_itNum ? 0 : 1);
      }
      while (count-- && flight_) {
        auto& f=*flight_;
        f.attempt(this->_func,this->_xk,this->_fk,this->_ls_opts,this->_itNum+1);
        if (f.phase==WolfeState::failed && !f.reset) {
          ++f.search; start_search(2);
        } else if (f.phase==WolfeState::failed || f.phase==WolfeState::accepted) {
          complete_search();
        }
      }
      if (!this->_xk.allFinite() || !this->_gk.allFinite() || !std::isfinite(this->_fk))
        throw std::runtime_error("Nonfinite explicit optimizer state");
    } catch (...) { poisoned_=true; throw; }
  }
  ps_cursor_info cursor() const override {
    require_valid();
    uint32_t flags = PS_CURSOR_EVALUATION;
    if (flight_) flags |= PS_CURSOR_IN_FLIGHT;
    return {this->_itNum, attempts(), 0, 0, flags, code_};
  }
  std::vector<double> details() const override {
    require_valid();
    return {static_cast<double>(attempts()), flight_ ? static_cast<double>(flight_->search) : 0.0};
  }
  void inspect(ps_state_info& info, double* x, double* g, size_t n) const override {
    require_valid();
    if (n != n_ || !x || !g) throw std::invalid_argument("Wrong optimizer inspection shape");
    info = {this->_itNum, this->_func.fevals(), code_, -this->_fk};
    for (size_t i = 0; i < n; ++i) { x[i] = this->_xk[i]; g[i] = -this->_gk[i]; }
  }
  std::vector<uint8_t> checkpoint() const override {
    require_valid();
    if (!valid_code(code_)) throw std::runtime_error("Cannot checkpoint a failed optimizer");
    Encoder e;
    settings(e);
    e.u64(this->_itNum); e.u64(code_); e.u64(this->_func.fevals());
    e.real(this->_fk); e.real(this->_fk_1); e.real(this->_alphak_1);
    e.real(this->_alpha); e.real(this->_alpha0);
    e.vector(this->_xk); e.vector(this->_gk); e.vector(this->_pk);
    e.vector(this->_xk_1); e.vector(this->_gk_1); e.vector(this->_pk_1);
    this->_qn.save(e, n_);
    if (flight_) flight_->save(e);
    return std::move(e.bytes);
  }
};
}  // namespace optimizer_state
}  // namespace ps

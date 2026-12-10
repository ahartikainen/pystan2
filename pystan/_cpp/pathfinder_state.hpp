// GPL-3.0-only. Explicit Pathfinder search using Stan's L-BFGS and native
// Taylor approximation/ELBO routines. Snapshot draws have a separate RNG.
#pragma once
#include "optimizer_state.hpp"
#include "rng_state.hpp"
#include "pathfinder_candidate.hpp"
#include <optional>
#include <stan/services/pathfinder/single.hpp>
#include <stan/services/util/create_rng.hpp>
#include <boost/circular_buffer.hpp>

namespace ps {
namespace pathfinder_state {
namespace pf = stan::services::pathfinder::internal;
using ps_state::Encoder;
using ps_state::Decoder;
using Search = optimizer_state::Optimizer<optimizer_state::Limited, true>;

constexpr uint64_t magic = 0x50595354414e5046ULL;
constexpr double missing = -std::numeric_limits<double>::max();

inline ps_options optimizer_options(ps_options o) {
  o.algorithm = 2;
  o.jacobian = 1;
  return o;
}

class Pathfinder final : public AlgorithmState {
  Model& model_;
  const size_t n_, memory_;
  const ps_options config_;
  stan::rng_t rng_;
  Logger logger_;
  std::unique_ptr<Search> search_;
  ps_state_info current_{};
  Eigen::VectorXd position_, gradient_, alpha_;
  boost::circular_buffer<Eigen::VectorXd> steps_, changes_;
  size_t best_iteration_ = 0, elbo_evaluations_ = 0;
  double best_elbo_ = missing, last_elbo_ = missing;
  pf::taylor_approx_t best_{};
  bool poisoned_ = false;
  std::optional<Candidate> candidate_;

  void require_valid() const {
    if (poisoned_) throw std::runtime_error("Pathfinder state failed during a step");
  }
  void settings(Encoder& e) const {
    e.u64(magic); e.u64(1); e.u64(n_); e.u64(memory_);
    e.u64(config_.seed); e.u64(config_.chain); e.u64(config_.elbo_samples);
    e.real(config_.init_alpha); e.real(config_.tol_obj); e.real(config_.tol_rel_obj);
    e.real(config_.tol_grad); e.real(config_.tol_rel_grad); e.real(config_.tol_param);
  }
  void inspect_search() {
    search_->inspect(current_, position_.data(), gradient_.data(), n_);
  }
  bool valid_factor(const pf::taylor_approx_t& a) const {
    const auto rank = a.L_approx.rows();
    return a.x_center.size() == static_cast<Eigen::Index>(n_) && a.x_center.allFinite() &&
      a.alpha.size() == static_cast<Eigen::Index>(n_) && a.alpha.allFinite() &&
      (a.alpha.array() > 0).all() && std::isfinite(a.logdetcholHk) && rank > 0 &&
      rank <= static_cast<Eigen::Index>(n_) && a.L_approx.cols() == rank &&
      a.L_approx.allFinite() && (a.L_approx.diagonal().array() > 0).all() &&
      (a.use_full ? (rank == static_cast<Eigen::Index>(n_) && a.Qk.size() == 0) :
        (rank <= static_cast<Eigen::Index>(2 * memory_) &&
         a.Qk.rows() == static_cast<Eigen::Index>(n_) && a.Qk.cols() == rank && a.Qk.allFinite()));
  }
  template<class Buffer> Eigen::VectorXd curvature(const Eigen::VectorXd& x,
      const Eigen::VectorXd& g, Buffer& steps, Buffer& changes) const {
    steps.push_back(x-position_); changes.push_back(gradient_-g);
    Eigen::VectorXd alpha=alpha_;
    const auto& y=changes.back(); const auto& step=steps.back();
    if (pf::check_curve(y,step)) alpha=pf::form_diag(alpha,y,step).matrix().eval();
    if (!alpha.allFinite() || !(alpha.array()>0).all())
      throw std::runtime_error("Invalid Pathfinder diagonal curvature");
    return alpha;
  }
  void accept_search() {
    Eigen::VectorXd x(n_),g(n_);
    ps_state_info actual{}; search_->inspect(actual,x.data(),g.data(),n_);
    if (actual.code<0) {
      current_=actual; position_=std::move(x); gradient_=std::move(g);
      last_elbo_=missing; search_.reset(); return;
    }
    alpha_=curvature(x,g,steps_,changes_);
    current_=actual; position_=std::move(x); gradient_=std::move(g);
  }
  void begin_candidate() {
    Eigen::VectorXd x(n_),g(n_);
    ps_state_info actual{}; search_->inspect(actual,x.data(),g.data(),n_);
    if (actual.code<0) { accept_search(); return; }
    auto steps=steps_, changes=changes_;
    Eigen::VectorXd alpha=curvature(x,g,steps,changes);
    Eigen::MatrixXd y_matrix(n_,changes.size()), s_matrix(n_,steps.size());
    for (size_t j=0;j<steps.size();++j) { y_matrix.col(j)=changes[j]; s_matrix.col(j)=steps[j]; }
    Eigen::MatrixXd Rk=Eigen::MatrixXd::Zero(steps.size(),steps.size());
    Rk.template triangularView<Eigen::Upper>()=s_matrix.transpose()*y_matrix;
    Eigen::VectorXd Dk=Rk.diagonal();
    Rk.triangularView<Eigen::Upper>().solveInPlace(s_matrix.transpose());
    s_matrix=-s_matrix;
    Eigen::VectorXd minimized_grad=-g;
    auto factor=pf::taylor_approximation(y_matrix,alpha,Dk,s_matrix.transpose(),x,minimized_grad);
    // Do not change the batched Gaussian generator or use scalar proposal
    // generation: that can change both RNG and floating-point reduction order.
    try {
      auto unused=[](auto&&,auto&&) -> double { throw std::logic_error("Unexpected proposal density call"); };
      auto batch=pf::est_approx_draws<false>(unused,rng_,factor,config_.elbo_samples,
          alpha,std::string("Explicit Pathfinder: "),logger_,false);
      candidate_.emplace(); candidate_->factor=std::move(factor);
      candidate_->proposals=std::move(batch.repeat_draws); candidate_->lp=std::move(batch.lp_mat);
    } catch (const std::domain_error&) {
      accept_search(); select_candidate(-std::numeric_limits<double>::infinity(),0,pf::taylor_approx_t{});
    }
  }
  void evaluate_proposals(size_t count) {
    auto& c=*candidate_;
    const size_t end=c.cursor+std::min(count,static_cast<size_t>(config_.elbo_samples)-c.cursor);
    std::stringstream stream;
    Eigen::VectorXd point;
    while (c.cursor<end) {
      size_t i=c.cursor++;
      try {
        point=c.proposals.col(i);
        c.lp(i,1)=model_.template log_prob<false,true>(point,&stream);
        ps_state_trace::emit(current_.iteration+1,ps_state_trace::pathfinder_density,
            static_cast<double>(i+1),0,ps_state_trace::missing,ps_state_trace::missing,c.lp(i,1));
      } catch (const std::domain_error&) {
        c.lp(i,1)=-std::numeric_limits<double>::infinity();
        ps_state_trace::emit(current_.iteration+1,ps_state_trace::pathfinder_density,static_cast<double>(i+1),1);
      }
      if (!stream.str().empty()) { logger_.info("Explicit Pathfinder: "+stream.str()); stream.str(std::string()); }
    }
    if (c.cursor==static_cast<size_t>(config_.elbo_samples)) {
      // Same materialized array and Eigen mean as est_approx_draws<true>.
      Eigen::Array<double,Eigen::Dynamic,1> ratio=c.lp.col(1)-c.lp.col(0);
      double elbo=ratio.mean(); size_t calls=c.cursor;
      auto factor=std::move(c.factor); candidate_.reset();
      accept_search(); select_candidate(elbo,calls,std::move(factor));
    }
  }
  bool in_flight() const { return candidate_.has_value() || (search_ && search_->in_flight()); }
  size_t attempts() const {
    if (!in_flight()) return 0;
    if (!candidate_) return search_->attempts();
    return search_->evaluation_count()-current_.evaluations+candidate_->cursor;
  }
  void update() {
    const Eigen::VectorXd previous_x = position_, previous_g = gradient_;
    search_->step(1);
    inspect_search();
    if (current_.code < 0) {
      // A completed failed line search cannot be resumed. Retain the last
      // valid proposal and terminal state; there is no need to save scratch.
      last_elbo_ = missing;
      search_.reset();
      return;
    }
    steps_.push_back(position_ - previous_x);
    // Optimizer.inspect returns the gradient of log density. Pathfinder's
    // Taylor primitives use the gradient of the minimized negative density.
    changes_.push_back(previous_g - gradient_);
    const auto& y = changes_.back();
    const auto& s = steps_.back();
    if (pf::check_curve(y, s)) alpha_ = pf::form_diag(alpha_, y, s).matrix().eval();
    if (!alpha_.allFinite() || !(alpha_.array() > 0).all())
      throw std::runtime_error("Invalid Pathfinder diagonal curvature");
    Eigen::MatrixXd y_matrix(n_, changes_.size()), s_matrix(n_, steps_.size());
    for (size_t j = 0; j < steps_.size(); ++j) {
      y_matrix.col(j) = changes_[j]; s_matrix.col(j) = steps_[j];
    }
    Eigen::VectorXd minimized_grad = -gradient_;
    size_t proposal = 0;
    auto lp = [this, &proposal](auto&& point, auto&& stream) {
      if (!ps_state_trace::enabled()) return model_.template log_prob<false, true>(point, &stream);
      ++proposal;
      try {
        auto value = model_.template log_prob<false, true>(point, &stream);
        ps_state_trace::emit(current_.iteration, ps_state_trace::pathfinder_density,
                             static_cast<double>(proposal), 0, ps_state_trace::missing,
                             ps_state_trace::missing, value);
        return value;
      } catch (const std::domain_error&) {
        ps_state_trace::emit(current_.iteration, ps_state_trace::pathfinder_density,
                             static_cast<double>(proposal), 1);
        throw;
      }
    };
    auto trial = pf::pathfinder_impl(rng_, lp, alpha_, position_, minimized_grad,
        y_matrix, s_matrix, config_.elbo_samples, std::string("Explicit Pathfinder: "), logger_);
    select_candidate(trial.first.elbo, trial.first.fn_calls, std::move(trial.second));
  }
  void select_candidate(double elbo, size_t calls, pf::taylor_approx_t factor) {
    if (calls > std::numeric_limits<size_t>::max() - elbo_evaluations_)
      throw std::overflow_error("Pathfinder evaluation count overflow");
    elbo_evaluations_ += calls;
    last_elbo_ = std::isfinite(elbo) && valid_factor(factor) ? elbo : missing;
    const bool selected = last_elbo_ != missing && (!best_iteration_ || last_elbo_ > best_elbo_);
    ps_state_trace::emit(current_.iteration, ps_state_trace::pathfinder_candidate,
        ps_state_trace::missing, last_elbo_ == missing ? 1 : 0, selected ? 1 : 0,
        ps_state_trace::missing, last_elbo_ == missing ? ps_state_trace::missing : last_elbo_,
        ps_state_trace::missing, static_cast<double>(calls));
    if (selected) {
      best_iteration_ = current_.iteration;
      best_elbo_ = last_elbo_;
      best_ = std::move(factor);
    }
    if (current_.code != 0) search_.reset();
  }
  void save_factor(Encoder& e) const {
    e.u64(best_iteration_);
    if (!best_iteration_) return;
    if (!valid_factor(best_)) throw std::runtime_error("Invalid Pathfinder proposal factor");
    e.real(best_elbo_); e.real(best_.logdetcholHk);
    e.u64(best_.use_full); e.u64(best_.L_approx.rows());
    e.vector(best_.x_center); e.vector(best_.alpha); e.vector(best_.L_approx); e.vector(best_.Qk);
  }
  void restore_factor(Decoder& d) {
    best_iteration_ = d.count(current_.iteration);
    if (!best_iteration_) return;
    best_elbo_ = d.real(); best_.logdetcholHk = d.real();
    best_.use_full = d.count(1);
    size_t rank = d.count(n_);
    if (!rank || rank > std::min(n_, 2 * memory_) || (best_.use_full && rank != n_))
      throw std::invalid_argument("Invalid Pathfinder factor rank");
    d.vector(best_.x_center, n_); d.vector(best_.alpha, n_);
    Eigen::VectorXd values;
    d.vector(values, rank * rank);
    best_.L_approx = Eigen::Map<const Eigen::MatrixXd>(values.data(), rank, rank);
    d.vector(values, best_.use_full ? 0 : n_ * rank);
    if (!best_.use_full) best_.Qk = Eigen::Map<const Eigen::MatrixXd>(values.data(), n_, rank);
    if (best_elbo_ == missing || !valid_factor(best_))
      throw std::invalid_argument("Invalid Pathfinder proposal factor");
  }
  void restore(const uint8_t* bytes, size_t length) {
    Encoder expected; settings(expected);
    if (length < expected.bytes.size() || !std::equal(expected.bytes.begin(), expected.bytes.end(), bytes))
      throw std::invalid_argument("Native Pathfinder checkpoint settings differ");
    Decoder d(bytes + expected.bytes.size(), length - expected.bytes.size());
    current_.iteration = d.count(std::numeric_limits<size_t>::max() - 1);
    current_.evaluations = d.count(std::numeric_limits<size_t>::max());
    current_.code = static_cast<int>(d.count(32)) - 1;
    if ((current_.code != -1 && !optimizer_state::valid_code(current_.code)) ||
        (!current_.iteration && current_.code) || current_.evaluations <= current_.iteration)
      throw std::invalid_argument("Invalid Pathfinder optimizer state");
    current_.lp = d.real();
    elbo_evaluations_ = d.count(std::numeric_limits<size_t>::max() - current_.evaluations);
    last_elbo_ = d.real();
    d.vector(position_, n_); d.vector(gradient_, n_); d.vector(alpha_, n_);
    if (!(alpha_.array() > 0).all()) throw std::invalid_argument("Invalid Pathfinder curvature");
    size_t expected_count = std::min<uint64_t>(memory_, current_.iteration - (current_.code < 0));
    if (d.count(memory_) != expected_count) throw std::invalid_argument("Invalid Pathfinder history length");
    for (size_t j = 0; j < expected_count; ++j) {
      Eigen::VectorXd s, y; d.vector(s, n_); d.vector(y, n_);
      steps_.push_back(std::move(s)); changes_.push_back(std::move(y));
    }
    restore_factor(d);
    ps_state::restore_rng(d, rng_);
    size_t nested = d.count(d.remaining >= 8 ? d.remaining - 8 : 0);
    if ((current_.code == 0) != (nested != 0)) throw std::invalid_argument("Wrong Pathfinder search payload");
    if (nested) {
      search_ = std::make_unique<Search>(model_, optimizer_options(config_), nullptr, n_, d.p, nested);
      ps_state_info actual{}; Eigen::VectorXd x(n_), g(n_);
      search_->inspect(actual, x.data(), g.data(), n_);
      d.p += nested; d.remaining -= nested;
      if (d.remaining) {
        candidate_.emplace(); candidate_->restore(d,n_,config_.elbo_samples,memory_);
        if (search_->in_flight() || actual.iteration != current_.iteration+1 || actual.code<0 ||
            actual.evaluations<=current_.evaluations)
          throw std::invalid_argument("Invalid Pathfinder candidate search state");
      } else if (actual.iteration != current_.iteration || actual.code != current_.code ||
          actual.lp != current_.lp || (x.array() != position_.array()).any() || (g.array() != gradient_.array()).any() ||
          actual.evaluations != current_.evaluations + search_->attempts())
        throw std::invalid_argument("Pathfinder optimizer payload mismatch");
    }
    d.done();
  }
 public:
  Pathfinder(Model& model, const ps_options& o, const double* initial, size_t n,
             const uint8_t* bytes, size_t length)
      : model_(model), n_(n), memory_(o.history_size), config_(o),
        rng_(stan::services::util::create_rng(o.seed, o.chain)), position_(n), gradient_(n),
        alpha_(Eigen::VectorXd::Ones(n)), steps_(memory_), changes_(memory_) {
    if (bytes) restore(bytes, length);
    else {
      search_ = std::make_unique<Search>(model_, optimizer_options(o), initial, n_, nullptr, 0);
      inspect_search();
    }
  }
  void step(size_t count) override {
    require_valid();
    try {
      for (size_t i = 0; i < count && search_; ++i) {
        if (in_flight()) while (in_flight()) evaluate((std::numeric_limits<size_t>::max)());
        else update();
      }
    } catch (...) { poisoned_ = true; throw; }
  }
  void evaluate(size_t count) override {
    require_valid();
    if (!count || !search_) throw std::invalid_argument("Invalid Pathfinder evaluation budget");
    try {
      while (count && !candidate_) {
        search_->evaluate(1); --count;
        if (!search_->in_flight()) { begin_candidate(); break; }
      }
      if (candidate_ && count) evaluate_proposals(count);
    } catch (...) { poisoned_=true; throw; }
  }
  ps_cursor_info cursor() const override {
    require_valid();
    uint32_t flags = PS_CURSOR_EVALUATION;
    if (in_flight()) flags |= PS_CURSOR_IN_FLIGHT;
    return {current_.iteration, attempts(), 0, 0, flags, current_.code};
  }
  void inspect(ps_state_info& info, double* x, double* g, size_t n) const override {
    require_valid();
    if (!x || !g || n != n_) throw std::invalid_argument("Wrong Pathfinder inspection shape");
    info = current_;
    std::copy_n(position_.data(), n_, x); std::copy_n(gradient_.data(), n_, g);
  }
  std::vector<double> details() const override {
    require_valid();
    double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> values{static_cast<double>(best_iteration_), best_iteration_ ? best_elbo_ : nan,
      last_elbo_ == missing ? nan : last_elbo_, static_cast<double>(elbo_evaluations_),
      best_iteration_ && best_.use_full ? 1.0 : 0.0,
      best_iteration_ ? static_cast<double>(best_.L_approx.rows()) : 0.0};
    if (best_iteration_) {
      auto append = [&](const auto& v) { if (v.size()) values.insert(values.end(), v.data(), v.data() + v.size()); };
      append(best_.x_center); append(best_.alpha); append(best_.L_approx); append(best_.Qk);
    }
    values.push_back(static_cast<double>(attempts()));
    values.push_back(candidate_ ? 2.0 : search_ && search_->in_flight() ? 1.0 : 0.0);
    values.push_back(candidate_ ? static_cast<double>(candidate_->cursor) : 0.0);
    return values;
  }
  std::vector<uint8_t> checkpoint() const override {
    require_valid(); Encoder e; settings(e);
    e.u64(current_.iteration); e.u64(current_.evaluations); e.u64(current_.code + 1);
    e.real(current_.lp); e.u64(elbo_evaluations_); e.real(last_elbo_);
    e.vector(position_); e.vector(gradient_); e.vector(alpha_);
    e.u64(steps_.size());
    for (size_t j = 0; j < steps_.size(); ++j) { e.vector(steps_[j]); e.vector(changes_[j]); }
    save_factor(e); ps_state::save_rng(e, rng_);
    auto nested = search_ ? search_->checkpoint() : std::vector<uint8_t>{};
    e.u64(nested.size());
    if (nested.size() > ps_state::max_bytes - e.bytes.size()) throw std::length_error("Pathfinder checkpoint too large");
    e.bytes.insert(e.bytes.end(), nested.begin(), nested.end());
    if (candidate_) candidate_->save(e);
    return std::move(e.bytes);
  }
  void draw(uint32_t seed, double* out, size_t rows, size_t cols, size_t stride) override {
    require_valid();
    if (!best_iteration_) throw std::runtime_error("No successful Pathfinder approximation yet");
    std::vector<std::string> names;
    model_.constrained_param_names(names, true, true);
    if (!out || !rows || cols != names.size() + 3 || stride < rows)
      throw std::invalid_argument("Wrong Pathfinder output shape");
    auto rng = stan::services::util::create_rng(seed, config_.chain);
    auto lp = [this](auto&& point, auto&& stream) {
      return model_.template log_prob<false, true>(point, &stream);
    };
    // Bound temporary unconstrained proposals even for a disk-backed result.
    const size_t block_size = std::max<size_t>(1, std::min<size_t>(1024, (1 << 20) / n_));
    std::vector<int> ints;
    for (size_t start = 0; start < rows;) {
      const size_t count = std::min(block_size, rows - start);
      auto block = pf::est_approx_draws<false>(lp, rng, best_, count, best_.alpha,
          std::string("Explicit Pathfinder snapshot: "), logger_, true);
      for (size_t i = 0; i < count; ++i) {
        Eigen::VectorXd point = block.repeat_draws.col(i);
        std::vector<double> input(point.data(), point.data() + n_), values;
        model_.write_array(rng, input, ints, values, true, true, nullptr);
        if (values.size() + 3 != cols) throw std::runtime_error("Pathfinder output layout changed");
        size_t row = start + i;
        out[row] = block.lp_mat(i, 0); out[stride+row] = block.lp_mat(i, 1);
        out[2*stride+row] = config_.chain;
        for (size_t c = 0; c < values.size(); ++c) out[(c+3)*stride+row] = values[c];
      }
      start += count;
    }
  }
};
}  // namespace pathfinder_state
}  // namespace ps

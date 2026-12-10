// GPL-3.0-only. Explicit continuation of Stan 2.40's WolfeLineSearch and
// WolfLSZoom. Keep operation ordering, including the original alpha (not
// alpha1) in the expansion Armijo test. One attempt calls the model once.
#pragma once
#include "state_codec.hpp"
#include "state_trace.hpp"
#include <stan/optimization/bfgs_linesearch.hpp>
#include <Eigen/Core>
#include <algorithm>
#include <cmath>

namespace ps { namespace optimizer_state {
struct WolfeState {
  enum Phase { expand, zoom, retry_zoom, accepted, failed };
  Phase phase = expand;
  int reset = 0;
  size_t attempts = 0, search = 1, nits = 0, restarts = 0, zoom_iters = 0;
  double alpha = 0, guess = 0, low = 0, high = 0;
  double low_f = 0, high_f = 0, low_df = 0, high_df = 0;
  double dfp = 0, c1dfp = 0, c2dfp = 0, trial_f = 0;
  Eigen::VectorXd direction, trial_x, trial_g, prev_g;

  template<class Options>
  void start(int reset_b, double initial, const Eigen::VectorXd& p,
             double f, const Eigen::VectorXd& g, const Options& options) {
    reset = reset_b; phase = expand; nits = restarts = zoom_iters = 0;
    guess = alpha = high = initial; low = options.minAlpha;
    low_f = f; low_df = dfp = g.dot(p); high_f = high_df = 0;
    c1dfp = options.c1 * dfp; c2dfp = options.c2 * dfp;
    direction = p; prev_g = g;
  }
  void set_zoom(double lo, double lf, double ld, double hi, double hf, double hd) {
    low = lo; low_f = lf; low_df = ld; high = hi; high_f = hf; high_df = hd;
    phase = zoom;
  }
  // Prepare the next trial without a model call. Detect bracket exhaustion
  // before returning to the caller, so no empty/duplicate partial commit occurs.
  template<class Options> void prepare(const Options& options) {
    if (phase == expand && nits >= options.maxLSIts) phase = failed;
    if (phase == zoom) {
      ++zoom_iters;
      if (std::fabs(low-high) < 1e-16) { phase = failed; return; }
      if (zoom_iters % 5 == 0) alpha = 0.5 * (low+high);
      else {
        double d1 = low_df + high_df - 3 * (low_f-high_f)/(low-high);
        double d2 = std::sqrt(d1*d1-low_df*high_df);
        if (high < low) d2 = -d2;
        alpha = high - (high-low)*(high_df+d2-d1)/(high_df-low_df+2*d2);
        if (!std::isfinite(alpha) ||
            alpha < std::min(low,high)+0.01*std::fabs(low-high) ||
            alpha > std::max(low,high)-0.01*std::fabs(low-high))
          alpha = 0.5*(low+high);
      }
      phase = retry_zoom;
    }
  }
  template<class Func, class Options>
  void attempt(Func& func, const Eigen::VectorXd& x, double f,
               const Options& options, size_t iteration) {
    if (phase != expand && phase != retry_zoom) throw std::logic_error("No Wolfe trial ready");
    const bool expansion = phase == expand;
    const double trial_alpha = expansion ? high : alpha;
    if (expansion) trial_x.noalias() = x + trial_alpha * direction;
    else trial_x = x + trial_alpha * direction;
    int ret = func(trial_x, trial_f, trial_g);
    ++attempts;
    // A failed ModelAdaptor evaluation may leave part of its gradient scratch
    // uninitialized. It is never consumed by Wolfe; discard it before saving.
    if (ret) { trial_g.setZero(x.size()); trial_f = 0; }
    double norm = ps_state_trace::missing, lp = ps_state_trace::missing;
    if (!ret && ps_state_trace::enabled()) {
      norm = 0;
      for (Eigen::Index j=0; j<trial_g.size(); ++j) norm = std::hypot(norm, -trial_g[j]);
      lp = -trial_f;
    }
    if (expansion) {
      if (ret) {
        if (restarts >= options.maxLSRestarts) phase = failed;
        else { high = 0.5*(low+high); ++restarts; }
      } else {
        restarts = 0;
        double new_df = trial_g.dot(direction);
        if (trial_f > f + alpha*c1dfp || (trial_f >= low_f && nits > 0))
          set_zoom(low, low_f, low_df, high, trial_f, new_df);
        else if (std::fabs(new_df) <= -c2dfp) { alpha = high; phase = accepted; }
        else if (new_df >= 0)
          set_zoom(high, trial_f, new_df, low, low_f, low_df);
        else {
          low = high; low_f = trial_f; std::swap(prev_g, trial_g); low_df = new_df;
          high *= 10.0; ++nits;
        }
      }
    } else if (ret) {
      alpha = 0.5*(alpha+std::min(low,high));
      if (std::fabs(std::min(low,high)-alpha) < 1e-16) phase = failed;
    } else {
      double new_df = trial_g.dot(direction);
      if (trial_f > f+alpha*c1dfp || trial_f >= low_f) {
        high = alpha; high_f = trial_f; high_df = new_df; phase = zoom;
      } else if (std::fabs(new_df) <= -c2dfp) phase = accepted;
      else {
        if (new_df*(high-low) >= 0) { high=low; high_f=low_f; high_df=low_df; }
        low=alpha; low_f=trial_f; low_df=new_df; phase=zoom;
      }
    }
    prepare(options);
    ps_state_trace::emit(iteration, ps_state_trace::optimizer_evaluation,
        static_cast<double>(search), ret, phase == accepted ? 1 : 0, trial_alpha, lp, norm);
  }
  static void raw_vector(ps_state::Encoder& e, const Eigen::VectorXd& v) {
    e.u64(v.size()); for (Eigen::Index i=0; i<v.size(); ++i) e.ieee(v[i]);
  }
  static void raw_vector(ps_state::Decoder& d, Eigen::VectorXd& v, size_t n) {
    size_t width=d.count(n);
    if ((width != 0 && width != n) || width>d.remaining/8)
      throw std::invalid_argument("Invalid Wolfe vector width");
    v.resize(width); for (size_t i=0; i<width; ++i) v[i]=d.ieee();
  }
  void save(ps_state::Encoder& e) const {
    e.u64(0x5053574f4c464531ULL); e.u64(1);
    e.u64(phase); e.u64(reset); e.u64(attempts); e.u64(search);
    e.u64(nits); e.u64(restarts); e.u64(zoom_iters);
    for (double v : {alpha,guess,low,high,low_f,high_f,low_df,high_df,dfp,c1dfp,c2dfp,trial_f}) e.ieee(v);
    raw_vector(e,direction); raw_vector(e,trial_x); raw_vector(e,trial_g); raw_vector(e,prev_g);
  }
  template<class Options> void restore(ps_state::Decoder& d, size_t n, const Options& options) {
    if (d.u64()!=0x5053574f4c464531ULL || d.u64()!=1)
      throw std::invalid_argument("Invalid Wolfe checkpoint version");
    phase=static_cast<Phase>(d.count(retry_zoom)); reset=d.count(2);
    attempts=d.count((size_t(1)<<53)-1); search=d.count(2);
    nits=d.count(static_cast<size_t>(options.maxLSIts));
    restarts=d.count(static_cast<size_t>(options.maxLSRestarts));
    zoom_iters=d.count((size_t(1)<<53)-1);
    for (double* v : {&alpha,&guess,&low,&high,&low_f,&high_f,&low_df,&high_df,&dfp,&c1dfp,&c2dfp,&trial_f}) *v=d.ieee();
    raw_vector(d,direction,n); raw_vector(d,trial_x,n); raw_vector(d,trial_g,n); raw_vector(d,prev_g,n);
    if (!attempts || !search || (phase!=expand && phase!=retry_zoom) ||
        direction.size()!=static_cast<Eigen::Index>(n) || !direction.allFinite() ||
        trial_x.size()!=static_cast<Eigen::Index>(n) ||
        prev_g.size()!=static_cast<Eigen::Index>(n) || (reset==2)!=(search==2) ||
        (phase==retry_zoom && !zoom_iters))
      throw std::invalid_argument("Invalid Wolfe checkpoint cursor");
  }
};
}} // namespace ps::optimizer_state

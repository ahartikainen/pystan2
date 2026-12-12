// GPL-3.0-only. Resumable Monte Carlo loops from Stan 2.40's variational
// families and advi.hpp. Keep the upstream summation order and RNG calls.
// Portions adapted from Stan; upstream license follows.
/*
BSD 3-Clause License

Copyright (c) 2011--2020, Stan Developers and their Assignees
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
#pragma once
#include "state_codec.hpp"
#include "state_trace.hpp"
#include <stan/variational/advi.hpp>
#include <type_traits>

namespace ps::variational_state {
// Partial sums may overflow before the upstream finalization checks. Keep
// their exact IEEE bits, including nonfinite values, across checkpoints.
template<class V> void save_mc_array(ps_state::Encoder& e, const V& v) {
  e.u64(v.size());
  for (Eigen::Index i = 0; i < v.size(); ++i) e.ieee(v.data()[i]);
}
template<class V> void restore_mc_array(ps_state::Decoder& d, V& v) {
  const size_t n = static_cast<size_t>(v.size());
  if (d.count(n) != n || n > d.remaining / 8)
    throw std::invalid_argument("Wrong ADVI Monte Carlo accumulator shape");
  for (Eigen::Index i = 0; i < v.size(); ++i) v.data()[i] = d.ieee();
}

template<class Q> struct MonteCarlo {
  static constexpr bool meanfield = std::is_same_v<Q, stan::variational::normal_meanfield>;
  using Scale = std::conditional_t<meanfield, Eigen::VectorXd, Eigen::MatrixXd>;
  size_t successes = 0, dropped = 0, gradient_attempts = 0;
  bool density = false;
  Eigen::VectorXd mean_sum;
  Scale scale_sum;
  double elbo_sum = 0;
  Q q, grad, accumulator;
  explicit MonteCarlo(size_t n) : mean_sum(Eigen::VectorXd::Zero(n)), q(n), grad(n), accumulator(n) {
    if constexpr (meanfield) scale_sum = Scale::Zero(n);
    else scale_sum = Scale::Zero(n, n);
  }
  size_t attempts() const { return gradient_attempts + successes + dropped; }
  template<class M, class RNG, class Logger>
  bool gradient_sample(const Q& source, M& model, RNG& rng, Logger& logger, size_t target) {
    Eigen::VectorXd eta(source.dimension());
    for (int d = 0; d < source.dimension(); ++d) eta(d) = stan::math::normal_rng(0, 1, rng);
    Eigen::VectorXd zeta = source.transform(eta);
    Eigen::VectorXd tmp_mu_grad = Eigen::VectorXd::Zero(source.dimension());
    double tmp_lp = 0;
    try {
      std::stringstream ss;
      stan::model::gradient(model, zeta, tmp_lp, tmp_mu_grad, &ss);
      if (ss.str().length() > 0) logger.info(ss);
      stan::math::check_finite("ADVI Monte Carlo gradient", "Gradient of mu", tmp_mu_grad);
      if (ps_state_trace::enabled()) ps_state_trace::mc_sample(ps_state_trace::advi_gradient_sample,
          successes+dropped+1, false, tmp_lp, tmp_mu_grad.norm());
      mean_sum += tmp_mu_grad;
      if constexpr (meanfield) {
        scale_sum.array() += tmp_mu_grad.array().cwiseProduct(eta.array());
      } else {
        for (int i = 0; i < source.dimension(); ++i)
          for (int j = 0; j <= i; ++j) scale_sum(i,j) += tmp_mu_grad(i)*eta(j);
      }
      ++successes;
    } catch (const std::exception&) {
      ++dropped;
      ps_state_trace::mc_sample(ps_state_trace::advi_gradient_sample, successes+dropped, true);
      if (dropped >= 10*target) throw std::domain_error("ADVI gradient retry limit reached");
    }
    if (successes != target) return false;
    mean_sum /= static_cast<double>(target);
    scale_sum /= static_cast<double>(target);
    if constexpr (meanfield) {
      scale_sum.array() = scale_sum.array().cwiseProduct(source.omega().array().exp());
      scale_sum.array() += 1.0;
      grad.set_mu(mean_sum); grad.set_omega(scale_sum);
    } else {
      scale_sum.diagonal().array() += source.L_chol().diagonal().array().inverse();
      grad.set_mu(mean_sum); grad.set_L_chol(scale_sum);
    }
    return true;
  }
  void start_density() {
    gradient_attempts = successes + dropped;
    successes = dropped = 0; density = true;
  }
  template<class M, class RNG, class Logger>
  bool density_sample(M& model, RNG& rng, Logger& logger, size_t target) {
    Eigen::VectorXd zeta(q.dimension());
    q.sample(rng, zeta);
    try {
      std::stringstream ss;
      double log_prob = model.template log_prob<false, true>(zeta, &ss);
      if (ss.str().length() > 0) logger.info(ss);
      stan::math::check_finite("ADVI Monte Carlo ELBO", "log_prob", log_prob);
      ps_state_trace::mc_sample(ps_state_trace::advi_density_sample, successes+dropped+1, false, log_prob);
      elbo_sum += log_prob;
      ++successes;
    } catch (const std::domain_error&) {
      ++dropped;
      ps_state_trace::mc_sample(ps_state_trace::advi_density_sample, successes+dropped, true);
      if (dropped >= target) throw std::domain_error("ADVI ELBO retry limit reached");
    }
    return successes == target;
  }
  double elbo(size_t target) const {
    double value = elbo_sum;
    value /= target;
    value += q.entropy();
    return value;
  }
};
}  // namespace ps::variational_state

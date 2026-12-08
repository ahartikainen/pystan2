// GPL-3.0-only. Experimental fixed-unit-scale Gaussian likelihood.
// This is an explicit user-header example, not a replacement Stan Math GLM.
// The generated model includes stan/model/model_header.hpp before this file.
#pragma once
#include <cmath>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace pystan_model_namespace {
// f(b) = -0.5 * ||y - X b||^2 - 0.5 * N * log(2*pi)
// The Stan declaration requires X and y to be data, and b to be a vector.
// Keep numerical matrix operations on doubles in all three AD modes. The
// supplied first and second partials are exact derivatives (up to roundoff).
template <typename B, typename X, typename Y>
inline auto gaussian_unit_loglik(const B& beta, const X& design,
                                 const Y& response, std::ostream*) {
  using stan::math::var;
  using S = std::decay_t<decltype(beta(0))>;
  const Eigen::Index k = beta.size();
  if (design.cols() != k || design.rows() != response.size())
    throw std::invalid_argument("gaussian_unit_loglik: inconsistent shapes");
  Eigen::VectorXd b(k);
  for (Eigen::Index i = 0; i < k; ++i) {
    if constexpr (std::is_arithmetic_v<S>) b(i) = beta(i);
    else if constexpr (std::is_same_v<S, var>) b(i) = beta(i).val();
#ifdef STAN_MODEL_FVAR_VAR
    else if constexpr (std::is_same_v<S, stan::math::fvar<var>>) b(i) = beta(i).val_.val();
#endif
    else static_assert(std::is_arithmetic_v<S>, "Unsupported Gaussian likelihood AD type");
  }
  const Eigen::VectorXd residual = response - design * b;
  const double lp = -0.5 * (residual.squaredNorm()
                             + static_cast<double>(response.size()) * std::log(2.0 * 3.14159265358979323846));
  if (!std::isfinite(lp)) throw std::domain_error("gaussian_unit_loglik: nonfinite density");
  if constexpr (std::is_arithmetic_v<S>) {
    return lp;
  } else {
    const Eigen::VectorXd g = design.transpose() * residual;
    if (!g.allFinite()) throw std::domain_error("gaussian_unit_loglik: nonfinite gradient");
    std::vector<var> inputs;
    std::vector<double> partials;
    inputs.reserve(k); partials.reserve(k);
    for (Eigen::Index i = 0; i < k; ++i) {
      if constexpr (std::is_same_v<S, var>) inputs.push_back(beta(i));
#ifdef STAN_MODEL_FVAR_VAR
      else if constexpr (std::is_same_v<S, stan::math::fvar<var>>) inputs.push_back(beta(i).val_);
#endif
      partials.push_back(g(i));
    }
    auto value = stan::math::precomputed_gradients(lp, inputs, partials);
    if constexpr (std::is_same_v<S, var>) {
      return value;
    }
#ifdef STAN_MODEL_FVAR_VAR
    else if constexpr (std::is_same_v<S, stan::math::fvar<var>>) {
      Eigen::VectorXd v(k);
      for (Eigen::Index i = 0; i < k; ++i) v(i) = beta(i).d_.val();
      const Eigen::VectorXd hv = -(design.transpose() * (design * v));
      const double directional = g.dot(v);
      if (!hv.allFinite() || !std::isfinite(directional))
        throw std::domain_error("gaussian_unit_loglik: nonfinite directional derivative");
      // For d = g(b)^T v, the partials w.r.t. b are H(b)v and the
      // partials w.r.t. v are g(b). Both sets are required when b is a
      // nonlinear expression; dropping the tangent operands loses terms.
      inputs.reserve(2*k); partials.resize(2*k);
      for (Eigen::Index i = 0; i < k; ++i) {
        inputs.push_back(beta(i).d_);
        partials[i] = hv(i);
        partials[k+i] = g(i);
      }
      auto tangent = stan::math::precomputed_gradients(directional, inputs, partials);
      return stan::math::fvar<var>(value, tangent);
    }
#endif
  }
}
}  // namespace pystan_model_namespace

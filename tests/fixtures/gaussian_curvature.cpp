// Local compile/chain-rule fixture for the experimental external kernel.
// This models precomputed_gradients using an elementary two-coordinate
// derivative vector. It does NOT validate Stan's own AD implementation or ABI.
#include <Eigen/Core>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>
namespace stan::math {
struct var {
  double value;
  Eigen::Vector2d deriv;
  double val() const { return value; }
};
template <class T> struct fvar {
  T val_, d_;
  fvar(T val, T d) : val_(val), d_(d) {}
};
inline var precomputed_gradients(double value, const std::vector<var>& operands,
                                 const std::vector<double>& partials) {
  assert(operands.size() == partials.size());
  Eigen::Vector2d derivative = Eigen::Vector2d::Zero();
  for (size_t i = 0; i < operands.size(); ++i)
    derivative += partials[i] * operands[i].deriv;
  return {value, derivative};
}
}
#include "gaussian_curvature.hpp"
template <class T> struct Inputs {
  std::array<T, 2> data;
  size_t size() const { return 2; }
  const T& operator()(Eigen::Index i) const { return data[i]; }
};
int main() {
  using namespace stan::math;
  using pystan_model_namespace::gaussian_unit_loglik;
  Eigen::Matrix<double, 3, 2> X;
  X << 1, 2, -1, 3, 2, -1;
  Eigen::Vector3d y(0.4, -0.5, 1.2);
  Eigen::Vector2d beta(0.3, -0.7), v(1.2, -0.5);
  const Eigen::Vector3d residual = y-X*beta;
  const Eigen::Vector2d g = X.transpose()*residual;
  const Eigen::Vector2d hv = -X.transpose()*(X*v);
  const double lp = -0.5*(residual.squaredNorm()+3*std::log(2*std::acos(-1.0)));
  assert(std::abs(gaussian_unit_loglik(beta, X, y, nullptr)-lp) < 1e-12);
  Inputs<var> b{{{ {beta(0), Eigen::Vector2d(1,0)}, {beta(1), Eigen::Vector2d(0,1)} }}};
  auto rev = gaussian_unit_loglik(b, X, y, nullptr);
  assert(std::abs(rev.val()-lp) < 1e-12 && (rev.deriv-g).norm() < 1e-12);
#ifdef STAN_MODEL_FVAR_VAR
  // Deliberately dependent tangents: d(v)/d(beta) is not zero.
  Eigen::Matrix2d tangent_jac;
  tangent_jac << 0.25, -0.1, 0.7, 0.3;
  Inputs<fvar<var>> mixed{{{
    fvar<var>(b(0), {v(0), tangent_jac.row(0).transpose()}),
    fvar<var>(b(1), {v(1), tangent_jac.row(1).transpose()})
  }}};
  auto ad = gaussian_unit_loglik(mixed, X, y, nullptr);
  assert(std::abs(ad.val_.val()-lp) < 1e-12);
  assert((ad.val_.deriv-g).norm() < 1e-12);
  assert(std::abs(ad.d_.val()-g.dot(v)) < 1e-12);
  assert((ad.d_.deriv-hv-tangent_jac.transpose()*g).norm() < 1e-12);
#endif
  bool rejected = false;
  try { gaussian_unit_loglik(beta, X, Eigen::VectorXd::Zero(2), nullptr); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  rejected = false;
  beta(0) = std::numeric_limits<double>::quiet_NaN();
  try { gaussian_unit_loglik(beta, X, y, nullptr); }
  catch (const std::domain_error&) { rejected = true; }
  assert(rejected);
}

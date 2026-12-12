// GPL-3.0-only. Included after stanc's concrete model class (third-order builds).
#pragma once
#include <stan/math/mix.hpp>

// model_base has no virtual fvar<fvar<var>> overload. All construction still
// goes through new_model; use its actual concrete type only within this TU.
void ps_model_third(stan::model::model_base& base, const Eigen::VectorXd& theta,
                    const Eigen::VectorXd& u, const Eigen::VectorXd& v,
                    bool propto, bool jacobian, double& lp,
                    double* gradient, double* product) {
  using First = stan::math::fvar<stan::math::var>;
  using Mixed = stan::math::fvar<First>;
  auto& model = static_cast<stan_model&>(base);
  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<Mixed, -1, 1> coordinates(theta.size());
  for (Eigen::Index i = 0; i < theta.size(); ++i)
    coordinates(i) = Mixed(First(theta(i), u(i)), First(v(i), 0.0));
  Mixed value = propto ? (jacobian ? model.template log_prob<true, true>(coordinates, nullptr)
                                  : model.template log_prob<true, false>(coordinates, nullptr))
                       : (jacobian ? model.template log_prob<false, true>(coordinates, nullptr)
                                   : model.template log_prob<false, false>(coordinates, nullptr));
  lp = value.val_.val_.val();
  stan::math::set_zero_all_adjoints_nested();
  stan::math::grad(value.val_.val_.vi_);
  for (Eigen::Index i = 0; i < theta.size(); ++i)
    gradient[i] = coordinates(i).val_.val_.adj();
  stan::math::set_zero_all_adjoints_nested();
  stan::math::grad(value.d_.d_.vi_);
  for (Eigen::Index i = 0; i < theta.size(); ++i)
    product[i] = coordinates(i).val_.val_.adj();
}

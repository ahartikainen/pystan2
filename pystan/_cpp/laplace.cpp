// GPL-3.0-only. Stan's native Laplace approximation around a constrained mode.
#include "service_common.hpp"
#include "structured_history.hpp"
#include <stan/services/optimize/laplace_sample.hpp>

int ps::laplace(Model& model, Context& mode, const ps_options& o, Interrupt& interrupt,
                Logger& logger, Writer& writer) {
  Eigen::VectorXd theta(model.num_params_r());
  model.transform_inits(mode, theta, nullptr);
  LaplaceDiagnostics hessian(o, theta);
  const int code = o.jacobian
    ? stan::services::laplace_sample<true>(model, theta, o.samples, o.calculate_lp != 0,
        o.seed, 0, interrupt, logger, writer, hessian)
    : stan::services::laplace_sample<false>(model, theta, o.samples, o.calculate_lp != 0,
        o.seed, 0, interrupt, logger, writer, hessian);
  if (code == 0) hessian.finish();
  return code;
}

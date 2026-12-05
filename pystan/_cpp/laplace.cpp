// GPL-3.0-only. Stan's native Laplace approximation around a constrained mode.
#include "service_common.hpp"
#include <stan/services/optimize/laplace_sample.hpp>
#include <stan/callbacks/structured_writer.hpp>

int ps::laplace(Model& model, Context& mode, const ps_options& o, Interrupt& interrupt,
                Logger& logger, Writer& writer) {
  Eigen::VectorXd theta(model.num_params_r());
  model.transform_inits(mode, theta, nullptr);
  stan::callbacks::structured_writer hessian;
  if (o.jacobian)
    return stan::services::laplace_sample<true>(model, theta, o.samples, o.calculate_lp != 0,
        o.seed, 0, interrupt, logger, writer, hessian);
  return stan::services::laplace_sample<false>(model, theta, o.samples, o.calculate_lp != 0,
      o.seed, 0, interrupt, logger, writer, hessian);
}

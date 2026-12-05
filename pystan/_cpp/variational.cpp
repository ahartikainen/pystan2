// GPL-3.0-only. Stan's two native ADVI algorithms.
#include "service_common.hpp"
#include <stan/services/experimental/advi/meanfield.hpp>
#include <stan/services/experimental/advi/fullrank.hpp>

int ps::variational(Model& model, Context& init, const ps_options& o, Interrupt& interrupt,
                    Logger& logger, Writer& init_writer, Writer& writer, Writer& diagnostics) {
  if (o.algorithm == 6)
    return stan::services::experimental::advi::fullrank(model, init, o.seed, o.chain,
        o.init_radius, o.grad_samples, o.elbo_samples, o.iterations, o.tol_rel_obj,
        o.eta, o.adapt != 0, o.adapt_iterations, o.eval_elbo, o.samples,
        interrupt, logger, init_writer, writer, diagnostics);
  return stan::services::experimental::advi::meanfield(model, init, o.seed, o.chain,
      o.init_radius, o.grad_samples, o.elbo_samples, o.iterations, o.tol_rel_obj,
      o.eta, o.adapt != 0, o.adapt_iterations, o.eval_elbo, o.samples,
      interrupt, logger, init_writer, writer, diagnostics);
}

// GPL-3.0-only. Reusable LBFGS instantiation.
#include "service_common.hpp"
#include <stan/services/optimize/lbfgs.hpp>

int ps::optimize(Model& model, Context& init, const ps_options& o, Interrupt& interrupt,
                 Logger& logger, Writer& init_writer, Writer& writer) {
  return stan::services::optimize::lbfgs<Model, false>(model, init, o.seed,
      o.chain, o.init_radius, 5, 0.001, 1e-12, 1e4, 1e-8, 1e7, 1e-8,
      o.samples, false, 0, interrupt, logger, init_writer, writer);
}

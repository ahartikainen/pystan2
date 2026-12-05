// GPL-3.0-only. Reusable fixed-parameter service.
#include "service_common.hpp"
#include <stan/services/sample/fixed_param.hpp>

int ps::fixed(Model& model, Context& init, const ps_options& o, Interrupt& interrupt,
              Logger& logger, Writer& init_writer, Writer& writer, Writer& diagnostic_writer) {
  return stan::services::sample::fixed_param(model, init, o.seed, o.chain,
      o.init_radius, o.samples, o.thin, 0, interrupt, logger,
      init_writer, writer, diagnostic_writer);
}

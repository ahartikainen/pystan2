// GPL-3.0-only. Reusable NUTS instantiations (independent of generated models).
#include "service_common.hpp"
#include "sampling_tuning.hpp"
#include <stan/services/sample/hmc_nuts_dense_e_adapt.hpp>
#include <stan/services/sample/hmc_nuts_dense_e.hpp>

int ps::nuts_dense(Model& model, Context& init, const ps_options& o, Interrupt& interrupt,
             Logger& logger, Writer& init_writer, Writer& writer, Writer& diagnostic_writer) {
  auto metric = initial_metric(o, [&] { return stan::services::util::create_unit_e_dense_inv_metric(model.num_params_r()); });
  MetricWriter metrics(o.tuning);
  if (o.adapt) {
    return stan::services::sample::hmc_nuts_dense_e_adapt(model, init, *metric, o.seed,
        o.chain, o.init_radius, o.warmup, o.samples, o.thin,
        o.save_warmup != 0, 0, o.stepsize, o.jitter, o.max_depth,
        o.delta, o.gamma, o.kappa, o.t0, o.init_buffer, o.term_buffer,
        o.window, interrupt, logger, init_writer, writer, diagnostic_writer, metrics);
  }
  return stan::services::sample::hmc_nuts_dense_e(model, init, *metric, o.seed,
      o.chain, o.init_radius, o.warmup, o.samples, o.thin,
      o.save_warmup != 0, 0, o.stepsize, o.jitter, o.max_depth,
      interrupt, logger, init_writer, writer, diagnostic_writer);
}

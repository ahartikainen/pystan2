// GPL-3.0-only. Reusable NUTS instantiations (independent of generated models).
#include "service_common.hpp"
#include "sampling_tuning.hpp"
#include <stan/services/sample/hmc_nuts_unit_e_adapt.hpp>
#include <stan/services/sample/hmc_nuts_unit_e.hpp>

int ps::nuts_unit(Model& model, Context& init, const ps_options& o, Interrupt& interrupt,
             Logger& logger, Writer& init_writer, Writer& writer, Writer& diagnostic_writer) {
  if (o.inverse_metric_json) throw std::invalid_argument("Unit metric cannot be customized");
  MetricWriter metrics(o.tuning);
  if (o.adapt) {
    return stan::services::sample::hmc_nuts_unit_e_adapt(model, init, o.seed,
        o.chain, o.init_radius, o.warmup, o.samples, o.thin,
        o.save_warmup != 0, 0, o.stepsize, o.jitter, o.max_depth,
        o.delta, o.gamma, o.kappa, o.t0, interrupt, logger, init_writer, writer, diagnostic_writer, metrics);
  }
  return stan::services::sample::hmc_nuts_unit_e(model, init, o.seed,
      o.chain, o.init_radius, o.warmup, o.samples, o.thin,
      o.save_warmup != 0, 0, o.stepsize, o.jitter, o.max_depth,
      interrupt, logger, init_writer, writer, diagnostic_writer);
}

#include "sampler_state.hpp"
std::unique_ptr<ps::AlgorithmState> ps::make_sampler_unit(Model& model, const ps_options& o,
    const double* x, size_t n, const uint8_t* bytes, size_t length) {
  validate_sampler_state(o, n);
  if (o.inverse_metric_json) throw std::invalid_argument("Unit metric cannot be customized");
  Eigen::VectorXd metric = Eigen::VectorXd::Ones(n);
  if (o.adapt) return std::make_unique<SamplerState<stan::mcmc::adapt_unit_e_nuts<Model, stan::rng_t>, 1, true>>(
      model, o, std::move(metric), x, n, bytes, length);
  return std::make_unique<SamplerState<stan::mcmc::unit_e_nuts<Model, stan::rng_t>, 1, false>>(
      model, o, std::move(metric), x, n, bytes, length);
}
